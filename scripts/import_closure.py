"""Transitive closure of repo-local Python imports from a set of entry files.

python import_closure.py --root /path/repo [--root /other/repo ...] entry.py ...
Prints every repo-local module file reached (relative to its root), one per
line as  <root>\t<relpath>. Unresolvable repo-looking imports go to stderr.
"""
import ast, sys, os, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--root", action="append", required=True)
ap.add_argument("entries", nargs="+")
a = ap.parse_args()
roots = [os.path.abspath(r) for r in a.root]

def resolve(modname, from_file):
    """Return the file path of a repo-local module, else None."""
    parts = modname.split(".")
    cands = []
    for root in roots:
        cands.append((root, parts))
    # a sibling-relative import ("import foo" from inside a package dir)
    cands.append((os.path.dirname(from_file), parts))
    for base, p in cands:
        for k in range(len(p), 0, -1):
            d = os.path.join(base, *p[:k])
            if os.path.isfile(d + ".py"):
                return d + ".py"
            if os.path.isdir(d) and os.path.isfile(os.path.join(d, "__init__.py")):
                return os.path.join(d, "__init__.py")
    return None

seen, queue, unresolved = set(), [os.path.abspath(e) for e in a.entries], set()
while queue:
    f = queue.pop()
    if f in seen or not os.path.isfile(f):
        continue
    seen.add(f)
    try:
        tree = ast.parse(open(f, encoding="utf-8").read())
    except SyntaxError as e:
        print(f"SYNTAX {f}: {e}", file=sys.stderr); continue
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [n.name for n in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative
                pkg_dir = f
                for _ in range(node.level):
                    pkg_dir = os.path.dirname(pkg_dir)
                base = os.path.join(pkg_dir, *(node.module.split(".") if node.module else []))
                for n in node.names:
                    for c in (os.path.join(base, n.name + ".py"), os.path.join(base, n.name, "__init__.py"),
                              base + ".py", os.path.join(base, "__init__.py")):
                        if os.path.isfile(c):
                            queue.append(c); break
                continue
            names = [node.module] + [node.module + "." + n.name for n in node.names]
        for nm in names:
            r = resolve(nm, f)
            if r:
                queue.append(r)
            elif nm.split(".")[0] in {"nn","dataset","transforms","util","src","multimodal_alignment","scripts","analysis","configs"}:
                unresolved.add((nm, os.path.relpath(f)))

for f in sorted(seen):
    for root in roots:
        if f.startswith(root + os.sep):
            print(f"{root}\t{os.path.relpath(f, root)}"); break
    else:
        print(f"EXTERNAL\t{f}")
for nm, f in sorted(unresolved):
    print(f"UNRESOLVED {nm}  (from {f})", file=sys.stderr)
