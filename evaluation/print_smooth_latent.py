"""Print analysis/smooth_latent_compare.py metrics_long.csv per arm (stdlib only): mean over seeds, and for each
arm pair whether all seeds of one arm lie on one side of the other's.  python3 print_smooth_latent.py CSV [prefix ...]"""
import csv, sys
from collections import defaultdict
v = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(sys.argv[1])):
    if r["value"] not in ("", "nan"): v[r["metric"]][r["arm"]].append(float(r["value"]))
arms = ["fame", "nosmooth", "vanilla", "vanilla_smooth"]
sep = lambda a, b: "n/a" if not (a and b) else ("SEP" if min(a) > max(b) or max(a) < min(b) else "-")
print(f"{'metric':38s}" + "".join(f"{a:>16s}" for a in arms) + "   fame|nosm  van|van_sm")
for m in sorted(v):
    if len(sys.argv) > 2 and not m.startswith(tuple(sys.argv[2:])): continue
    d = v[m]
    print(f"{m:38s}" + "".join(f"{sum(d[a])/len(d[a]):9.4f}±{(max(d[a])-min(d[a]))/2:5.3f} " if d[a] else f"{'':16s}" for a in arms)
          + f"   {sep(d['fame'], d['nosmooth']):>8s}  {sep(d['vanilla'], d['vanilla_smooth']):>8s}")
