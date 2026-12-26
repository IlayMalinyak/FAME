#!/usr/bin/env python3
"""analysis/probe_desa_vs_fame.py with the ridge replaced by the untuned MLP of aion_table1.py (mlp_probe, same
settings). Same arguments, stars, folds and draws as the ridge run.
The MLP seed is --seed for every fit (aion_table1.py uses seed*1000+rep; the rep is not visible here)."""
import ast, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R, f"{R}/analysis"]
src = f"{R}/evaluation/aion_table1.py"   # a script, not importable: take the one function
fn = next(n for n in ast.parse(open(src).read()).body if isinstance(n, ast.FunctionDef) and n.name == "mlp_probe")
ns = {"np": np}; exec(compile(ast.Module([fn], []), src, "exec"), ns)
import ridge_gpu, probe_desa_vs_fame as P  # noqa
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
ridge_gpu.make_ridge = lambda dev: (lambda Xtr, ytr, Xte, alphas: ns["mlp_probe"](Xtr, ytr, Xte, seed, dev))
P.main()
