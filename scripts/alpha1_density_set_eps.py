#!/usr/bin/env python3
"""Re-emit a smoothness-density artifact under a DIFFERENT eps candidate.

    python scripts/alpha1_density_set_eps.py --rule count10

WHY THIS EXISTS. `precompute_smooth_density.py` estimates q (the sampler-measure
density over the (Teff, log g) graph coordinates) and stores `eps` ALONGSIDE it;
the trainer then refuses to start unless the config's `smooth_eps` matches the
artifact's, so the two can never drift apart. q itself does not depend on eps --
the JSON already carries every candidate rule it evaluated.

The consequence, which bit here: the shipped
`smooth_density_pat60_s1.npz` was regenerated at `batch8nn` (eps = 0.035979) for
the eps sweep, and that arm was then MEASURED AND REJECTED as over-smoothing.
The adopted production encoder is the `count10` arm (eps = 0.013861), so its
recipe can no longer be retrained against the artifact on disk -- the assert
fires. This writes a SECOND artifact with the same q and the chosen candidate's
eps. Nothing is overwritten: the output is a new `_<rule>eps` filename, and the
script refuses to clobber an existing file.

Arrays are copied bit-for-bit (q, q_raw, c, star_ids, the sampler masks), so the
only difference between the two artifacts is the scalar the trainer asserts on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / "multimodal_alignment/labeled_datasets/smooth_density_pat60_s1.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT))
    ap.add_argument("--rule", default="count10",
                    help="candidate rule in the artifact's JSON (e.g. count10, "
                         "batch8nn, ref8nn)")
    ap.add_argument("--out", default="", help="default: <src stem>_<rule>eps.npz")
    args = ap.parse_args()

    src = Path(args.src)
    meta = json.loads(src.with_suffix(".json").read_text())
    cands = meta.get("candidates", {})
    if args.rule not in cands and f"eps_{args.rule}" not in meta:
        raise SystemExit(f"[fatal] no candidate '{args.rule}' in {src.name}; "
                         f"have {sorted(cands)}")
    eps = float(cands[args.rule]["eps"] if args.rule in cands
                else meta[f"eps_{args.rule}"])

    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_{args.rule}eps.npz")
    if out.exists():
        raise SystemExit(f"[fatal] {out} already exists — refusing to overwrite "
                         "a frozen artifact")

    z = np.load(src, allow_pickle=True)
    arrays = {k: z[k] for k in z.files}
    old = float(arrays["eps"])
    arrays["eps"] = np.float32(eps)
    np.savez_compressed(out, **arrays)

    meta = dict(meta)
    meta["eps"] = eps
    meta["eps_rule"] = args.rule
    meta["eps_override"] = (f"re-emitted from {src.name} by "
                            f"scripts/alpha1_density_set_eps.py: q is IDENTICAL, "
                            f"eps swapped {old:.6f} -> {eps:.6f} ('{args.rule}')")
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    # the trainer's own check, run here so a bad artifact never reaches a job
    back = float(np.load(out)["eps"])
    assert abs(back - eps) <= 1e-6 * eps, (back, eps)
    print(f"[density] {src.name}  eps {old:.6f}")
    print(f"[density] {out.name}  eps {back:.6f}  (rule '{args.rule}', q unchanged)")


if __name__ == "__main__":
    main()
