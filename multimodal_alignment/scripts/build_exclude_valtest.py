"""Build the alignment exclusion list that makes the frozen test split
unreachable by training: every star id in `multimodal_val.txt` U
`multimodal_test.txt`.

Why val as well as test: the published encoder's 300k draw took 28,697 val-split
and 28,561 test-split stars (docs/leakfree_probe_rerun.md). Excluding both leaves
the val split free for model selection and the test split free for every probe,
so "held out" means held out from the encoder, not only from the probe fit.

`train_alignment.py` applies the list to the POOL before the subset draw
(`exclude_star_ids_path`), and hard-fails if it matches zero rows. The training
population is then (train split) U (stars in no split: single-modality stars and
stars added to the caches after the splits were frozen) — never a val or test star.

    python -m multimodal_alignment.scripts.build_exclude_valtest \
        --out multimodal_alignment/labeled_datasets/exclude_valtest_ids.npy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPLITS = REPO / "multimodal_alignment" / "splits"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default=str(SPLITS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sd = Path(args.splits_dir)
    tr, va, te = (np.loadtxt(sd / f"multimodal_{s}.txt", dtype=np.int64)
                  for s in ("train", "val", "test"))
    for a, b, name in ((tr, va, "train/val"), (tr, te, "train/test"),
                       (va, te, "val/test")):
        n = len(np.intersect1d(a, b))
        if n:
            raise SystemExit(f"[fatal] {name} splits overlap in {n} ids")
        print(f"[splits] {name} disjoint OK")

    ex = np.union1d(va, te)
    assert len(np.intersect1d(ex, tr)) == 0
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"[fatal] refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, ex)
    print(f"[out] {out}: {len(ex):,} ids "
          f"(val {len(va):,} + test {len(te):,}); train split kept: {len(tr):,}")


if __name__ == "__main__":
    main()
