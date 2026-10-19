"""CLI wrapper — build the Kepler-label record table for the full-coverage
concept-recovery eval.

Builds multimodal_df_kepler_labels.parquet from the age / binarity /
inclination label parquets. See
multimodal_alignment/evaluation/kepler_label_master.py for the rationale.

The full-coverage eval (`evaluate_alignment.py --full-coverage`) auto-builds
this table if it is missing, so running this by hand is optional — use it to
pre-build or to refresh the table after the label parquets change.

Usage:  python scripts/build_kepler_label_master.py [--out PATH]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from multimodal_alignment.evaluation.kepler_label_master import (  # noqa: E402
    build_kepler_label_master, KEPLER_LABEL_MASTER_PATH)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=KEPLER_LABEL_MASTER_PATH,
                    help="Output parquet path.")
    args = ap.parse_args()
    build_kepler_label_master(args.out)


if __name__ == "__main__":
    main()
