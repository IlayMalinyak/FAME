# Light-curve encoders (Kepler, TESS)

Training code for the Kepler and TESS light-curve encoders that FAME uses ("GenZ"): a flow-matching
light-curve generator trained jointly with a CausalFM encoder (`nn/causal_models.py`, width 192) whose
physics-branch embedding conditions the generator. The encoder caches in the paper are written from these
checkpoints by `scripts/encode_lc_leakfree.py` (shape from `configs/encoders/{kepler,tess}_leakfree_data_sup.yaml`).

Run from this folder with the repository root on `PYTHONPATH`. Paths come from `FAME_DATA` / `FAME_OUT`
(`util/paths.py`); `WORK` (default `$FAME_DATA`) holds `lightPred/data/raw_npy`. Slurm wrappers are in
`cluster/` (submit from the repository root, `mkdir -p lightcurve_encoders/logs` first).

## Inputs

Kepler: the lightPred `raw_npy` light curves (github.com/IlayMalinyak/lightPred, `dataset/dataloader.py`
`read_row`: PDCSAP flux, per-quarter linear interpolation of gaps, each quarter mean-shifted to the mean of the
preceding data, no quality mask).

    python realdata.py build                      # data_real/
    python cluster/causal_inputs_full.py ../configs/encoders/kepler_leakfree_data_sup.yaml   # data_real_full/ CausalFM inputs

TESS: the `tess_transform_cache` built by the repository's `scripts/precompute_tess_transforms.py`.

    python cluster/tess_build.py                  # data_tess/ (stars with >= 2 sectors)
    python cluster/tess_build_single.py           # data_tess/single_* (single-sector stars, for --single)

Both use the sky split in `$FAME_OUT/cache_splits/sky_v1` (`FAME_SKY_SPLIT`).

## Final training commands

Kepler:

    python search_kfull.py --name kfull_fl_cfm192_sup_final --cfm sup --cfm_w 192 --batch 32 --zdrop 0.15 --steps 675000 --eval_every 25000 --patience 2 --min_delta 0 --cos_from 2000

TESS:

    python search_tess.py --name tall_fl_cfm192_sup_final --enc causalfm --cfm sup --cfm_w 192 --disc none --single 24 --steps 2783000 --eval_every 50000 --patience 2 --min_delta 0 --cos_from 120000

Checkpoints land in `runs/search_kfull/<name>/` and `runs/search_tess/<name>/` (with `config.json`).

## Provenance

This is the archived training code. `search_kfull.py` and `search_tess.py` carry an `--eval_only` flag and an
`NP_DUMP_PRED` prediction dump that were added after training; the training path is unchanged.
