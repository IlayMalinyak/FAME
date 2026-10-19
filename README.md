# FAME: multimodal alignment of stellar surveys

Code release for the FAME paper. This repository contains only the code path
behind the paper's adopted model and the results reported in it. Earlier
alignment generations (v6 to v12, astro_perceiver, the kNN-graph `pat60_s1`
model), the rebuttal control arms, and side projects are not included.

The adopted run is

    align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps

and its training recipe is `multimodal_alignment/configs/fame_paper.yaml`,
audited key for key against the run's `config.json`. In words: Perceiver-IO
latent backbone over six frozen per-survey encoders, VICReg alignment of a
64-d shared token plus a 192-d residual token per modality, single-pass
residual masked reconstruction, and an alpha=1 epsilon-graph Laplacian
smoothness term on the shared token built on normalised (Teff, log g) with a
uniform sampling measure, eps = 0.013861 (count-10 rule). Seed 1, early stop on
the total validation loss with patience 60.

## Pipeline

Run everything from the repository root with `PYTHONPATH=.`. Hard-coded data
paths (survey catalogues, light-curve stores, the master crossmatch parquet
and the encoder caches) are the author's cluster paths and must be edited.

### 1. Master crossmatch table

`scripts/rebuild_multimodal_master.py` (launcher `cluster/rebuild_multimodal_master.sbatch`)
builds `multimodal_df_min2.parquet` from the survey catalogues through
`dataset/multimodal_dataframe.py`. The crossmatch logic shared with the
caching step is in `encoder_cache_pipeline/src/data/master_crossmatch.py`.

### 2. Per-survey encoder pretraining

One training script per survey in `src/`, one config per encoder in
`configs/`, launched with `torchrun` by the matching `cluster/*.sbatch`:

| modality | script | config | launcher |
|---|---|---|---|
| Gaia XP | `src/gaia.py` | `configs/gaia.yaml` | `cluster/gaia.sbatch` |
| LAMOST | `src/lamost.py` | `configs/lamost.yaml` | `cluster/lamost.sbatch` |
| APOGEE | `src/apogee.py` | `configs/apogee.yaml` | (same pattern as lamost) |
| GALAH | `src/galah.py` | `configs/galah_abund.yaml` | `cluster/galah_abund.sbatch` |
| Kepler light curves | `src/kepler.py` | `configs/kepler_activity_v2_newprot.yaml` | `cluster/kepler_activity_v2_newprot.sbatch` |
| TESS light curves | `src/tess_causal.py` | `configs/tess_causal_faithful_3labels_full_estop.yaml` | `cluster/tess_causal_faithful_3labels_full_estop.sbatch` |

Model code is in `nn/` (SpectralViT in `nn/spectra_models.py`, the Kepler
DualFormer in `nn/models.py` and `nn/DualFormer/`, the TESS two-branch model in
`nn/causal_models.py`), data loading in `dataset/`, light-curve transforms in
`transforms/`. Provenance of every encoder is in
`multimodal_alignment/paper/pretrained_encoders.md`.

### 3. Encoder feature caches

`encoder_cache_pipeline/` (run from inside that directory with `PYTHONPATH=.`)
runs the frozen encoders over the master table and writes content-addressed
caches (`features.npy`, `ids.parquet`, `predictions.npy`, `targets.npy`,
`metadata.json`):

    python -m src.data.encode --modality <gaia|lamost|apogee|galah_abund|tess> --cache-root <dir>

Launchers are in `encoder_cache_pipeline/cluster/`. The Kepler cache is
adopted from the Kepler model's own full-dataset inference
(`cluster/kepler_activity_v2_newprot_eval_cache.sbatch`, then
`encoder_cache_pipeline/scripts/adopt_kepler_features_generic.py`).

### 4. Alignment inputs

- Splits: `scripts/build_alignment_splits.py` (stratified by modality combination, 70/15/15).
- Aux side channel (13-d Gaia astrometry and kinematics):
  `multimodal_alignment/scripts/pull_gaia_aux_min1.py`, `scripts/build_kinematics_table.py`,
  then `scripts/build_aux_stats.py` (train-split z-scores).
- Residual-stream supervision labels: `multimodal_alignment/labeled_datasets/build_abundance_dataset.py`
  and the Kepler rotation catalogue produced by the Kepler encoder.
- Smoothness density artifact: `multimodal_alignment/scripts/precompute_smooth_density.py`
  on the run's population, then `scripts/alpha1_density_set_eps.py` to freeze the
  count-10 eps. The paper's artifact metadata is
  `multimodal_alignment/labeled_datasets/smooth_density_pat60_s1_count10eps.json`.
  `scripts/alpha1_make_configs.py` writes the arm configs under
  `multimodal_alignment/configs/alpha1/`; `fame_paper.yaml` is the adopted arm.

### 5. FAME alignment training

    PYTHONPATH=. python -m multimodal_alignment.training.train_alignment \
        --config multimodal_alignment/configs/fame_paper.yaml --exp-name <name>

Launcher: `cluster/train_alpha1_arm.sbatch eps_a1_uni`. Objective and model:
`multimodal_alignment/alignment/` (`module.py`, `latent_backbone.py`,
`options/vicreg.py`, `density.py`, `recon.py`), sampler in
`multimodal_alignment/training/sampling.py`, dataset in
`multimodal_alignment/dataset.py`.

### 6. Evaluation, probes and fine-tuning

- Built-in checks and report: `python -m multimodal_alignment.evaluation.evaluate_alignment --run-dir <run>`.
- Feature dump for downstream analyses: `multimodal_alignment/scripts/dump_alignment_features.py`.
- Linear-probe ladder (paper Fig. probes): `analysis/probe_lsmooth_learning_curve.py`,
  `analysis/merge_probe_shards.py`, `analysis/plot_lsmooth_probe_panels.py`
  (`cluster/alpha1_probe.sbatch`, `cluster/probe_naive_vs_adopted.sbatch`).
- Latent symmetry figure: `analysis/plot_shared_money_ablation.py` (`cluster/alpha1_analysis.sbatch`).
- UMAP ablation figure: `analysis/compare_umap_smoothness.py` (`cluster/umap_smoothness_ablation.sbatch`).
- Fine-tune tasks reported in the paper, all in `multimodal_alignment/evaluation/fine_tune/`:
  age (`age_gyro_benchmark.py`, `age_transformer.py`, `cluster/zi_tx_ladder.sbatch`),
  binarity (`binarity_unified.py`, `cluster/binarity_unified*.sbatch`),
  activity (`activity_xgb.py`, `cluster/recon_cov1_activity_testdrop.sbatch`),
  v sin i (`vsini_xgb.py`, `cluster/vsini_tx_mdrop.sbatch`).
  Label builders: `multimodal_alignment/labeled_datasets/build_*_dataset.py` and `scripts/build_*_labels.py`.
- Supervised end-to-end baseline with modality dropout: `multimodal_alignment/baselines/`
  (`cluster/supervised_mdrop.sbatch`, collected by `analysis/collect_supervised_mdrop.py`).
- External baselines: AION (`analysis/probe_aion_vs_fame.py`, `cluster/aion_*.sbatch`) and
  DESA (`analysis/probe_desa_vs_fame.py`, `cluster/desa_vs_fame_alpha1.sbatch`).
  The AION and DESA model weights and loaders are not part of this repository.
- Anomaly table: `analysis/anomaly_close_loose_ends.py`, `analysis/anomaly_injection_recovery.py`.
- Flow-based abundance and dust figures: `multimodal_alignment/generative/`
  (`cluster/flow_data_build_galahabund.sbatch`, `cluster/flow_cond_ablation.sbatch`),
  plotted by `analysis/plot_flow_final_figs.py`.
- Table collectors: `analysis/collect_zi_tx_ladder.py`, `analysis/collect_binarity_ziaux.py`;
  figure collection into the paper tree: `scripts/collect_final_figs.sh`.

## Documentation

- `multimodal_alignment/paper/` maps paper sections to source notes (data,
  encoders, ablations).
- `paper/activity_v2_model_card.md` and `paper/models_summary.md` describe the
  Kepler and TESS encoders.
- `docs/alpha1_appendix_tables.md`, `docs/supervised_mdrop_results.md`,
  `docs/alpha1_anomaly_and_flow.md` record how the appendix tables and the
  anomaly and flow results were produced.

## How this release was assembled

`docs/manifest_multidesa.txt` and `docs/manifest_multillm.txt` list every file
copied from the development repositories. The Python files are the transitive
import closure of the entry points above, computed by
`scripts/import_closure.py`. Two imports remain unresolved on purpose:
`analysis.noise_floor_model` (an optional TESS noise-augmentation diagnostic
in `src/tess_causal.py`) and `analysis.sliding_window_aggregate` (an optional
Kepler sliding-window inference mode in `src/kepler.py`). Neither is on the
paper's path. The vendored Chronos forecasting library is also dropped;
`nn/lc_models.py` guards its import. The optional post-training analyses that `src/tess.py` and `src/kepler_analysis_utils.py` call (`analyze_concepts`, `analyze_svd_features`, `analyze_isotropy`) are likewise not shipped.
