# FAME: multimodal alignment of stellar surveys

Code release for the FAME paper. The repository holds only the code path behind
the paper's adopted model and the results reported in it. Earlier alignment
generations, rebuttal control arms and side projects are not included.

The adopted run is

    align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps

and its training recipe is `multimodal_alignment/configs/fame_paper.yaml`,
audited key for key against the run's `config.json`. In words: a Perceiver-IO
latent backbone over six frozen per-survey encoders, VICReg alignment of a 64-d
shared token plus a 192-d residual token per modality, single-pass residual
masked reconstruction, and an alpha=1 epsilon-graph Laplacian smoothness term on
the shared token built on normalised (Teff, log g) with a uniform sampling
measure, eps = 0.013861 (count-10 rule). Seed 1, early stop on the total
validation loss with patience 60.

Trained weights are on Hugging Face: **`Ilayk/FAME`** (see [Checkpoints](#checkpoints)).

## Contents

| path | what |
|---|---|
| `nn/` | encoder architectures: `spectra_models.py` (SpectralViT), `models.py` + `DualFormer/` + `astroconf.py` (Kepler DualFormer), `causal_models.py` (TESS two-branch); shared trainer `train.py` |
| `src/` | one training entry point per survey (`gaia.py`, `lamost.py`, `apogee.py`, `galah.py`, `kepler.py`, `tess_causal.py`) |
| `configs/` | encoder training and inference yamls |
| `dataset/`, `transforms/`, `util/` | data loading, light-curve transforms, helpers |
| `encoder_cache_pipeline/` | runs the frozen encoders over the master table and writes feature caches |
| `multimodal_alignment/alignment/` | FAME model and objective: `module.py`, `latent_backbone.py`, `options/vicreg.py`, `density.py`, `recon.py` |
| `multimodal_alignment/training/` | FAME trainer (`train_alignment.py`) and sampler |
| `multimodal_alignment/evaluation/` | built-in checks, probes and `fine_tune/` tasks (age, binarity, activity, v sin i) |
| `multimodal_alignment/baselines/`, `generative/` | supervised modality-dropout baseline, flow models |
| `analysis/` | paper figure and table scripts |
| `scripts/`, `cluster/` | data builders and Slurm launchers |

## Installation

    pip install -r requirements.txt

Python 3.12, PyTorch 2.7 (CUDA 12.8). `gyrointerp` is needed only by the age
benchmark; `flash-attn` and `mamba-ssm` only by the encoders' optional fast
attention paths. Run everything from the repository root with `PYTHONPATH=.`.

Hard-coded data paths (survey catalogues, light-curve stores, the master
crossmatch parquet and the encoder caches) are the author's cluster paths and
must be edited.

## Checkpoints

All weights live in the Hugging Face model repo `Ilayk/FAME`:

| file | model | output dim | params |
|---|---|---|---|
| `fame/best_checkpoint.pt` | FAME alignment model (adopted run, best epoch) | 64 shared + 192 residual per modality | 2.7M (+1.8M loss module) |
| `fame/config.json`, `fame/fame_paper.yaml` | the run's resolved config and the same recipe as a trainer yaml | | |
| `encoders/gaia_SpectralViT.pth` | Gaia XP encoder, `configs/gaia.yaml` | 512 | 38.5M |
| `encoders/lamost_SpectralViT.pth` | LAMOST encoder, `configs/lamost.yaml` | 2048 | 615M |
| `encoders/apogee_SpectralViT.pth` | APOGEE encoder, `configs/apogee.yaml` | 1024 | 154M |
| `encoders/galah_abund_SpectralViT.pth` | GALAH encoder, `configs/galah_abund.yaml` | 1024 | 154M |
| `encoders/kepler_activity_v2_newprot_DoubleInputRegressor.pth` | Kepler light-curve encoder, `configs/kepler_activity_v2_newprot.yaml` | 768 | 130M |
| `encoders/tess_causal_faithful_3labels_full_estop.pth` | TESS light-curve encoder (physics branch), `configs/tess_causal_faithful_3labels_full_estop.yaml` | 512 | 140M |

Download:

    pip install huggingface_hub
    hf download Ilayk/FAME --local-dir checkpoints      # or huggingface-cli download

The encoder files are plain `state_dict`s saved from DDP, so every key carries a
`module.` prefix. `nn.utils.load_checkpoints_ddp` strips it. The FAME file is a
dict with `module_state_dict`, `loss_module_state_dict`, `config` and
optimizer/RNG state.

### Loading an encoder

Each encoder is built from its config and loaded with `load_checkpoints_ddp`.
The builders used for the paper's feature caches are in
`encoder_cache_pipeline/src/data/encode.py` (`_build_spectra_encoder`,
`_build_kepler_encoder`, `_build_tess_encoder`). Example for GALAH:

```python
import torch, yaml
from util.utils import Container
from nn.spectra_models import SpectralViT
from nn.utils import load_checkpoints_ddp, init_model

cfg = yaml.safe_load(open("configs/galah_abund_inference.yaml"))
model = SpectralViT(Container(**cfg["SpectralViT"]), transformer_args=Container(**cfg["Conformer"]))
model = init_model(model, Container(**cfg["SpectralViT"]))
model = load_checkpoints_ddp(model, "checkpoints/encoders/galah_abund_SpectralViT.pth").eval()
```

Gaia, LAMOST and APOGEE follow the same pattern with their own configs. Kepler
and TESS need the full builders above because the model is assembled from
several config blocks.

### Loading FAME

```python
import torch
from multimodal_alignment.evaluation.evaluate_alignment import _build_module_from_checkpoint

ckpt = torch.load("checkpoints/fame/best_checkpoint.pt", map_location="cpu", weights_only=False)
sd = ckpt["module_state_dict"]
modality_dims = {k.split(".")[2]: v.shape[1] for k, v in sd.items()
                 if k.startswith("latent_backbone.input_projectors.") and k.endswith(".1.weight")}
# {'apogee': 1024, 'gaia': 512, 'galah': 1024, 'kepler_lc': 768, 'lamost': 2048, 'tess_lc': 512}
module = _build_module_from_checkpoint(ckpt, modality_dims, torch.device("cpu")).eval()

# latents: {modality: [B, d_encoder]} frozen-encoder features; mask: {modality: [B] bool} presence.
# aux: [B, 13] z-scored Gaia astrometry/kinematics (zeros if unavailable).
with torch.no_grad():
    out = module(latents, mask, aux=aux)
out.shared_tokens    # {modality: [B, 64]}   aligned physics tokens
out.residual_tokens  # {modality: [B, 192]}  modality-specific tokens
```

Modality names inside FAME are `gaia`, `lamost`, `apogee`, `galah`,
`kepler_lc`, `tess_lc`. Encoder features are the raw encoder outputs as written
to the caches by `encoder_cache_pipeline`; the module normalises them with the
statistics stored in the checkpoint. A per-star embedding is the masked mean of
the shared tokens over present modalities, as in
`multimodal_alignment/scripts/dump_alignment_features.py`.

## Training pipeline

### 1. Master crossmatch table

`scripts/rebuild_multimodal_master.py` (launcher `cluster/rebuild_multimodal_master.sbatch`)
builds `multimodal_df_min2.parquet` from the survey catalogues through
`dataset/multimodal_dataframe.py`. The crossmatch logic shared with the caching
step is in `encoder_cache_pipeline/src/data/master_crossmatch.py`.

### 2. Per-survey encoder pretraining

One training script per survey, launched with `torchrun` by the matching
`cluster/*.sbatch`:

| modality | script | config | launcher |
|---|---|---|---|
| Gaia XP | `src/gaia.py` | `configs/gaia.yaml` | `cluster/gaia.sbatch` |
| LAMOST | `src/lamost.py` | `configs/lamost.yaml` | `cluster/lamost.sbatch` |
| APOGEE | `src/apogee.py` | `configs/apogee.yaml` | (same pattern as lamost) |
| GALAH | `src/galah.py` | `configs/galah_abund.yaml` | `cluster/galah_abund.sbatch` |
| Kepler | `src/kepler.py` | `configs/kepler_activity_v2_newprot.yaml` | `cluster/kepler_activity_v2_newprot.sbatch` |
| TESS | `src/tess_causal.py` | `configs/tess_causal_faithful_3labels_full_estop.yaml` | `cluster/tess_causal_faithful_3labels_full_estop.sbatch` |

For example:

    PYTHONPATH=. torchrun --nproc_per_node=4 src/galah.py configs/galah_abund.yaml

Each run writes `logs/<survey>/<timestamp>/<exp_name>_<Model>.pth`.

### 3. Encoder feature caches

`encoder_cache_pipeline/` (run from inside that directory with `PYTHONPATH=.`)
runs the frozen encoders over the master table and writes content-addressed
caches (`features.npy`, `ids.parquet`, `predictions.npy`, `targets.npy`,
`metadata.json`); the cache directory name ends with the first 12 hex digits of
the checkpoint's SHA-256:

    python -m src.data.encode --modality <gaia|lamost|apogee|galah_abund|tess> --cache-root <dir>

Launchers are in `encoder_cache_pipeline/cluster/`. The Kepler cache is adopted
from the Kepler model's own full-dataset inference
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

Useful flags: `--smoke-test` (a few steps on a small subset), `--resume <run_dir>`,
`--batch-size`, `--max-epochs`, `--lr`. Launcher: `cluster/train_alpha1_arm.sbatch eps_a1_uni`.
The run directory under `multimodal_alignment/logs/<exp_name>/` receives
`config.json`, `train_losses.csv`, `val_losses.csv`, `latest_checkpoint.pt` and
`best_checkpoint.pt` (selected on the total validation loss).

Edit `cache_dirs`, `master_path`, `aux_stats_path`, `smooth_density_path` and
the label paths in the yaml to point at your stage-3 and stage-4 outputs.

### 6. Evaluation, probes and fine-tuning

- Built-in checks and report: `python -m multimodal_alignment.evaluation.evaluate_alignment --run-dir <run>`.
- Feature dump (per-modality tokens, pooled per-star embedding, UMAPs):
  `python -m multimodal_alignment.scripts.dump_alignment_features --run-dir <run> --fold all --out-dir <dir>`.
- Linear-probe ladder: `analysis/probe_lsmooth_learning_curve.py`,
  `analysis/merge_probe_shards.py`, `analysis/plot_lsmooth_probe_panels.py`
  (`cluster/alpha1_probe.sbatch`, `cluster/probe_naive_vs_adopted.sbatch`).
- Latent symmetry figure: `analysis/plot_shared_money_ablation.py` (`cluster/alpha1_analysis.sbatch`).
- UMAP ablation figure: `analysis/compare_umap_smoothness.py` (`cluster/umap_smoothness_ablation.sbatch`).
- Fine-tune tasks, all in `multimodal_alignment/evaluation/fine_tune/`:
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

## Notes

Two imports are left unresolved on purpose: `analysis.noise_floor_model` (an
optional TESS noise-augmentation diagnostic in `src/tess_causal.py`) and
`analysis.sliding_window_aggregate` (an optional Kepler sliding-window
inference mode in `src/kepler.py`). The optional post-training analyses that
`src/tess.py` and `src/kepler_analysis_utils.py` call (`analyze_concepts`,
`analyze_svd_features`, `analyze_isotropy`) are likewise not shipped. None are
on the paper's path. The vendored Chronos forecasting library is dropped;
`nn/lc_models.py` guards its import.
