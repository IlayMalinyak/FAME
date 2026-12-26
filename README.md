# FAME: Factorized Astronomical Multimodal Embeddings

<div align="center">

![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue)
[![HuggingFace](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/Ilayk/FAME)
[![Website](https://img.shields.io/badge/project-website-blue)](https://ilaymalinyak.github.io/FAME/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

<div align="center">
<img src="figs/overview.png" width="900"/>
</div>

> One star, seen by six surveys. FAME aligns seven modalities (Gaia XP, LAMOST, APOGEE, GALAH, TESS, Kepler and
> Gaia astrometry) into a latent split into a **shared** part, common to every survey, and a **residual** part that
> keeps what each survey measures alone.

---

## Overview

FAME is a foundation model for stellar astrophysics. Pretrained per-survey encoders stay frozen, and a small
alignment module maps their features to a 64-d shared token and a 192-d residual token per modality.

- **Factorized latent.** Aligning the modalities acts only on the shared subspace, so the residual keeps what
  each survey alone holds.
- **Smooth shared space.** The shared subspace is trained with a joint-embedding objective (JEPA with variance and
  covariance regularization), plus a graph-Laplacian penalty $L_\text{smooth}$ over catalogued $(T_\text{eff}, \log g)$.
- **Hybrid pretraining.** The encoders and residual heads see a few catalogue labels. A fully self-supervised
  twin (FAME-SSL) is included for comparison.

Under frozen linear probing on 197k test stars held out by sky position, FAME leads each of four existing
astrophysics foundation models (AION-1, SpecCLIP, Leung & Bovy, DESA) on at least five of seven targets. When the
surveys that measure activity or $v\sin i$ are withheld, it still recovers them ($R^2 = 0.53$ and $0.62$), where a
supervised model trained under the same schedule retains little ($0.08$ and $0.16$).

---

## Pretrained models

Everything is on [🤗 Hugging Face](https://huggingface.co/Ilayk/FAME):

| folder | what |
|---|---|
| `fame/` | FAME, seed 1 (`configs/alignment/fame.yaml`) |
| `fame_no_smooth/` | FAME without $L_\text{smooth}$, seed 1 (`configs/alignment/fame_no_smooth.yaml`) |
| `encoders/{gaia,lamost,apogee,galah}/` | SpectralViT spectral encoders + configs |
| `encoders/{kepler,tess}/` | light-curve encoders (CausalFM, width 192) + `config.json` |
| `data/sky_v1/` | the sky split tables (per-survey train/val/test/buffer assignment) and manifest |
| `data/smooth_density_fame*.npz` | density and eps for $L_\text{smooth}$ |
| `data/aux_stats.npz` | z-score statistics for the 13-d astrometry input |

**Why two variants.** Most of the geometry of the shared space (its ordering along $T_\text{eff}$ and
$\log g$) comes from the factorization itself. $L_\text{smooth}$ adds smoothness in sparsely sampled regions and
costs some cross-survey retrieval. Pick `fame/` for the paper's numbers. Pick `fame_no_smooth/` if you want the
geometry without a catalogue prior.

```bash
huggingface-cli download Ilayk/FAME --local-dir hf_fame
```

```python
import torch
from multimodal_alignment.pretrained import load_fame

model = load_fame("hf_fame/fame/best_checkpoint.pt")          # eval mode, CPU
# x[m]: (B, d_m) frozen-encoder features; d_m = model.config.modality_dims[m]
# mask[m]: (B,) bool, True where star has modality m
# aux: (B, 13) astrometry vector, z-scored with aux_stats.npz (see multimodal_alignment/dataset.py)
out = model(x, mask, aux=aux)
out.shared_tokens["lamost"]     # (B, 64)
out.residual_tokens["lamost"]   # (B, 192)
```

`python -m multimodal_alignment.pretrained <checkpoint>` runs a self-check forward pass.

---

## Install

```bash
pip install -r requirements.txt
export FAME_DATA=/path/to/data      # inputs: catalogues, spectra, light curves, encoder caches
export FAME_OUT=/path/to/outputs    # run dirs, label tables, sky split, probe results (default: repo root)
export FAME_CONTAINER=image.sif     # optional: run the Python steps inside apptainer
```

All paths resolve through `util/paths.py` and `cluster/env.sh`. Configs use `${FAME_DATA}` and `${FAME_OUT}`.

---

## Reproducing the paper

Launchers live in `cluster/`. Each file's header gives its exact usage. Submit from the repo root after editing
the `#SBATCH --partition` line.

**1. Data and split.** Crossmatch master table, then the sky split (HEALPix nside 64, 15% test, 5% validation,
62″ buffer). Every encoder and the alignment module train on the train side only.
```bash
sbatch cluster/rebuild_multimodal_master.sbatch
huggingface-cli download Ilayk/FAME --include "data/sky_v1/*" --local-dir hf_fame
export FAME_SKY_SPLIT=$PWD/hf_fame/data/sky_v1
# or rebuild it: analysis/sky_split_{gaia_coords,tess_coords,build,audit}.py
```

**2. Encoders.** Spectral encoders: `src/{gaia,apogee,galah,lamost}.py --config configs/encoders/<survey>_leakfree.yaml`.
Light-curve encoders: see [`lightcurve_encoders/`](lightcurve_encoders/README.md). Or download the trained ones
from Hugging Face. Then write the feature caches:
```bash
sbatch cluster/encode_caches.sbatch gaia      # also apogee, galah, kepler, tess; lamost needs 4 GPUs
```

**3. FAME.**
```bash
sbatch cluster/train_fame.sbatch                    # adopted model, configs/alignment/fame.yaml
sbatch cluster/train_fame.sbatch fame_no_smooth     # or any stem in configs/alignment/ablations/
```
`ablations/` holds the seed twins (`fame_s2`, `fame_s3`), the unfactorized baseline (`unfactorized*`), FAME-SSL
(`fame_ssl`) and the appendix arms (`permgraph`, `coordhead25`, `no_residual`, `cka10`). One run takes about
7 hours on one GPU. The first run computes the $L_\text{smooth}$ density; to reuse the published one,
copy `data/smooth_density_fame*.npz` from Hugging Face into `$FAME_OUT/multimodal_alignment/labeled_datasets/`.

**4. Results.**

| paper item | launcher |
|---|---|
| Label-efficiency ladder, ablation table | `probe_ladder.sbatch`, `probe_ladder_unfactorized.sbatch`, `supervised_label_efficiency_{prepare,train}.sbatch` |
| Smoothness and geometry ($R^2_\text{Toep}$, UMAPs) | `smooth_latent_compare.sbatch` |
| AION-1 comparison | `fetch_gaia_xp.sbatch`, `external_aion.sbatch`, `external_fame.sbatch`, `external_matched.sh`, `external_fame_gaia.sh` |
| SpecCLIP, Leung & Bovy, DESA | `specclip.sbatch`, `leung_bovy.sbatch`, `desa.sbatch` |
| FAME-SSL rows | `encode_caches_ssl.sbatch`, `external_fame_ssl.sbatch`, `specclip_ssl.sbatch`, `desa_ssl.sbatch`, `probe_ladder_ssl.sbatch` |
| Withheld surveys vs supervised | `withheld_modalities.sbatch`, `supervised_mdrop.sbatch`, `crossmodal_unimodal.sh` |
| Rare populations | `anomaly.sbatch` |
| Cross-modal generation | `flow_tokens.sbatch`, `flow.sbatch` |
| Appendix comparisons | `external_appendix.sbatch` |

External baselines need their own repositories: [AION-1](https://github.com/PolymathicAI/AION),
SpecCLIP, [astroNN_stars_foundation](https://github.com/henrysky/astroNN_stars_foundation) (Leung & Bovy) and DESA.
The launchers say where each is expected.

---

## Repository layout

| path | what |
|---|---|
| `multimodal_alignment/alignment/` | FAME model and objective (`module.py`, `latent_backbone.py`, `options/`) |
| `multimodal_alignment/training/` | trainer (`train_alignment.py`) |
| `multimodal_alignment/evaluation/`, `evaluation/` | probes, fine-tune tasks, scorecards |
| `multimodal_alignment/baselines/`, `generative/` | supervised baseline, flow models |
| `nn/`, `src/`, `dataset/`, `transforms/` | encoder architectures, per-survey training entry points, data loading |
| `lightcurve_encoders/` | Kepler and TESS encoder training |
| `encoder_cache_pipeline/` | runs frozen encoders over the master table |
| `analysis/`, `scripts/` | figure and table scripts, data builders |
| `configs/` | `alignment/` and `encoders/` |
| `cluster/` | Slurm launchers |

**Encoder provenance.** The encoders were trained on a separate cluster from snapshots of this code. The light-curve
scripts gained an evaluation-only flag after training; the training path is unchanged. `src/gaia.py` was edited
after the Gaia XP encoder was trained, and the exact earlier version is not kept. The spectral trainers and the
shared `nn/` and `dataset/` code were not checked file by file against the training runs. The released
checkpoints are the ones every number in the paper uses.

---

## License

MIT. See [LICENSE](LICENSE).

---

## Citation

```bibtex
@inproceedings{kamai2027fame,
  title     = {{FAME}: Factorized Astronomical Multimodal Embeddings},
  author    = {Kamai, Ilay and Perets, Hagai B. and Bronstein, Alex M.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
