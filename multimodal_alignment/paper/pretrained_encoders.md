# Pretrained per-modality encoders — training provenance (paper reference)

**Compiled 2026-07-19** by tracing every encoder cache in `/home/users/ilay.kamai/work/MultiLLM/data/encoder_cache/` back through its `metadata.json` → checkpoint → training config. Closes the EXPERIMENTS_FULL.md §10.1 item "upstream-encoder supervision status". Sources are tagged per section.

## Headline: all six encoders are LABEL-SUPERVISED (hybrid SSL + supervised)

No encoder is SSL-only. Every cache's `metadata.json` records a non-empty `labels` list; every training config sets `prediction_labels`; every model co-trains a regression head with the SSL term. **Any downstream recovery of teff/logg/feh/Prot must therefore be framed as *consistency*, not *emergence*** — with per-encoder nuance: each encoder saw only a specific label subset (e.g. Gaia saw only Teff, so logg/feh recovery from Gaia features is closer to emergence for that modality specifically).

| Modality | Cache | Dim | SSL component | Catalog labels in training loss | N cached |
|---|---|---|---|---|---|
| gaia | `gaia_full_678c76be68f3` | 512 | patch reconstruction (unmasked AE) | **TEFF only** | 5,722,848 |
| lamost | `lamost_full_ec1c9b3b2bef` | 2048 | patch reconstruction | teff, logg, feh | 5,132,389 |
| apogee | `apogee_full_69305c216b01` | 1024 | patch reconstruction | TEFF, LOGG, FE_H | 639,088 |
| galah | `galah_full_1ff938f07175` | 1024 | patch reconstruction | TEFF, LOGG, FEH, **VSINI** | 906,695 |
| kepler_lc | `kepler_activity_v2_d72d38d4ab60` | 768 | DualFormer duality (var, no cov) | Prot (wt 0.3), logg, kmag_abs | 193,951 |
| tess_lc | `tess_faithful_3labels_full_estop_7884537a1628` | 512 | per-branch duality + multiplicative recon | Prot, logg, Tmag_abs + **sector CE** | 1,503,773 |

All caches share the same layout: `metadata.json` + `features.npy`-style arrays + `predictions.npy` + `targets.npy` (cached supervision targets — these are what the 2026-05-24 cache-target grading fix grades against).

## The four spectral encoders — one recipe (`SpectralViT`)

Common design (`MultiDESA/nn/spectra_models.py:587-732`; per-survey `configs/{gaia,lamost,apogee,galah}.yaml`):
1-D ViT over the spectrum, 12 transformer layers, embed dim = cache dim, CLS token → quantile regression head (5 quantiles), patch tokens → linear reconstruction decoder. Objective `L = 0.5·L_reg + 0.5·L_recon` (`ssl_weight 0.5`, `_combine_losses` in `nn/train.py`); reconstruction is a plain (unmasked) autoencoder MSE. SSL runs on all spectra (NaN-label rows kept); supervision on the labeled subset (NaN-masked).

| | gaia | lamost | apogee | galah |
|---|---|---|---|---|
| Input | BP/RP XP sampled spectra, 340 pts, RobustScaler on raw flux (no continuum norm) | optical spectra, 4096 pts, continuum-normalized | near-IR spectra, 8576 pts, continuum-normalized | optical 4700–7900 Å, 14420 pts, continuum-normalized |
| Patch size | 10 (34 patches) | 32 (128) | 32 (268) | 32 (~450) |
| Output dim | 1 (TEFF) | 3 | 3 | 4 (incl. VSINI) |
| Checkpoint | `logs/gaia/2026-03-08-00-00/gaia_SpectralViT.pth` | `logs/lamost/2025-11-02/23018/lamost_SpectralViT.pth` | `logs/apogee/2025-09-09/apogee_SpectralViT.pth` | `logs/galah/2026-03-24-00-00/galah_SpectralViT.pth` |

(All checkpoint paths under `/home/users/ilay.kamai/work/MultiDESA/`.)

## kepler_lc — `kepler_activity_v2` (768-d)

Full details in `paper/activity_v2_model_card.md`. Summary:
- **Architecture** (~129.6 M params): Astroconformer (5 layers, 1024-d, flux channels) ⊕ CNN encoder (ACF+LS channels) → 1-layer Conformer mixer → 6 DualFormer cross-attention blocks (512-d) → mean-pool ⊕ meta latent → **768-d embedding**.
- **Input**: 6 channels × 21,600 pts (450 d @ 30 min): flux_std, flux_med, two activity-proxy envelopes (6·Prot low-pass, 1·Prot high-pass), ACF, Lomb–Scargle; two random 450-d crops as views; meta scalar Prot_ci_width.
- **Objective**: `L = 0.5·CQR + 0.5·duality-SSL` (dualformer duality, λ_inv 1 / λ_var 1 / λ_cov 0). Labels **Prot (weight 0.3), logg, kmag_abs**, NaN-masked; Prot in bounds scale (not log10). This is the **3-label activity_v2 variant**, not the protonly variant.
- **Data**: 193,951 Kepler stars; consensus Prot from a 4-catalog consistency merge (lightpred, santos, mcq14, reinhold).
- **Checkpoint**: `logs/kepler/2026-05-12-14-24/kepler_dualformer_dualvar_no_cov_activity_v2_DoubleInputRegressor_best.pth` (ep-173 best-val).
- ⚠️ metadata's `model_class` string says "DualFormerSimSiam" — that's the wrapper class name; the SSL loss actually used is dualformer **duality** (config is authoritative).

## tess_lc — `tess_faithful_3labels_full_estop` (512-d)

From the MultiDESA causal line (`nn/causal_models.py` `CausalDualFormerFaithful`; `configs/tess_causal_faithful_3labels_full_estop.yaml`; see also `paper/models_summary.md` §7):
- **Architecture**: two independent branches (physics + instrument), each CNN + AstroConformer (5 layers, 512-d) with a per-branch DualFormer (4 layers); analysis representation = branch `emb1` (512-d). Multiplicative decoder (phys × inst → CNNDecoder) reconstructs channel-0 flux.
- **Input**: TESS QLP light-curve triplets (anchor/pos/neg), 4 channels × 1000 pts (std flux, median flux, ACF, FFT), 30-min resample, Tmag < 16.
- **Objective**: per-branch duality SSL (λ_dual 1 / λ_var 1 / λ_cov 0) + multiplicative reconstruction (λ 1) + physics-branch supervision (NaN-masked MSE on **Prot, logg, Tmag_abs**) + instrument-branch **sector classification** (CE, 100 classes). label_fraction 1.0; early-stop on val reg_loss.
- **Data**: 3,230,244 input rows → **1,503,773 multi-sector stars cached**. The alignment program uses this full estop cache (coverage) rather than the Prot-filtered one (~44k in crossmatch).
- **Checkpoint**: `logs/tess_causal_faithful_3labels_full_estop/2026-05-19-04-38/tess_causal_faithful_3labels_full_estop.pth`.

## Consistency-vs-emergence ledger (for the geometry/latent claims)

Combined supervision that touched the final representation, per stream:
- **Upstream encoders** (this doc): teff everywhere; logg everywhere except gaia; feh in the 3 spectro surveys; Prot in both LC surveys; vsini in galah; sector in tess.
- **Alignment stage** (promoted run `align_perceiver_min1_recon1pass_cov1/config.json`): residual-stream regression targets — kepler {Prot, kmag_abs}, tess {log_Prot}, lamost/apogee/galah {teff, feh}, gaia {teff}; plus the smoothness graph built in fixed (teff, logg) space.
- Consequence (already adopted in `latent_geometry/fourier_suite/results.md`): **all latent-geometry claims about teff/logg/feh/Prot structure are "consistency", never "emergence".** Genuinely unsupervised-at-every-stage quantities include: age, binarity, inclination, activity (logR′HK), abundances beyond Fe — these are the emergence candidates.

## Unrecovered facts (paper TODOs)

1. Exact parameter counts for the 4 SpectralViT encoders (gaia ≈38 M from .pth size; run `sum(p.numel())` per checkpoint).
2. Confirm the spectral trainer actually added the reconstruction loss every step (config says ssl_weight 0.5; the `_combine_losses` path supports it; the SpectralViT loop itself not audited).
3. Exact Gaia XP representation: sampled spectra vs continuous-representation coefficients, and the 340-pt grid definition (check the `gaia/hdf5_consolidated` builder).
4. Labeled-subset sizes (how many of each survey's spectra carried labels) — totals known, supervised-subset counts not in metadata.
5. Train/val split of the kepler activity_v2 3-label run (read `logs/kepler/2026-05-12-14-24/*_complete_config.yaml`).
6. Terminology cleanup: kepler metadata "SimSiam" string vs actual duality loss; galah checkpoint date 03-24 (metadata, authoritative) vs 03-25 (config block).
