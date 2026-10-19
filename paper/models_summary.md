# Models — architecture & parameters

Reference notes for the paper's Model section. Covers the three models compared in the
TESS-sector and TESS–Kepler experiments (§1 an at-a-glance table, §2 the shared encoder,
§3–5 each model, §6 the SSL objective, §7 the supervision head = SSL vs Hybrid, §8 training).

Sources: `nn/causal_models.py` (`LatentCausalV2HeavyNoAttn`, `SingleBackboneModel`,
`CausalDualFormerV2`, `_make_double_input_encoder`), `src/tess_causal.py` (loss / supervision),
and the four experiment configs `configs/tess_{arch,kepler}_{nostem,latent,vanilla}_*.yaml`.

---

## 1. At-a-glance

| paper name | class (`nn/causal_models.py`) | branches | representation z | ~params | SSL objective |
|---|---|---|---|---|---|
| **Hybrid SimCLR** (baseline) | `SingleBackboneModel` | 1 backbone | single `z` (W448) | ≈35 M | NT-Xent(anchor, positive) |
| **CausalFM** (data-space) | `LatentCausalV2HeavyNoAttn`, `use_stem=False` | 2 heavy, on raw input | `[z_phys ‖ z_inst]` = 304+304 = **608** | ≈35.5 M | per-branch NT-Xent + recon |
| **LatentCausalFM** (latent-space) | `LatentCausalV2HeavyNoAttn`, `use_stem=True` | 2 heavy, on shared stem | `[z_phys ‖ z_inst]` = 304+304 = **608** | ≈35.5 M | per-branch NT-Xent + recon |
| *CausalFM-DualFormer* (ablation) | `CausalDualFormerV2` | 2 branches + cross-attention | 256+256 = 512 | ≈38 M | per-branch duality / NT-Xent + recon |

- The three main models are **parameter-matched** (~35–35.5 M) by width so comparisons are
  not confounded by capacity. Exact counts recorded during development: CausalFM (nostem)
  ≈ 35.53 M, LatentCausalFM ≈ 35.55 M, Hybrid SimCLR (W448) ≈ 35 M. *(Verify with a
  `sum(p.numel())` at write-up time; the encoder-width configs are identical across the
  two causal models.)*
- **CausalFM and LatentCausalFM are the SAME class** (`LatentCausalV2HeavyNoAttn`); they
  differ by a single flag, `LatentCausal.use_stem` — this is the deliberate apples-to-apples
  control isolating "does the shared stem lift the causal split into a latent space" from
  every other architectural difference.
- The DualFormer variant (`CausalDualFormerV2`) is the *original* causalFM (cross-attention
  duality). It is shown only as an ablation row; layer-wise probes found its cross-attention
  destroys logg (logg-supervised R² ≈ 0.09 vs ≈ 0.33 for the no-attention topology), which is
  why the main CausalFM/LatentCausalFM drop it.

---

## 2. Shared encoder backbone (`DoubleInputRegressor`, `_make_double_input_encoder`)

Every model above is built from the **same encoder primitive** — a two-stream
`DoubleInputRegressor` that ingests the `[4, 1000]` light-curve tensor (channels: std flux,
median flux, ACF, FFT) and returns a token sequence. It has three stages:

1. **CNN encoder** (`CNNEncoder`) — 4 conv layers, channel dims `38 → 76 → 152 → 304`,
   kernel 3, stride 1, GELU, dropout 0.1. `in_channels = 2` → consumes the **ACF + FFT**
   channels (the frequency/lag stream). Produces ~62 tokens.
2. **Astroconformer** (`AstroConformer`) — 5 layers, `encoder_dim = 304`, 4 heads,
   conv+MHSA+FFN blocks, DeepNorm, post-norm, **continuous RoPE** + time embedding,
   stride 4, dropout 0.2. `in_channels = 2` → consumes the **two flux** channels
   (the time-domain stream). Produces ~250 tokens.
3. **Conformer mixer** (`ConformerEncoder`; RoPE) — 4 layers, `encoder_dim = 304`,
   4 heads, conv kernel 15. Mixes the concatenated CNN⊕Astro token sequence (~312 tokens).

The **representation `z`** used by every downstream head/probe is the **mean-pooled
mixer-output tokens** (`_pool` = mean over the token axis) → a 304-d vector per branch
(448-d for the single-backbone baseline, which is width-scaled). No cross-attention in the
main models — the mixer is a self-attention Conformer, not the DualFormer.

---

## 3. Hybrid SimCLR baseline (`SingleBackboneModel`)

Single-backbone control: **one** `DoubleInputRegressor` backbone, `z = mean-pool(backbone(x))`
(W448, feature_dim 448). No dual-branch split, no reconstruction. `Data.baseline_mode`
selects the training regime:

- `ssl`        → NT-Xent(anchor, positive) only (SSL projector: `Linear 448→256, BN, ReLU, Linear 256→128`).
- `supervised` → regression head on `z` only (no SSL).
- `hybrid`     → NT-Xent **+** regression head (the headline baseline, "Hybrid SimCLR").

Regression head (when present): `Linear(feat → feat/2) → GELU → Dropout(0.1) → Linear(feat/2 → out_dim·n_quantiles)`.

---

## 4. CausalFM — data-space causal factorization (`LatentCausalV2HeavyNoAttn`, `use_stem=False`)

Two **heavy** branches, each a full `DoubleInputRegressor` (CNN + Astroconformer + Conformer
mixer), applied **directly to the raw `[4,1000]` light curve** (`stem = Identity`,
`branch_ch = 4`):

- **physics branch**: `z_phys = pool(physics_encoder(anchor))`, `z_phys_pos = pool(physics_encoder(positive))`
- **instrument branch**: `z_inst = pool(instrument_encoder(anchor))`, `z_inst_neg = pool(instrument_encoder(negative))`

The two branches are separate encoders (not weight-shared). The analysis representation is
the concatenation `R = [z_phys ‖ z_inst]` (304+304 = 608). Reconstruction: a multiplicative
`Decoder(z_phys, z_inst)` regresses the pooled raw-input embedding `e_a = mean_T(anchor)`
(MSE). This is the "data-space" model — the causal split operates on the raw signal.

## 5. LatentCausalFM — latent-space causal factorization (`LatentCausalV2HeavyNoAttn`, `use_stem=True`)

Identical to §4 **except** a shared **stem** first lifts the input into a latent space, and
both heavy branches operate on that stem output:

- **stem** (shared): `Conv1d(4 → stem_hidden=32, k=1) → GELU → Conv1d(32 → stem_ch=16, k=1)`
  — a per-timestep 1×1 MLP (no temporal mixing), output `[B, 16, 1000]`. `branch_ch = 16`.
- branches, pairings, reconstruction target (`e_a = mean_T(stem(anchor))`), and z-concat
  are otherwise exactly as CausalFM.

> **The only difference between CausalFM and LatentCausalFM is `use_stem`.** CausalFM's
> branches see the raw 4-channel light curve; LatentCausalFM's branches see the 16-channel
> shared-stem latent. Same heavy encoders, same objective, same params — so any downstream
> difference is attributable to the latent lift, not architecture/capacity.

---

## 6. Self-supervised objective (per-branch, mirrors the causal split)

Both causal models use a **per-branch NT-Xent** contrastive loss on the pooled mixer tokens
(`Loss.objective: simclr`, temperature 0.5, projector `Linear→256→ReLU→Linear→128` per branch):

- **physics branch** pulls together the same star's two crops: `NT-Xent(g(z_phys), g(z_phys_pos))`
  — invariant to which crop/view (same-star positive).
- **instrument branch** pulls the anchor to its **negative** (different star, same instrument):
  `NT-Xent(g(z_inst), g(z_inst_neg))` — the instrument-invariance pairing that mirrors the
  data-space causal split.

Total SSL loss (simclr objective):
`L = λ_recon · L_recon + λ_simclr · (NTXent_phys + NTXent_inst) + λ_decorr · L_decorr`,
with `λ_recon = λ_simclr = 1.0`, `λ_decorr = 0` in the reported runs.

The class also supports `dualformer` (scalar duality + covariance), `vicreg`, and `jepa`
objectives via `Loss.objective`; the reported CausalFM/LatentCausalFM use `simclr`.

---

## 7. Supervision head — SSL vs Hybrid (both experiments run both)

Both causal models **always instantiate** two supervised heads on the pooled branch
representations (`_Head` = a small MLP):
- **physics head** on `z_phys` → `pred_physics` (regression: logg and/or log10 Prot; `output_dim · num_quantiles`).
- **instrument head** on `z_inst` → `pred_instrument` (classification: sector `num_cls=100` / telescope 2-class).

Whether these heads contribute to the loss is controlled at the trainer level
(`src/tess_causal.py`), giving the **SSL vs Hybrid** distinction:

| flag | effect |
|---|---|
| `use_physics_supervised: False` | **pure SSL** — heads exist but the physics-regression term is not added to the loss; labels only enter downstream linear probes. |
| `use_physics_supervised: True`  | **hybrid / supervised** — a masked-MSE physics-regression term `λ_reg · L_reg` is added to the SSL loss. |
| `use_instrument_supervised: True` | adds the instrument cross-entropy term (`pred_instrument` vs sector/telescope). |

Supervised regression loss (`_compute_loss`): the head predicts all quantiles; the **median
quantile** is compared to the target with a **NaN-masked MSE** — only labeled rows in the
minibatch contribute (`(pred_median − target)² · valid / Σvalid`). This is what lets a
partially-labeled batch train (unlabeled rows are simply masked out), and it is why the
supervision head can be turned on without requiring every star to carry a label.

**Label fraction** (`Data.label_fraction`, `_sample_semisup_df`): the semi-supervised knob.
At `label_fraction = 1.0` all labeled stars are used (the "Faithful" recipe); at `lf < 1`,
`lf·sample_size` labeled + `(1−lf)·sample_size` unlabeled stars are drawn and shuffled, so
the supervised term sees only that fraction. The reported experiments use `label_fraction:
1.0`. (A DDP-safe zero-grad path handles minibatches with zero labeled rows.)

> **Summary of the SSL/Hybrid axis:** every model can be run *SSL-only*
> (`use_physics_supervised: False`; representation learned purely from contrastive + recon,
> labels only for probing) or *Hybrid* (`use_physics_supervised: True`; the physics head's
> masked regression is co-trained with the SSL objective). The baseline's equivalent knob is
> `baseline_mode ∈ {ssl, supervised, hybrid}`. Both experiments report both regimes.

---

## 8. Training configuration (identical across the three models)

| setting | value |
|---|---|
| encoder width (`encoder_dim`) | 304 (causal models) / 448 (single-backbone baseline) |
| input | `[4, 1000]` (std flux, median flux, ACF, FFT) |
| supervised targets | logg, log10(Prot) (`prediction_labels: [logg, Prot]`) |
| SSL objective | `simclr` (per-branch NT-Xent), temperature 0.5 |
| loss weights | `λ_recon = 1.0`, `λ_simclr = 1.0`, `λ_reg = 1.0`, `λ_decorr = 0`, `λ_duality/var/cov = 0` (simclr) |
| optimizer | AdamW, `max_lr = 1e-4`, `weight_decay = 1e-4`, no scheduler |
| precision | bf16 autocast over forward + loss (no GradScaler) |
| batch size | 32 |
| epochs | up to 100 |
| params | ≈35–35.5 M (parameter-matched) |
| mode | `triplet` (anchor / positive / negative) |

**What changes between the two experiments** (see the data section): only the dataset and
the meaning of "instrument" — TESS-sector uses `TessTripletDataset` (positive = same star,
different sector; instrument classifier `num_cls=100`); TESS–Kepler uses
`TessKeplerPairDataset` (positive = same star, other telescope; instrument = 2-class
telescope, 27.4-day Kepler chunks). Model, width, objective, and training settings are
unchanged.

---

### Notes / TODO
- Exact parameter counts (≈35.53 M / 35.55 M / ≈35 M) are from development records; confirm
  with `sum(p.numel() for p in model.parameters())` per checkpoint before quoting in the paper.
- The channel→branch routing (ACF+FFT → CNN, flux → Astroconformer) is per the encoder's
  `_split_inputs` / the AGOP token map; for LatentCausalFM the shared stem mixes the 4 input
  channels, so the per-channel→branch correspondence is only clean for CausalFM (no-stem) and
  the single-backbone baseline.
