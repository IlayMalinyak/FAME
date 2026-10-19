# Activity-v2 Kepler rotation-period (Prot) model

Reference for the activity-v2 Prot model used in the Kepler period catalogs (MS and
giant/subgiant). One architecture, two self-supervised (SSL) variants —
**DualFormer** (causalFM duality) and **SimSiam** — that differ *only* in the SSL loss
term; everything else (backbone, head, meta, optimiser, bf16) is identical. Diagrams:
`paper/figures/architecture/activity_v2_{simsiam,dualformer}_architecture.tex`.

---

## 1. Task & inputs

Predict the surface rotation period `Prot` from a single Kepler long-cadence light
curve, with calibrated quantiles. Target is **log10(Prot)** (`prot_transform: log10`).

**Input:** 6-channel tensor, `seq_len = 21600` (450 d @ 30-min cadence). Channels
(see `data_preprocessing.md`):

| # | channel | what |
|---|---------|------|
| 0 | flux_std | flux, z-scored `(x−mean)/std` |
| 1 | flux_med | flux, median-normalised `x/median` |
| 2 | proxy_long | activity amplitude envelope, 6·Prot window |
| 3 | proxy_mid | activity amplitude envelope, 1·Prot window, high-pass |
| 4 | ACF | autocorrelation (z-scored over lags) |
| 5 | LS | Lomb–Scargle / FFT magnitude |

Plus one **meta scalar** `Prot_ci_width` (the canonical run's 80% CI on Prot), fed to
the prediction head. **Augmentation:** two independent random 450-d crops → two views
`x1, x2` (NaN→0 only; no noise/masking — those are TESS-only).

---

## 2. Architecture

Two stages: a **shared encoder** (`DoubleInputRegressor`) applied to each view, and a
**DualFormer cross-attention** head that couples the two views and predicts Prot.

### 2.1 Shared encoder — `DoubleInputRegressor`
The 6 channels are split between two complementary streams:

- **Astroconformer** (time-domain): first 4 channels `[:4]` = flux_std, flux_med,
  proxy_long, proxy_mid. Self-attention conformer, 5 layers, `encoder_dim 1024`,
  stride 49, continuous RoPE → **440** flux tokens. The heavy stream (~79M params).
- **CNN encoder** (freq/summary): last 2 channels `[4:]` = ACF, LS. 7 `Conv1d` (6
  down-sampling stages, dims `[32,64,128,256,512,1024]`, kernel 3, + a final
  1024→1024) → **337** feature tokens (~6M).
- The two streams' tokens are **concatenated along the token axis**
  (`440 + 337 = 777`) and passed through a **Conformer mixer** (1 layer,
  `encoder_dim 1024`, 8 heads, deepnorm, token-position RoPE) → token embeddings
  `z ∈ R^{B×T'×1024}`, `T' = 777` (~4M).

The same encoder instance (shared weights) processes both views → `feat1, feat2`,
each `[B, 777, 1024]`.

### 2.2 Head — `DualFormerLC` / `DualViewLightCurveModel`
- **DualFormer cross-attention** over the two views: input tokens are down-projected
  `Linear(1024 → 512)`, then 6 `DualFormerBlock`s at `embed_dim 512`, 8 heads,
  `ffn_dim 2048`, `attention_type: cross` (bidirectional — each view attends to the
  other). Cross-attention is **length-preserving**: each view keeps its 777 tokens
  through all 6 layers.
- **Pooling happens once, at the end:** after a final LayerNorm, mean-pool over the
  777 tokens → one `[B, 512]` vector per view.
- **Meta:** `Prot_ci_width` `[B,1]` is projected `meta_proj: Linear(1 → 256)`
  (`latent_dim = 1024/4 = 256`) and concatenated onto the pooled vector →
  **`emb` width `512 + 256 = 768`** per view.
- **Two outputs per view, two destinations** (standard SimSiam/BYOL split):
  - `emb` (768-d) → the **Prot prediction head** (regression).
  - `proj = projection_head(emb)` (768-d) → **only** the SSL loss `L_SSL`. There are
    2 **independent, asymmetric** projection matrices A, B (`mod_idx 0/1`,
    `Linear(768→768, bias=False)`), not A and Aᵀ.
- **Prediction head** (`prediction_head1/2`): a 2-layer MLP per view,
  `LayerNorm(768) → Linear(768→384) → GELU → Dropout(0.1) → Linear(384→5)`,
  mapping `emb` → 5 quantiles of log10(Prot). `predict_both_views: true`, final
  prediction `= ½(pred1 + pred2)`.

### 2.2a Dimension trace (one view)

| stage | shape | note |
|-------|-------|------|
| input view `x` | `[B, 6, 21600]` | 6 ch, 450 d @ 30 min |
| Astroconformer (ch `[:4]`) | `[B, 440, 1024]` | flux tokens |
| CNN encoder (ch `[4:]`) | `[B, 337, 1024]` | feature tokens |
| concat along tokens | `[B, 777, 1024]` | `T' = 777` |
| Conformer mixer (+RoPE) | `[B, 777, 1024]` | `z`, `d_model = 1024` |
| DualFormer `Linear(1024→512)` | `[B, 777, 512]` | down-project to `embed_dim` |
| 6 cross-attn blocks (512, 8h, ffn 2048) | `[B, 777, 512]` | length preserved |
| LayerNorm + mean-pool | `[B, 512]` | pooled once, at the end |
| + meta `meta_proj(1→256)`, concat | `emb` `[B, 768]` | `512 + 256` |
| projection head A/B `Linear(768→768)` | `proj` `[B, 768]` | → `L_SSL` only |
| Prot head `768→384→5` (on `emb`) | `[B, 5]` | 5 CQR quantiles |
| average two views | `[B, 5]` | `½(pred1+pred2)` |

Three widths to keep distinct: **1024** = encoder/token width (`d_model`); **512** =
DualFormer's internal attention width (`embed_dim`); **768** = the *output* embedding
`embed_dim + latent_dim` once the meta latent is concatenated (with `use_meta` off,
`latent_dim = 0` and the head input is just 512).

### 2.3 Parameter count (129.6M total)

| component | params | share |
|-----------|--------|-------|
| Astroconformer (enc2) | 79.0 M | 60.9% |
| DualFormer head | 39.6 M | 30.5% |
| CNN encoder (enc1) | 6.0 M | 4.6% |
| Conformer mixer | 4.2 M | 3.2% |
| prediction heads | 0.9 M | 0.7% |
| meta projection | <0.01 M | — |
| **total** | **129.6 M** | 100% |

---

## 3. Losses

The training objective combines a supervised quantile-regression term and a
self-supervised term, mixed by `alpha = 0.5` and with the SSL term itself an equal
mix of a duality and a covariance component:

```
L      = alpha * L_reg + (1 - alpha) * L_ssl                 (alpha = 0.5)
L_ssl  = 0.5 * (L_dual + L_cov)
=>  L  = 0.5 * L_reg + 0.25 * L_dual + 0.25 * L_cov
```

Authoritative code: `DualFormerTrainer` (`nn/train.py:817`) — `_ssl_loss` (921),
`_duality_loss` (884), `_cov_loss` (863), `_combine_losses` (1210); criterion `CQR`
(`nn/optim.py:64`). `alpha` is the `DualFormerTrainer` default 0.5 (the config's
`ssl_weight` feeds only the contrastive-trainer path, not this one).

### 3.1 Supervised — multi-quantile pinball  `L_reg`
Five quantile heads `Q = {0.10, 0.25, 0.50, 0.75, 0.90}`, on log10(Prot). For each
quantile `q`, error `e = y - yhat_q` and the pinball loss `rho_q(e) = max((q-1)e, q e)`:

```
L_reg = mean over {batch, label, quantile}  of   w_label * rho_q(y - yhat_q)
```

with per-label weight `w = [1.0]` (Prot only). Applied only to labelled stars (NaN
targets masked); the SSL term uses **all** stars. This is the plain quantile
(pinball) loss — the *conformal* (CQR) step is **not** part of the training loss; it
is applied post-hoc at inference (validation-fit split-CQR; see §5).

### 3.2 Self-supervised — DualFormer duality  `L_dual`
Computed on the two augmented views' projection/embedding outputs
`(p1, p2, e1, e2)`, each of shape `(B, D)` (batch `B`, feature dim `D`). For each
sample `i` the two views are collapsed to a single **bilinear interaction scalar**
(inner product over the feature dim `d`):

```
a_i = <p1_i, e1_i> = sum_d p1_{i,d} * e1_{i,d}          # scalar, one per sample
b_i = <e2_i, p2_i> = sum_d e2_{i,d} * p2_{i,d}          # scalar, one per sample
```

**Matching (duality) term** — MSE between the two views' interaction scalars:

```
L_match = (1/B) * sum_i (a_i - b_i)^2
```

**Variance hinge** `L_var` — forces each interaction scalar to keep a spread of at
least 1 across the batch, so the network can't satisfy `L_match` by collapsing the
interaction to a constant (eps = 1e-4):

```
sigma_a = sqrt( Var_i(a_i) + eps )
sigma_b = sqrt( Var_i(b_i) + eps )
L_var   = relu(1 - sigma_a) + relu(1 - sigma_b)
```

**Combined:**

```
L_dual = L_match + lambda_var * L_var          (lambda_var = 1)
```

(`duality_type='quadratic'`, `ssl_objective='duality'`; `nn/train.py:_duality_loss`.)
The per-step `std_1`/`std_2` prints are `sigma_a`/`sigma_b` and monitor collapse.

Note the two anti-collapse regularisers act on **different objects**: `L_var`
constrains the spread of the *scalar* interactions `a_i, b_i` across the batch (a
1-D quantity), whereas `L_cov` (§3.3) decorrelates the *feature dimensions* of the
projection vectors `p1, p2` (the off-diagonals of their `D x D` covariance). They
overlap only indirectly — pushing `Var_i(a_i)` up tends to spread the per-feature
contributions and so can incidentally lower some feature covariances, but `L_var`
does not target the covariance matrix that `L_cov` penalises.

### 3.3 Self-supervised — covariance regulariser  `L_cov`
VICReg-style off-diagonal decorrelation on the two projection vectors `p1, p2`
(shape `(B, D)`; `_cov_loss`, `nn/train.py:863`). Centre each over the batch,

```
p1c = p1 - mean_i(p1),   p2c = p2 - mean_i(p2)             # shape (B, D)
```

form the (cross-)covariance matrices (D x D; denom = max(B-1, 1)),

```
C1  = (p1c^T @ p1c) / (B-1)      # within view 1
C2  = (p2c^T @ p2c) / (B-1)      # within view 2
C12 = (p1c^T @ p2c) / (B-1)      # cross view
```

and penalise the sum of squared **off-diagonal** entries of each, normalised by `D`:

```
L_cov = (1/D) * [ sum_{i!=j} (C1)_ij^2  +  sum_{i!=j} (C2)_ij^2  +  sum_{i!=j} (C12)_ij^2 ]
```

The first two terms are the standard VICReg covariance term (decorrelate distinct
feature dimensions within each view); the third is a DualFormer addition that also
decorrelates *distinct* feature dimensions **across** the two views (the diagonal
`i=j` cross terms are excluded by `off_diagonal`). Computed on the projections only,
not the embeddings.

### 3.4 IMPORTANT: `lambda_cov` is inert here — `no_cov` is a misnomer
The config sets `lambda_cov: 0` and the run is named `..._no_cov_...`, **but that value
never reaches the loss for this model.** `ssl_method: 'dualformer'` dispatches to
`DualFormerTrainer` (`src/kepler.py:1324`), whose constructor call (lines 1325-1344)
does **not** pass `lambda_cov`; it takes the default `0.0`, stores it
(`nn/train.py:844`) and **never reads it**. `_combine_losses` adds
`0.5 * (L_dual + L_cov)` unconditionally, and the train step computes
`cov_loss = self._cov_loss(...)` with no `lambda_cov` factor (`nn/train.py:1223, 1273`).
So the covariance term **is active**, at total weight `0.25`.

`lambda_cov` is a real knob only for the *other* SSL paths: the VICReg / contrastive
trainer multiplies `covariance * self.lambda_cov` (`nn/train.py:2942, 3098, 3253`), and
`src/kepler.py:1366` passes `data_args.lambda_cov` to that `ContrastiveTrainer` (the
`else` branch, `ssl_method` = `vicreg`/`contrastive`) — a trainer this model never
instantiates. Hence `lambda_cov: 0` in these configs is a no-op.

Verified from the training log
`athena/iucc_logs/kepler_activity_v2_protonly_logprot-51855.out`: the per-step
`cov=` value is nonzero and is optimised down over training
(`cov ~ 0.7-1.0` early -> `~ 5e-4` by batch 49,500) — i.e. it is a live gradient
term, not a disabled one. Bottom line: these runs are DualFormer duality **+**
covariance decorrelation; the `no_cov` label reflects the intended config, not the
executed loss.

### 3.5 SSL-objective ablation
`L_dual` above is the default `ssl_objective='duality'`. The same flag also offers:
- **SimSiam:** `-0.5 * [cos(p1, sg(e2)) + cos(p2, sg(e1))]` (stop-grad `sg`);
- **VICReg:** `MSE(p1, p2) + lambda_var * hinge(std)` (invariance + variance);

both consumed in `DualFormerTrainer._ssl_loss`; `L_cov` is still added for every
objective. `ssl_method` stays `dualformer` throughout. Duality was the strongest on
MS (see §6).

---

## 4. Training

| setting | value |
|---------|-------|
| optimiser | AdamW, `max_lr 4e-5`, `weight_decay 1e-6` |
| schedule | OneCycle, `warmup_pct 0.15`, `steps_per_epoch 3500` |
| precision | **bf16** autocast (B200) |
| batch | `batch_size 64`/GPU × 8 GPUs ≈ 512 effective; `num_workers 10` |
| epochs | up to 1000, early-stop patience 100 (val total loss) |
| SSL weight | `ssl_weight 0.5` → `L = ½·L_reg + ½·L_SSL` |
| SSL hinge weights | `lambda_inv 1`, `lambda_var 1`, `lambda_cov 0` |
| target | log10(Prot), quantiles `[0.1,0.25,0.5,0.75,0.9]` |
| population split | Godoy-Rivera `flag_CMD`: `ms` vs `giant_subgiant`; 80/10/10, seed 1234 |
| checkpoints | early-stop on total val loss; second ckpt kept on best reg loss; SIGTERM-safe + `--resume` |

**Data:** consensus Prot labels = `consistency_merge_prot` over 4 catalogs (lightpred,
santos, mcq14, reinhold), ≥2 agreeing within 20%, label = mean of the agreeing subset.
Population sizes: **MS** 148,746 stars / 41,650 Prot labels; **giant/subgiant** 45,205 /
2,943. Trained from scratch per population.

Preemption-safe (SIGTERM checkpoint + `--resume`); see `cluster/*.sbatch`.

---

## 5. Inference & catalog

Deterministic **sliding-window** inference (`--sliding-window --sliding-split full
--sliding-stride-days 90`): tile each light curve into overlapping 450-d windows, both
views = the same window → deterministic per-window prediction. Per star: median of the
window medians; **epistemic** UQ = std over windows; **aleatoric** UQ = CQR width. A
prior full-dataset pass writes features for the UMAP layout. Build + plots:
`analysis/build_ms_giant_catalogs.sh` (or `build_ms_simsiam_catalog.sh` for the SimSiam
variant) → windowed catalog + UMAP + Teff–Prot/UQ figures + Rossby diagram + dashboard
CSV.

---

## 6. SSL-objective comparison (MS, held-out test, sliding-window, n=4,187)

Both rows use the **deployed sliding-window inference** (overlapping 450-day windows,
stride 90 d, per-star aggregation) — the same protocol as every other test-set number in
this card — so the two objectives are compared apples-to-apples.

| SSL objective | R²(log) | acc@10 | acc@20 | RMSE | medrel |
|---------------|---------|--------|--------|------|--------|
| duality loss | **0.973** | **0.861** | **0.952** | 2.36 d | **0.033** |
| VICReg | 0.958 | 0.814 | 0.947 | 2.36 d | 0.043 |

**duality loss > VICReg**, in a narrow band — the duality objective is not load-bearing for
the Prot catalog; the supervised head + 6-channel input dominate. See `proxy_experiments.md`
(Exp 4).

---

## 7. Key files

- Model: `nn/lc_models.py` (`DualFormerSimSiam`, `DualViewLightCurveModel`),
  `nn/models.py`, backbone in `nn/` (`DoubleInputRegressor`, `Astroconformer`,
  `CNNEncoder`, `ConformerEncoder`); trainer `nn/train.py` (`DualFormerTrainer`,
  `_ssl_loss`).
- Configs: `configs/kepler_activity_v2_protonly_{ms,giant}*.yaml`
  (SSL variants: `*_simsiam.yaml`, `*_vicreg.yaml`).
- Preprocessing: `transforms/transforms.py`; spec in `paper/data_preprocessing.md`.
- Diagrams: `paper/figures/architecture/activity_v2_{simsiam,dualformer}_architecture.tex`.
