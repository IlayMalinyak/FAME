# Alignment-objective and architecture ablations — consolidated paper reference

**Compiled 2026-07-19** from `ABLATION.md`, `EXPERIMENTS_FULL.md` §3, run-dir `config.json`/eval reports, and a fresh audit of `logs/`. This document answers one question for the paper: **which ablation numbers are quotable, which are stale, and what (if anything) still needs to be run.**

## TL;DR

1. **The objective comparison (DualFormer vs VICReg vs JEPA) is NOT stale** — it was quietly re-run on modern footing on 2026-06-08 as the `align_vanilla_{dualformer,jepa,vicreg}` triad (full aligned set, aux side-channel, post-cache-fix evaluator). ABLATION.md (last edited 2026-06-01) never recorded it. **This triad is the quotable comparison.**
2. The original v6/v7 sweep numbers are **triply compromised** (pre-cache-fix grading, obsolete backbone, buggy early-stop metric) — cite them only as history, never as the comparison.
3. ~~One cell is genuinely missing~~ — **closed 2026-07-19** (§5). DualFormer/JEPA were run on the promoted **Perceiver-IO backbone** and **both collapse there too** (shared eff-rank 1.06 and 2.6–3.4 of 64, vs VICReg's 9.6–10.6; retrieval R@1 0.49 / 0.22 vs 1.00). The objective conclusion now holds on both the v1-projection footing (§1) and the promoted backbone (§5).

## 1. The quotable objective comparison — `align_vanilla_*` (2026-06-08)

Full aligned min2 set, 13-d aux, identical optimizer/trainer, canonical objective recipes, evaluated with the post-2026-05-24 cache-target-era evaluator. v1 per-modality-MLP projection path (deliberately no Perceiver — objective-only isolation).

| Objective | Retrieval R@1 | Shared eff-rank ratio | Verdict |
|---|---|---|---|
| VICReg | **0.9987** | **0.509** | healthy — winner |
| DualFormer | 0.0002 | 0.016 | collapsed (rank ~1) |
| JEPA | 0.0002 | 0.075 | collapsed |

Sources: `logs/align_vanilla_{vicreg,dualformer,jepa}/alignment_eval_report.md` + `config.json`.

**Collapse mechanism (documented in the loss traces, not previously written up):**
- DualFormer's variance hinge acts on the **scalar duality dot-product**, not per-dimension, and every DualFormer recipe ships `df_lambda_cov = 0` and `df_lambda_var_dim = 0` — nothing resists dimension collapse. The live trace shows it: `logs/align_vanilla_dualformer/train_losses.csv` has the variance term → 0.000000 by ep 59 while covariance rises and the shared space collapses to eff-rank 0.016.
- JEPA has **no explicit anti-collapse term at all** (stop-grad + optional residual supervision only; `alignment/options/jepa.py`).
- This corroborates the independent v8 finding that even VICReg collapses at λ_cov = 0 (eff-rank 1.4, retrieval 0.48): **the covariance gradient is load-bearing**.

**Do not over-claim from downstream:** DualFormer/JEPA encoders still reach age R² ≈ 0.856–0.859 on `unfrozen_tx` fine-tunes (EXPERIMENTS_FULL.md §4.6) because age rides the raw single-modality `z_i` upstream of the bottleneck — downstream age parity is *not* evidence the alignment survived. Cross-modal retrieval/eff-rank are the alignment verdict.

## 2. The historical v6/v7 sweep — history only, not quotable

| Run | Objective | R@1 | EffR | Status |
|---|---|---|---|---|
| align_v6/v7_dualformer | dualformer | 0.002 | 0.016 | collapsed |
| align_v6_jepa / v7_jepa | jepa | 0.286 / 0.014 | 0.055 / 0.030 | collapsed |
| align_v6/v7_vicreg | vicreg | 0.927 / 0.978 | 0.276 / 0.222 | healthy |

Why not quotable: (a) **grading** — pre-2026-05-24 cache-target fix, so Check 3/6 rows are deflated on Kepler Prot and pure noise on TESS log_Prot (the "alignment destroys Prot" framing from this era is formally RETRACTED); (b) **backbone** — pre-v10 dual-stream, no smoothness/aux/Perceiver; (c) **early-stop** — the `total` metric bug (froze v7 vicreg at ep 18). Note the v7 YAML configs no longer exist in `configs/` — only `logs/align_v7_*/config.json` snapshots.

## 3. The VICReg-line architecture/regularization ablations (quotable, with noted gradings)

These are within-VICReg ablations that produced the promoted encoder. Chronology and one-line verdicts (full narratives in EXPERIMENTS_FULL.md §3.1–3.7):

| Ablation | Verdict | Where |
|---|---|---|
| v8: λ_cov ∈ {1, 0}, d_shared 20 | λ_cov=0 collapses; cov *gradient* load-bearing; d_shared=20 bottlenecks concepts → keep 64 | §3.1 |
| v9: capacity 1.11M→77.8M (70×) | concept recovery completely FLAT — concepts are frozen-encoder-bound; cross-tier detail confounded 3 ways (metric bug, label bug, λ_cov change) | §3.1 |
| v10: graph-Laplacian smoothness (λ=1) | fixes manifold fragmentation; **promoted** (`smooth1_einv`: R@1 0.998, mean alignment cost +0.006 R² over 10 targets) | §3.1 |
| Early-stop metric (recurring, 4 recurrences) | every composite metric was dominated by a saturating term; canonical fix `early_stop_metric: vicreg_inv` for VICReg (but see §3.6 einv trap under fixed queries) | §3.1/3.6 |
| v11: 13-d aux side-channel | alignment parity, max_CKA 0.707→0.526 (−25% shared/residual redundancy); **the Hunt+2024 catalog, not the model, delivered the age gains** | §3.3 |
| v12: pseudo-labeling ("learned truth") | DEFERRED — confirmation bias; more biased AND more overconfident per-cluster; alignment-eval completely missed it | §3.4 |
| astro_perceiver: latent self-attn + fixed decoder queries | **+0.088 Kepler Prot / +0.043 TESS log_Prot residual** — solved the rotation bottleneck; decomposition shows both pieces needed together; `einv` variant INVALID (inv satisfied by construction at ep 0) | §3.6 |
| min1 masked residual recon (promoted encoder) | single-pass ≈ two-pass (pick cheaper); λ_cov=1 wins {0,1,5}; downstream a wash vs astro — promotion is architectural (residual SSL objective defined for every star/modality-count) | §3.7 |

Grading caveat table: v10 rows are cache-target (canonical); v11/v12 rows are master.prot-graded (never re-evaluated post-fix — their *deltas vs each other* are meaningful, single-target numbers are not comparable to v10/astro rows); astro_perceiver and vanilla rows are post-fix.

## 4. Promoted-encoder hyperparameters (recovered 2026-07-19; closes EXPERIMENTS_FULL §10.1 item 1)

From `logs/align_perceiver_min1_recon1pass_cov1/config.json`:

- **Objective**: VICReg, λ_inv 25.0 / λ_var 25.0 / λ_cov 1.0 / cross-stream 0.0; smoothness 1.0 (k=8 k-NN graph in fixed (teff, logg) space); pair_weighting `inverse_sqrt`; early_stop `total`, patience 30.
- **Optimizer**: lr 1e-4 → 1e-5 (cosine), weight decay 1e-4, warmup 1000 steps, batch 256, bf16, max 200 epochs, seed 42.
- **Backbone**: d_model 256, L_mod 2, K=8 latents × d_lat 32, L_enc 2, L_self 2 (nheads 4), L_dec 1, fixed_decoder_queries true, d_shared 64, d_res 192, dropout 0.1, aux_dim 13.
- **Recon**: single_pass, mask_ratio 0.6, λ_recon 1.0, decoder hidden 256.
- **Data**: mode `aligned_min1` (pool 1,385,342), 300k stratified subset (uni_frac 0.5, val_frac 0.03).
- **Residual label supervision** (`modality_specific_targets` — the paper's consistency-vs-emergence ledger): kepler_lc {Prot, kmag_abs}, tess_lc {log_Prot}, lamost/apogee/galah {teff, feh}, gaia {teff}; plus smoothness reference labels {teff, logg}.

## 5. Objective × Perceiver — ✅ **RESULTS IN (2026-07-19). Both alternatives collapse; VICReg is the only non-collapsing arm.**

The 3-way objective comparison on the *promoted* recipe: identical Perceiver-IO backbone, data, recon, aux and residual supervision, with **only the shared-stream objective swapped**. The VICReg arm is the promoted encoder itself. Sources: `logs/align_perceiver_min1_recon1pass_{cov1,dualformer,jepa}/alignment_eval_report.md`.

### Headline table (quotable)

| Arm | Shared eff-rank / 64 (mean ratio) | Cross-modal retrieval R@1 | Check 1 logg R² (mean) | Check 3 residual R² (mean) | Concept-recovery logg_delta |
|---|---|---|---|---|---|
| **VICReg** (`_cov1`, promoted) | **9.6–10.6 (0.174)** | **1.000** | **0.867** | 0.890 | **−0.037** |
| DualFormer (`df_lambda_cov=1.0`) | 1.06 (0.018) | 0.490 | 0.357 | 0.892 | −0.404 |
| JEPA | 2.6–3.4 (0.051) | 0.221 | 0.119 | 0.845 | −0.659 |

`logg_delta` = drop in pooled logg R² when the shared token is removed from the concat — i.e. how much the shared stream actually contributes. It rank-orders the three arms identically to eff-rank and retrieval, and is the most paper-legible of the three.

Verdict metrics are eff-rank ratio and retrieval, as pre-registered. Both alternative arms lose the shared stream: DualFormer's shared token carries ~1 effective dimension, JEPA's ~3, against VICReg's ~10. **The conclusion of §1 reproduces on the promoted backbone** — this closes the "missing cell" of TL;DR item 3.

Provenance (verified 2026-07-19 against the Slurm logs, not just run-dir mtimes): jobs **124336** (dualformer) and **124337** (jepa), `RESTART_COUNT=0` on both, exp names and every eval metric matching the reports. Both jobs ran to completion — `[post-eval] OVERALL=FAIL` on each, full concept-recovery summaries (36 KB). JEPA's eval finished later (18:03) than DualFormer's because the 1.3M-star concept-recovery extraction runs after the partial report is written; a mid-eval snapshot of that run shows Check 10 as SKIP and should not be mistaken for a failed job.

### Mechanism (from the loss traces — the interesting part)

- **DualFormer collapsed, and neither of its two active terms defends shared-token dimensionality.** Verified in `config.json`: `df_lambda_duality 1.0 / var 1.0 / cov 1.0 / res 0.5`. Last val epoch (39, ~56 min): `duality=0.000179` (trivially satisfied), `covariance=0.000000`, `variance=1.861584`. Reading `alignment/options/dualformer.py`:
  - `lambda_var` is a hinge `ReLU(1−std(⟨proj_a,s_a⟩)) + ReLU(1−std(⟨s_b,proj_b⟩))` on the **scalar duality output** — max 2.0, so the observed 1.861584 means each duality scalar has std ≈ 0.07. It constrains one scalar per pair and says nothing about the 64 shared dimensions.
  - `lambda_cov` is an **off-diagonal-only** Frobenius penalty on `cov(s_i)`. A collapse toward a (near-)constant token drives off-diagonal covariance to exactly zero, so **`df_lambda_cov=1.0` paid no penalty and therefore provided no protection** — the trace shows it decaying 0.1379 → 0.0000 over training.
  - So mapping the promoted arm's `cov=1` onto DualFormer was the fairest available deviation from the historical locked `cov=0` recipe, and it bought nothing. This sharpens §1's mechanism: it is not merely that DualFormer recipes *ship* `cov=0`; turning cov on does not help, because the collapse is invisible to an off-diagonal penalty and the variance hinge guards the wrong quantity. The only term that would resist dimension collapse directly is the per-dimension hinge `df_lambda_var_dim` on `s_a`/`s_b` — present in the code, **0 in every recipe to date**, and the single obvious follow-up if the paper wants to give DualFormer a genuine shot.
- **JEPA collapsed as expected, having no anti-collapse term at all**: `jepa=0.000002` after 182 epochs (~2.6 h). State this asymmetry whenever the two are compared — JEPA was never given a knob to fail with.
- The pre-registered prediction ("both collapse; fixed decoder queries make cross-modal invariance trivial") is **confirmed**.

### Two methodological cautions this run surfaced

1. **Check 2 (cross-modal token similarity) is non-discriminative as thresholded — do not quote its PASS as evidence of alignment.** All three arms "PASS" at `mean_within=1.0000`. The signal is in `mean_between` (similarity between *different* stars): VICReg 0.030–0.083, DualFormer 0.998–1.000, JEPA ≈0.9999. Under collapse every star matches every other star, so within-pair similarity is 1.0 for free. Quote `mean_between`, or the within/between gap, never the PASS alone.
2. **Checks 1/3 ride the residual and mask the collapse**, as anticipated. DualFormer's residual R² (0.892) is *indistinguishable from* the promoted arm's (0.890) — teff/feh/Prot are recovered normally while the shared stream is dead. JEPA is the only arm whose residual also degrades (Kepler Prot R² 0.353 vs 0.893/0.891). Check 1 (logg, read off the shared token) does track the collapse and is the one classic check that survives as a diagnostic.

Caveats to carry: **smoothness is VICReg-only** (no analog in the other two objectives), so the VICReg arm has one regularizer the others lack — the comparison is "promoted recipe vs. objective-swapped clones", not a fully matched-regularizer contest. Separately, the VICReg arm's retrieval R@1 = 1.0000 on every pair is **saturated**: it is a healthy/collapsed discriminator, not a graded quality measure, so do not report it as a margin over §1's 0.9987.

### As-submitted configuration (retained for reproducibility)

To claim "the collapse persists on the promoted Perceiver-IO backbone":

- ✅ Configs created: `configs/alignment_perceiver_{dualformer,jepa}.yaml` — **exact clones of the promoted run's recipe** (`alignment_perceiver_min1_recon1pass_cov1.yaml`: Perceiver-IO backbone `L_self: 2` + `fixed_decoder_queries: true`, 13-d aux, `mode: aligned_min1` 300k stratified subset, residual masked-recon SSL single_pass mask 0.6 λ=1, residual supervision) with ONLY the shared-stream objective swapped. Verified programmatically: training + backbone blocks byte-equal to the promoted config; all objective keys pass the trainer whitelist; the recon path and `ReconDecoder` construction are option-agnostic in `train_alignment.py`.
  - dualformer arm: `df_lambda_duality 1.0`, `df_lambda_var 1.0`, **`df_lambda_cov 1.0`** (maps the promoted arm's cov=1 anti-collapse — a deliberate deviation from the historical locked cov=0 recipe, giving dualformer its fairest shot), `df_lambda_res 0.5`.
  - jepa arm: `jepa_lambda_res 0.5`, predictor mult 2.0. ⚠️ JEPA has **no anti-collapse knob at all** — the cov=1 mapping has no analog; state this asymmetry when comparing.
  - The vicreg arm of this 3-way comparison is the promoted run itself (`align_perceiver_min1_recon1pass_cov1`).
- ✅ Sbatches created: `cluster/train_perceiver_{dualformer,jepa}.sbatch` (exp names `align_perceiver_min1_recon1pass_{dualformer,jepa}` so the log dirs sit next to the cov-sweep siblings; cycle-2: `--account=cycle2_iit_perets_prj --partition=power-gpu --qos=spot_320`, 1 GPU, 24 h cap; expected ~1–2 h each — the cov1 arm ran 55 epochs in ~1.1 h on the same 300k subset — inside the 4 h spot preemption-exempt window). **Submit from a login node.**
- Residual risk (minor): JEPA's startup direction-selection diagnostic has not previously run under `mode: aligned_min1` (unimodal stars contribute no pairs); the 5k subsample still contains multimodal pairs, so it should proceed — if it errors, fall back to `mode: aligned` for the jepa arm and note the data-mode difference.
- **No code changes needed**: both losses are backbone-agnostic (consume `shared_tokens`/`residual_tokens`; "works with v1/v2/v2.1/v3" per `alignment/options/dualformer.py` docstring); trainer dispatch for `--option dualformer|jepa` is live in `training/train_alignment.py`; aux and recon are objective-agnostic. **Smoothness is VICReg-only** — for a fair comparison either drop it in all arms or flag it as VICReg-specific.
- Early-stop: use `total` (vicreg_inv is undefined for these objectives and degenerate under fixed queries anyway).
- Cost: vanilla_dualformer logged ~114 s/epoch on full data, early-stopped ep 59 → **~2 h/run × 2 runs on 1 B200** plus eval.
- Expected outcome: collapse again (fixed decoder queries make cross-modal invariance trivial, removing the pressure JEPA relies on) — still a publishable expected data point. Fairness note: if the paper wants DualFormer to have a real shot at *not* collapsing, sweep `df_lambda_cov > 0` and/or `df_lambda_var_dim > 0` (the per-dimension hinge exists in `alignment/options/dualformer.py` but is 0 in every recipe to date).

## 6. Action items for ABLATION.md — ✅ DONE 2026-07-19

- The three `align_vanilla_*` rows were added to the ABLATION.md run table (with a grading footnote: the `master.prot` tag is filename-based; the 2026-06-08 eval graded kepler Prot at cache-target level, residual R² 0.901).
- The collapse-mechanism diagnosis is now written up in ABLATION.md ("vanilla objective triad" narrative section).
- Note the ABLATION.md table still omits the `align_perceiver_min1_recon*` rows — regenerate with `scripts/build_ablation_table.py` if a complete table is wanted.
