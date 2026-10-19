# Paper-preparation index — multimodal alignment program

**Updated 2026-07-19.** Map from paper sections to the authoritative source documents. The umbrella experiment log is `../EXPERIMENTS_FULL.md` (compiled 2026-07-17); the three docs in this directory were written 2026-07-19 to close its main gaps (data precision, encoder provenance, ablation quotability).

| Paper section | Authoritative doc(s) |
|---|---|
| **Data** (crossmatch, caches, splits, labeled sets) | `data_section.md` (verified numbers — supersedes EXPERIMENTS_FULL §2.1 where they differ); narrative provenance in EXPERIMENTS_FULL §2 |
| **Pretrained per-modality encoders** | `pretrained_encoders.md` (training provenance, supervision ledger); deep dives: `../../paper/activity_v2_model_card.md` (Kepler), `../../paper/models_summary.md` §7 (TESS causal) |
| **Alignment model + objective/architecture ablations** | `alignment_ablations.md` (what's quotable; incl. the previously-unrecorded `align_vanilla_*` triad); narratives EXPERIMENTS_FULL §3.1–3.7; run table `../ABLATION.md` (⚠️ missing the vanilla rows); promotion comparison `../RECON_COV1_VS_ASTRO.md` |
| **Downstream fine-tuning benchmarks** (age, Prot, activity, binarity) | EXPERIMENTS_FULL §4; results roll-up `../FINETUNE_RESULTS_SUMMARY.md` |
| **Inclination program** | EXPERIMENTS_FULL §5 (final recipe §5.8) |
| **Catalog science** (wide binaries, Rossby, amplitude–inclination, …) | EXPERIMENTS_FULL §6 |
| **Anomaly detection** | EXPERIMENTS_FULL §7; findings paper draft `../../paper/anomaly_detection_findings.md` |
| **Abundances + flow (Ba II, dust)** | EXPERIMENTS_FULL §8 |
| **Latent geometry** (Fourier/symmetry, label atlas, deformation, AGOP) | EXPERIMENTS_FULL §9 + §10.3; quantitative suite (authoritative where it disagrees with §9.4): `../logs/align_perceiver_min1_recon1pass_cov1/latent_geometry/fourier_suite/results.md` |
| **Figures** | `../plots/final_figs/` (PNG only, per owner convention); inventory EXPERIMENTS_FULL §9.11 |
| **LaTeX manuscript sections** | `sections/` — `data.tex` (2026-07-19, numbers from `data_section.md`; needs `booktabs`; cross-refs `sec:method`, `sec:encoders`); compile with `~/tectonic-musl` (no system TeX) |

## Status of EXPERIMENTS_FULL §10.1 missing items (as of 2026-07-19)

- ✅ **Alignment-stage hyperparameters** — recovered; `alignment_ablations.md` §4.
- ✅ **Upstream-encoder supervision status** — recovered (all 6 label-supervised hybrids); `pretrained_encoders.md`.
- ✅ **Per-modality/crossmatch counts** — computed; `data_section.md` (plus one correction: min1 single-modality fraction 86.3%, not ~90%).
- ✅ **Objective ablation — CLOSED 2026-07-19.** The 2026-06-08 `align_vanilla_*` triad (`alignment_ablations.md` §1) *and* the Perceiver-backbone cell (§5, run 2026-07-19) both give the same verdict: DualFormer and JEPA collapse, VICReg does not.
- Everything else in §10.1 (age_xgb sweep, flex-dropout definition, abundance per-element table, …) remains open.

## LaTeX convention (`sections/`) — venue NOT yet chosen

Sections are written **style-agnostic** (decision 2026-07-19) so the venue can be picked later:
bare `\section{...}` + `\label{sec:...}` fragments, no `\documentclass`/preamble/bibliography,
**no citation commands** (avoids the `\citep`-vs-`\cite` fork), `booktabs` the only package
dependency, tables kept narrow enough to survive a two-column layout. Each file opens with a
header comment naming the Markdown doc its numbers trace to — keep that up to date.
Written so far: `data.tex`. Next: `encoders.tex` (← `pretrained_encoders.md`),
`ablations.tex` (← `alignment_ablations.md`).

## Known post-compilation updates not yet folded into EXPERIMENTS_FULL (compiled 2026-07-17)

- **Objective × Perceiver ablation COMPLETE 2026-07-19**: `align_perceiver_min1_recon1pass_{dualformer,jepa}` both collapse on the promoted recipe (shared eff-rank ratio 0.018 / 0.051 vs VICReg 0.174; retrieval R@1 0.49 / 0.22 vs 1.00). Mechanism: neither active DualFormer term defends dimensionality — `lambda_var` hinges on the *scalar* duality output, and `lambda_cov` is off-diagonal-only, so a near-constant collapse drove it to exactly 0.000000 and `df_lambda_cov=1.0` was inert. Both jobs (124336/124337) completed with full eval; concept-recovery `logg_delta` −0.037 / −0.404 / −0.659 rank-orders the arms identically. Two evaluator cautions fell out — Check 2 PASSes under total collapse (quote `mean_between`, not the PASS), and Checks 1/3 ride the residual. Full write-up: `alignment_ablations.md` §5.
- **vsini fine-tune COMPLETE 2026-07-19** (jobs 124177 + 124300): no-spectra vsini R²_drop −0.50 → 0.73 with joint apogee+galah modality dropout at zero full-modality cost; stratified LC stratum 0.77 > Gaia-XP-only 0.695 (both ≫ Gaia-params floor ~0.53); presence null 0.045 (clean). Caveat: log_vsini = 2.0 grid-ceiling pileup. Runner now dumps per-star drop-preds + `has_<mod>` bits.
- Wide-binary rw05 catalog-model rerun + mass-ratio dependence (twins q≥0.9: r = 0.749) — 2026-07-16 figure v4 (`fig_wide_binary_ages.png`).
- Latent-geometry quantitative suite verdicts (already in §10.3).
