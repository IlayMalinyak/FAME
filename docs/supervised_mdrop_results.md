# Supervised baseline under modality dropout — is FAME's advantage a missing-data advantage?

**Status 2026-08-30 — regenerated on the α=1 encoder.** All FAME numbers below now
come from
`align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps`
(SVICReg, Coifman–Lafon α=1, uniform measure, ε=0.013861), which is the encoder
`tab:supervised_mdrop` reports. The supervised side is untouched — jobs 186818
(vsini) / 186819 (activity) at 90k labels and 187486_{0,1} at 176,705 — so every
supervised cell is byte-identical to the 2026-08-14 version of this document.
**Job 187486_1 (the label-matched p00 control) has since landed** and is filled in.

🚨 **One claim changed sign.** See §0; the old "supervised beats FAME at full
input on both tasks" no longer holds on α=1.

Regenerate every table below with:

```bash
A=multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps
python analysis/collect_supervised_mdrop.py --enc "$A"                    # the 90k arms
python analysis/collect_supervised_mdrop.py --tasks activity --enc "$A" \
  --sup-dir multimodal_alignment/logs/supervised_mdrop_n196               # label-matched
```

Drop `--enc` to get the control-encoder numbers this document used to carry.

Artifacts: `multimodal_alignment/logs/supervised_mdrop{,_n196}/{activity,vsini}/summary_lf100_mdrop{00,50}.csv`
FAME side: `..._pat60_s1_alpha1_eps_a1_uni_count10eps/{vsini_tx,activity_xgb_testdrop}/`
Launcher: `cluster/supervised_mdrop.sbatch` (`TASK=activity|vsini`).

⚠️ **`frozen_tx` was never run on α=1.** Every `frozen_tx` row in this document is
still a *control-encoder* number and is labelled as such. Do not read those rows
against the α=1 `unfrozen_tx` rows beside them.

---

## 0. TL;DR

**The supervised baseline is not worse at the task — it is worse at missing data.**
At matched labels the two are **tied** with every modality present; the entire gap
opens when the label's native modality is removed: **3.2× on vsini, 6.5× on
activity**.

1. 🚨 **Full-modality performance is a tie, not a supervised win** (changed on
   α=1). Matched stars, matched labels: activity supervised **0.750** vs FAME
   0.737 (+0.013); vsini supervised 0.892 vs FAME **0.895** (−0.004, i.e. FAME
   ahead). Both margins are inside the ±0.02 seed band this document declares
   untrustworthy in §4 — so neither is rankable. On the control encoder these
   were +0.025 and +0.021, both supervised wins; the α=1 alignment closed them.
   Note vsini's supervised arm has *fewer* labels (90k vs 103k).
2. **Drop-regime performance is not close.** vsini 0.184 vs **0.594**;
   activity 0.073 vs **0.473**.
3. **Without train-time dropout every arm goes negative** — supervised vsini
   −1.017, FAME unfrozen_tx −1.209 (control-encoder frozen_tx −2.138; not rerun).
   Asking a model to predict with a modality it has never seen missing is worse
   than predicting the mean.
4. **Dropout rescues both, but ~4× further for FAME** (−1.209 → 0.644 vs
   −1.017 → 0.184), at no cost to full-input accuracy.
5. ✅ **The label caveat is closed.** FAME's activity lead at 90k labels (+0.016)
   was the 2× label advantage: at 176,705 labels each it goes to a −0.013
   supervised lead, while the drop gap does not move (6.5×).
6. 🚨 **The two test sets overlap only 16–19%.** The headline numbers in the two
   summary files are *not* a head-to-head. Always use the matched-star table.

---

## 1. Protocol

The supervised model is trained end-to-end with per-sample **JOINT** Bernoulli
dropout over the label's native modality, then scored **twice with the same
weights**: full input → `r2`, native modality ablated → `r2_drop`.

| | activity | vsini |
|---|---|---|
| label | `logRpHKcl` | `log_vsini` |
| native modality | `lamost` | `apogee,galah` (joint) |
| train dropout p | 0.5 (arm 0) / 0.0 (arm 1) | same |
| test drop p | 1.0 | 1.0 |

This mirrors what FAME's `activity_xgb.py` / `vsini_xgb.py` already do via
`--tx-modality-dropout-p 0.5` + `--tx-test-dropout-p 1.0`. vsini drops both
spectrographs jointly because both natively measure line broadening; dropping
one at a time would be a train/eval mismatch.

**Why not `--drop-modalities`.** That flag deletes the modality from the model in
train *and* test (`raw_multimodal_dataset.py:217`) — a different experiment,
answering "how good is a model built without LAMOST" rather than "how well does
this model cope when LAMOST is missing".

**Both sides are faithful ablations.** The supervised arms run
`drop_eval_mode=ablate` (mask=False *and* the modality tensor dropped, so the
model sees true absence); FAME's tx arms zero the mask before the backbone.
Neither is the feature-zero drop that inflated the older `mlp/mean_full` probe
numbers by up to +0.41 R².

---

## 2. Results — matched stars

🚨 **This is the only fair table.** The supervised master and FAME's fine-tune
master are different populations: 2,887 of 15,000 activity test stars are shared
(19.2%), 2,365 of 15,000 for vsini (15.8%). Both models carry per-star drop
predictions, so both are re-scored on the intersection; the collector asserts the
labels agree star-by-star before scoring.

### activity — drop = `lamost`, LABEL-MATCHED (n = 5,725) 🏆

Both sides trained on **176,705** labels — FAME's exact activity split. This is
the cleanest row in the document: same labels, same stars, same modality set.

| arm | n_train | R² | R²_drop |
|---|---|---|---|
| supervised p00 | 176,705 | 0.7625 | −0.0052 |
| supervised p50 | 176,705 | **0.7502** | 0.0729 |
| FAME unfrozen_tx p50 (α=1) | 176,705 | 0.7374 | **0.4726** |

The supervised model leads by **+0.013** with everything present — inside the
seed band, so a tie — and trails by **−0.400 (6.5×)** without LAMOST. The p00
control at this size (187486_1) has now landed and behaves as expected: without
train-time dropout it is the best full-input arm (0.7625) and the worst drop arm
(−0.005, below predicting the mean).

### activity — drop = `lamost`, 90k labels (n = 2,887)

| arm | n_train | R² | R²_drop |
|---|---|---|---|
| supervised p00 | 90,000 | 0.7299 | 0.0254 |
| supervised p50 | 90,000 | 0.7161 | **0.0864** |
| FAME unfrozen_tx p50 (α=1) | 176,705 | 0.7323 | **0.4892** |

⚠️ FAME's numbers differ between the two activity blocks (0.7374/0.4726 vs
0.7323/0.4892) **only because the matched-star set differs** — 5,725 vs 2,887
stars. It is the same FAME arm, re-scored on a different intersection.

### vsini — drop = `apogee,galah` (n = 2,365)

| arm | R² | R²_drop |
|---|---|---|
| supervised p00 | 0.9029 | −1.0174 |
| supervised p50 | 0.8915 | 0.1839 |
| FAME unfrozen_tx p50 (α=1) | **0.8951** | **0.5937** |

🚨 The full-input cell is where α=1 flipped the sign: FAME was 0.8705 on the
control encoder (a −0.021 deficit) and is 0.8951 here (a +0.004 lead). The lead
is not large enough to rank — see §4 — but the *deficit* claim is retired.

---

## 3. Results — each model's own test set

Kept for provenance and because `n_test_drop_empty` only exists here. **Do not
quote these against each other** — different populations.

| task | arm | n_train | n_test | R² | R²_drop | R²_drop_nonempty | n_empty |
|---|---|---|---|---|---|---|---|
| activity | supervised p50 **(n196)** | 176,705 | 29,450 | **0.7526** | **0.0776** | 0.0776 | 25 |
| activity | supervised p00 **(n196)** | 176,705 | 29,450 | 0.7622 | −0.0051 | −0.0051 | 25 |
| activity | supervised p00 | 90,000 | 15,000 | 0.7486 | 0.0236 | 0.0236 | 10 |
| activity | supervised p50 | 90,000 | 15,000 | 0.7257 | 0.0628 | 0.0628 | 10 |
| activity | FAME frozen_tx p50 ⚠️*ctl* | 176,705 | 60,412 | 0.6690 | 0.4164 | — | — |
| activity | FAME unfrozen_tx p50 (α=1) | 176,705 | 60,412 | 0.7357 | 0.4673 | — | — |
| vsini | supervised p00 | 90,000 | 15,000 | 0.9070 | −1.0688 | −1.1312 | 968 |
| vsini | supervised p50 | 90,000 | 15,000 | 0.8978 | 0.1422 | 0.1556 | 968 |
| vsini | FAME frozen_tx p00 ⚠️*ctl* | 103,389 | 35,346 | 0.8945 | −2.1382 | — | — |
| vsini | FAME frozen_tx p50 ⚠️*ctl* | 103,389 | 35,346 | 0.8825 | 0.5764 | — | — |
| vsini | FAME unfrozen_tx p00 (α=1) | 103,389 | 35,346 | 0.9204 | −1.2089 | — | — |
| vsini | FAME unfrozen_tx p50 (α=1) | 103,389 | 35,346 | 0.9216 | 0.6435 | — | — |

⚠️*ctl* = control encoder (`..._pat60_s1`), **not** α=1. `frozen_tx` was never run
on the α=1 encoder for either task, so these four cells are the only ones in the
document still on the old alignment. They are kept because they are the only
frozen-backbone reference available; do not difference them against the α=1 rows.

---

## 4. Caveats

- 🚨 **Neither full-modality comparison is rankable any more.** On the control
  encoder the supervised leads (+0.025 activity, +0.021 vsini) sat at or just
  outside the seed band. On α=1 they are +0.013 and −0.004 — both well inside it.
  The honest statement is a tie at full input, and the drop gap is the finding.
  This is what `results.tex` now says ("supervision is competitive where a single
  observational capability defines the label"), not that supervision wins.
- ✅ **n_train is now matched on activity** (176,705 both sides, job 187486_0),
  which settled the open question: FAME's +0.016 lead at 90k was the labels and
  goes to −0.013 once controlled. **vsini remains unmatched** at 90,000
  supervised vs 103,389 FAME — that cuts *against* the supervised model, and on
  α=1 FAME now edges it at full input, so the label gap is no longer a
  conservative margin on that task. It does not touch the drop claim.
- ⚠️ **The label-matched arm is under-trained, so 0.7502 is a LOWER bound.** It
  stopped at `epochs_run 60` — the `--max-epochs` cap, not early stopping — with
  `best_step 146,386` of 165,720, i.e. still improving when it hit the ceiling.
  (The 90k arm stopped at 46 epochs on patience, so it *was* converged.) Raising
  the cap would likely restore a supervised full-modality lead; it would not
  touch the drop gap, which is a different failure mode.
- ✅ **Same six modalities on both sides** — `kepler, tess, lamost, apogee,
  galah, gaia` — so the drop leaves the same fallbacks. Confirmed from the
  `[dataset] availability` line; matched-star scoring pins availability exactly.
- ⚠️ **vsini has a coverage floor.** 968/15,000 test stars have *zero*
  modalities once apogee+galah are gone, so `r2_drop` is bounded by coverage,
  not only by recovery. `r2_drop_nonempty` excludes them (0.156 vs 0.142). Quote
  plain `r2_drop` against FAME, whose tx arms make no such cut. Activity is
  unaffected (10 stars) because LAMOST is present for 100% of its master.
- **Test-set selection is not a design option.** "Just test on stars that lack
  the modality" is impossible for activity — LAMOST is present for 100.0% of the
  activity master, by construction of the label.
- **Cost of dropout at full input is small**: −0.011 (vsini) / −0.023
  (activity) for the supervised model, and on α=1 FAME pays nothing at all
  (vsini p00 0.9204 → p50 0.9216, i.e. +0.001).
- Single seed per arm. The p00/p50 contrasts here (0.9–1.2 R²) are far larger
  than the seed spread seen on these tasks, but the full-modality ties
  (±0.02) are within it — do not rank the tie. This now binds on **both** tasks.

---

## 5. Reproducing

```bash
# both arms per task, serialized on 1 GPU (~5 h each, dataloader-bound)
TASK=activity sbatch cluster/supervised_mdrop.sbatch
TASK=vsini    sbatch cluster/supervised_mdrop.sbatch

# label-matched activity arm (FAME's exact split: 196,338 pool -> 176,705 train)
TASK=activity N_TRAIN=196338 \
  OUT_DIR=$PWD/multimodal_alignment/logs/supervised_mdrop_n196/activity \
  sbatch cluster/supervised_mdrop.sbatch
```

`N_TRAIN=196338` is not arbitrary: the eligible activity pool after the probe-set
exclusion is 271,416 stars, and the split builder takes `n_train + 0.15n + 0.15n`
= 255,238 — it fits with 16,178 to spare. **It only checks `n_train` against the
pool**, so a larger value would silently truncate cal/test rather than fail.

The reuse of the 100k reference master is gated on `N_TRAIN == REF_N_TRAIN`
(default 100000); at any other size the sbatch builds a fresh split, so the
`n_train` printed in the log is always the `n_train` trained on.

**To close the `frozen_tx` gap on α=1** (the only un-rerun cells, §3): the frozen
arms come from the same launchers as the unfrozen ones, pointed at the α=1 run
dir — `vsini_tx/summary__full__frozen_tx_mdrop{00,50}.csv` and
`activity_xgb_testdrop/summary__full__frozen_tx_noew_mdrop50*.csv` are what is
missing. Nothing in `tab:supervised_mdrop` depends on them.

Related: `docs/desa_comparison.md`, `docs/aion_comparison.md`.
