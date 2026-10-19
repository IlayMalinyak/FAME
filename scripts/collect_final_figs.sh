#!/bin/bash
# Consolidate every paper figure into ONE canonical directory: plots/final_figs/.
#
#   bash scripts/collect_final_figs.sh [--tag _galahabund] [--dry-run]
#
# WHY THIS EXISTS. The figure scripts write to three different places with three
# different naming conventions: the bar family lands in plots/eval_labels/ with an
# --out-tag suffix, the inclination family in plots/inclination_results<tag>/ with
# short names (fig1_*), and the latent-geometry family writes untagged straight
# into plots/final_figs/. After the 2026-07-22 galahabund rerun, final_figs/ held
# fresh latent-geometry figures sitting next to Jul-14 old-encoder bar panels
# under DIFFERENT names (*_recon.png), so nothing overwrote anything and the
# directory silently mixed two encoder generations. Anyone pulling figures from
# final_figs/ got a mix.
#
# CONTRACT: after this runs, plots/final_figs/ contains exactly ONE generation.
# Anything superseded is MOVED (never deleted) to plots/final_figs_archive_<date>/,
# so a wrong call here is always reversible.
#
# Figures that could not be regenerated on the current encoder are deliberately
# OMITTED rather than back-filled with an old-encoder image, and listed as MISSING
# in the generated final_figs/README.md. A visible gap beats a stale figure that
# looks current.
set -uo pipefail

TAG="_galahabund"
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

MULTIDESA_DIR="${MULTIDESA_DIR:-/home/ilay.kamai/work/MultiDESA}"
P="${MULTIDESA_DIR}/multimodal_alignment/plots"
# The canonical final-figure directory now lives in the PAPER tree, not the repo.
# Override with FINAL_FIGS_DIR; the same env var is honoured by every figure script,
# so one export retargets the whole chain.
FINAL="${FINAL_FIGS_DIR:-/home/ilay.kamai/work/multimodal_astro/plots/final_figs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
# Archives stay in the REPO: they are working artifacts, and the paper tree should
# contain exactly the current generation and nothing else.
ARCHIVE="${P}/final_figs_archive_${STAMP}"

mkdir -p "$FINAL" || { echo "FATAL: cannot create $FINAL" >&2; exit 1; }

say() { echo "[figs] $*"; }
run() { if [ "$DRY" = "1" ]; then echo "  [dry] $*"; else eval "$@"; fi; }

say "tag=${TAG}  final=${FINAL}"
say "archive=${ARCHIVE}"
[ "$DRY" = "1" ] || mkdir -p "$ARCHIVE"

# ---------------------------------------------------------------------------
# 1. RETIRE superseded old-encoder files.
#    Explicit list, not an mtime heuristic: mtime cannot tell "old encoder" from
#    "regenerated a minute later", and a heuristic that guesses wrong here
#    silently deletes the current generation.
# ---------------------------------------------------------------------------
RETIRE=(
  # old-encoder bar family (the _recon suffix meant they never collided with the
  # fresh untagged names, which is exactly how the mixing went unnoticed)
  activity_unimodal_bars_recon.png
  age_unimodal_bars_recon.png
  age_unimodal_bars_clusters_recon.png
  age_unimodal_bars_young1gyr_recon.png
  age_reweight_effect_recon.png
  binarity_unified_roc_pr_recon.png
  inclination_unimodal_bars_recon.png
  # old-encoder inclination panels hand-copied here on 2026-07-14
  inclination_fig3_oof_scatter.png
  inclination_fig4_edgeon.png
  inclination_fig5_filtering.png
  # superseded TWO-PANEL (R2+MAE) bar figures -- replaced 2026-07-24 by the
  # per-metric _r2/_mae pair collected below. Same current encoder, different
  # layout, so these are not "old encoder" but they are no longer produced.
  activity_unimodal_bars.png
  age_unimodal_bars.png
  age_unimodal_bars_clusters.png
  age_unimodal_bars_young1gyr.png
  inclination_unimodal_bars.png
)
say "retiring superseded old-encoder figures"
for f in "${RETIRE[@]}"; do
  [ -e "${FINAL}/${f}" ] || continue
  run "mv '${FINAL}/${f}' '${ARCHIVE}/'" && echo "    retired ${f}"
done

# ---------------------------------------------------------------------------
# 2. RETIRE figures that cannot be regenerated on this encoder.
#    Per the omit-and-list decision: they leave final_figs/ and are recorded as
#    MISSING/NOT REGENERATED in the README instead of masquerading as current.
# ---------------------------------------------------------------------------
# ⚠️ EMPTY SINCE 2026-07-23, and it must STAY empty unless something is genuinely
# unregenerable. This list previously held fig_anomaly_{channels,confirmed} and
# fig_flow_{dust,ba}; all four were regenerated on this encoder, but the stale list
# silently RETIRED them out of final_figs on the next run. A hardcoded "cannot be
# rebuilt" list is a landmine: when the blocker clears, nothing reminds you to empty it.
# Add an entry ONLY together with a README line saying why, and remove it the moment
# the figure is regenerated.
BLOCKED=()
say "retiring figures not regenerable on this encoder"
for f in "${BLOCKED[@]}"; do
  [ -e "${FINAL}/${f}" ] || continue
  run "mv '${FINAL}/${f}' '${ARCHIVE}/'" && echo "    retired (not regenerable) ${f}"
done

# ---------------------------------------------------------------------------
# 3. COLLECT the fresh figures under canonical, UNTAGGED names.
#    final_figs/ is the single canonical generation, so the encoder tag is
#    redundant inside it -- and an untagged name means the next rerun OVERWRITES
#    rather than accumulating a second generation beside the first.
# ---------------------------------------------------------------------------
copy_pair() {  # copy_pair <src-dir> <src-stem> <dst-stem>
  # PNG only -- final_figs/ is the canonical PNG set by request. The .pdf
  # originals stay in eval_labels/ and inclination_results<tag>/ if ever needed.
  local sd="$1" ss="$2" ds="$3" ext found=0
  for ext in png; do
    if [ -e "${sd}/${ss}.${ext}" ]; then
      # Same move-never-delete contract as detag(): if a previous generation
      # already occupies the canonical name and was not in RETIRE, archive it
      # rather than letting cp silently overwrite it.
      if [ -e "${FINAL}/${ds}.${ext}" ]; then
        run "mv '${FINAL}/${ds}.${ext}' '${ARCHIVE}/'"
        echo "    archived superseded ${ds}.${ext}"
      fi
      run "cp -p '${sd}/${ss}.${ext}' '${FINAL}/${ds}.${ext}'"
      found=1
    fi
  done
  if [ "$found" = "1" ]; then echo "    ${ss} -> ${ds}"; else echo "    MISSING ${sd}/${ss}.{png,pdf}"; fi
}

say "collecting bar family from eval_labels/"
# R2 and MAE are separate standalone figures (2026-07-24) -- hence the _r2/_mae
# stems. The two age SUBSET figures (clusters, young1gyr) are MAE-only by design
# (within-subset R2 is uninformative), so they have no _r2 counterpart.
for stem in activity_unimodal_bars_r2 activity_unimodal_bars_mae \
            age_unimodal_bars_r2 age_unimodal_bars_mae \
            age_unimodal_bars_clusters_mae age_cluster_young_bars \
            age_unimodal_bars_young1gyr_mae age_reweight_effect \
            age_earlystop_cluster age_loocv_folds \
            age_ci95_sensitivity age_ci95_cut_scatter \
            binarity_unified_roc_pr binarity_uncertainty \
            inclination_unimodal_bars_r2 inclination_unimodal_bars_mae; do
  copy_pair "${P}/eval_labels" "${stem}${TAG}" "${stem}"
done

say "collecting inclination family from inclination_results${TAG}/"
INCD="${P}/inclination_results${TAG}"
for n in 1:multimodality 2:recipe_path 3:oof_scatter 4:edgeon 5:filtering; do
  i="${n%%:*}"; s="${n##*:}"
  copy_pair "$INCD" "fig${i}_${s}" "inclination_fig${i}_${s}"
done

# ---------------------------------------------------------------------------
# 4. DE-TAG files the scripts already wrote into final_figs/ with a tag suffix.
#    ⚠️ fig_wide_binary_ages is a genuine NAME COLLISION between two DIFFERENT
#    figures: wide_binary_rw05_coevality.py writes the untagged rw05 version, and
#    plot_final_extras.py writes a tagged plain-head version off a different CSV.
#    They are not two renderings of one figure, so the plain-head one gets its own
#    canonical name rather than clobbering the rw05 one.
# ---------------------------------------------------------------------------
say "de-tagging figures already in final_figs/"
detag() {  # detag <tagged-stem> <canonical-stem>
  # ⚠️ The destination canonical name may ALREADY hold an older-encoder file
  # (e.g. vsini_mdrop_headline.png from a previous generation). A bare `mv -f`
  # destroys it, which breaks this script's move-never-delete contract. Archive
  # the destination first.
  local ts="$1" cs="$2" ext
  for ext in png; do
    [ -e "${FINAL}/${ts}.${ext}" ] || continue
    if [ -e "${FINAL}/${cs}.${ext}" ]; then
      run "mv '${FINAL}/${cs}.${ext}' '${ARCHIVE}/'"
      echo "    archived superseded ${cs}.${ext}"
    fi
    run "mv '${FINAL}/${ts}.${ext}' '${FINAL}/${cs}.${ext}'"
    echo "    ${ts}.${ext} -> ${cs}.${ext}"
  done
}
detag "vsini_mdrop_headline${TAG}"    "vsini_mdrop_headline"
detag "vsini_drop_stratified${TAG}"   "vsini_drop_stratified"
detag "vsini_unimodal_bars_r2${TAG}"  "vsini_unimodal_bars_r2"
detag "vsini_unimodal_bars_mae${TAG}" "vsini_unimodal_bars_mae"
detag "vsini_sini_scatter${TAG}"      "vsini_sini_scatter"
detag "fig_inclination_distribution${TAG}" "fig_inclination_distribution"
detag "fig_wide_binary_ages${TAG}"    "fig_wide_binary_ages_plainhead"
# anomaly family (plot_anomaly_final_figs.py --out-tag). Unblocked 2026-07-23: the
# anomaly chain now runs on this encoder, so these are no longer in the MISSING list.
for a in channels validation funnel confirmed; do
  detag "fig_anomaly_${a}${TAG}" "fig_anomaly_${a}"
done
# catalogue-property family (plot_catalog_distributions.py --out-tag), both populations
for pop in min1 min2; do
  for c in distributions uncertainty age_by_ci; do
    detag "catalog_${c}_${pop}${TAG}" "catalog_${c}_${pop}"
  done
done

# ---------------------------------------------------------------------------
# 4b. PNG-ONLY sweep. final_figs/ is the canonical PNG set; any .pdf that a
#     figure script wrote directly into it is retired to the archive (the .pdf
#     masters remain in eval_labels/ and inclination_results<tag>/).
# ---------------------------------------------------------------------------
say "sweeping .pdf out of final_figs/ (png-only canonical set)"
shopt -s nullglob
for f in "${FINAL}"/*.pdf; do
  run "mv '$f' '${ARCHIVE}/'" && echo "    retired $(basename "$f")"
done
shopt -u nullglob

# ---------------------------------------------------------------------------
# 5. README — the gap list. Written LAST so it reflects the final state.
# ---------------------------------------------------------------------------
say "writing README.md"
if [ "$DRY" != "1" ]; then
cat > "${FINAL}/README.md" <<EOF
# final_figs — canonical paper figures

Generated by \`scripts/collect_final_figs.sh --tag ${TAG}\` on $(date -Is).

**PNG only.** \`.pdf\` masters live in \`../eval_labels/\` and
\`../inclination_results${TAG}/\`.

**This directory holds exactly ONE encoder generation.** Anything superseded was
moved to \`${ARCHIVE}\` in the MultiDESA repo (moved, not deleted). Figures are
stored under canonical UNTAGGED names so the next rerun overwrites in place
instead of accumulating a second generation alongside the first.

Encoder: \`align_perceiver_min1_recon1pass_cov1${TAG}\`

## 🔀 unimodal bars split per metric — 2026-07-24

The \`{age,activity,inclination}_unimodal_bars\` family used to be ONE two-panel
figure (R² left, MAE right). It is now TWO standalone figures per benchmark,
\`*_r2.png\` and \`*_mae.png\`; the metric is named only by the y-label, never in
the title. The old two-panel PNGs were retired to the archive.
The two age SUBSET figures are MAE-only by design (within-subset R² is
uninformative — every arm goes negative), so \`age_unimodal_bars_clusters\` and
\`age_unimodal_bars_young1gyr\` have an \`_mae\` file and no \`_r2\` counterpart.

## ✅ anomaly figures — PRESENT since 2026-07-23

The anomaly chain now runs on this encoder (the catalogs it needs are built), so
all four are current and untagged here. \`fig_anomaly_validation\` and
\`fig_anomaly_funnel\` exist for the first time on any encoder.
\`fig_anomaly_validation\` additionally needs
\`analysis/population_intruder_gate.py\`, which is NOT part of the rerun driver's
phase 7 -- run it before the figures or the plot script hard-fails.

## ✅ catalogue-property figures — NEW 2026-07-23

\`catalog_{distributions,uncertainty,age_by_ci}_{min1,min2}.png\` from
\`analysis/plot_catalog_distributions.py\`.
⚠️ The binary-probability panel plots the RAW \`p_binary\` (median 0.839, 47% above
0.9), which is presence-coupled and ranking-only. \`p_binary_rank\` (median 0.516)
is the leak-free selection column. Do not read that panel as a calibrated rate.
⚠️ \`cos_i_w68\` is NOT comparable across modality counts: 0.44 / 0.38 / 0.37 /
0.51 / 0.65 for 1..5 modalities, and the narrow low-coverage values coincide with a
collapsed \`cos_i_q50\` spread, i.e. a prior-like posterior rather than precision.

## ✅ flow figures — REGENERATED 2026-07-23

All 10 conditioning arms were retrained on this encoder (jobs 133298-133307) and
\`fig_flow_{dust,ba}.png\` come from them. The verdict did not move: nested
\`both - params\` = +0.006 (galah) / +0.010 (apogee) vs +0.009 / +0.005 before, and
\`params\` still beats \`full\` by +0.108 / +0.030. See
\`paper/summaries/flow_generation_conditioning.md\` for the full RMSE table.
Also new: \`flow_example_{galah,apogee}.png\` (single well-reconstructed star).

Also stale and NOT collected: all 56 files in \`../flow_lines/\`.

## ✅ latent-geometry figures — MASK RESOLVED 2026-07-23

\`fig_fourier_layers*\`, \`fig_hr_modes_*\`, \`fig_manifold_shared\`,
\`fig_money_shared\`, \`fig_shared_pc_pairs\` read
\`<run>/anomaly/overactive_wave1/candidates.csv\` behind an \`if exists()\` guard. That
file was MISSING when they were first built (2026-07-22 21:37-21:43), so the over-active
exclusion was silently skipped. It exists now and all five were REGENERATED.
🔑 The exclusion turns out to be negligible: 288 clean over-active stars out of ~46,051
in the MS slice (0.63%), too few to move \`toepR2\` at two decimals. So the money plot's
0.85 vs the 0.87 recorded for the previous encoder is the ENCODER, not the mask — the
earlier suspicion that the missing mask explained it was wrong.

EOF
fi

say "done."
if [ "$DRY" != "1" ]; then
  n_archived=$(find "$ARCHIVE" -maxdepth 1 -type f | wc -l)
  if [ "$n_archived" = "0" ]; then rmdir "$ARCHIVE" 2>/dev/null && say "nothing retired; removed empty archive dir"; fi
  say "final_figs now holds $(find "$FINAL" -maxdepth 1 -name '*.png' | wc -l) png (pdf: $(find "$FINAL" -maxdepth 1 -name '*.pdf' | wc -l), should be 0)"
fi
