# alpha=1 rerun: anomaly screen and cross-modal generation

Target arm: `align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps`
(SVICReg, Coifman-Lafon alpha=1, uniform measure, eps=0.013861).

Both workstreams were still on the control encoder as of 2026-08-26. Neither had
been rerun. Neither shares an artifact with the other, so they are independent.

---

## 1. Anomaly detection -> `tab:anomaly`

**Source, verified.** The paper table is `<RUN_DIR>/anomaly/loose_ends.parquet`,
rows with `cond == "full"`, columns `shift_residual` / `dens_residual` /
`probe_residual`. All six published rows reproduce from the control's parquet
exactly (18.8/0.50/0.70, 20.3/0.53/0.72, 28.1/0.52/0.78, 41.3/0.60/0.92,
84.1/0.64/0.97, 42.4/0.64/0.89). `ROT` is the control class and is not a paper
row. Produced by `analysis/anomaly_close_loose_ends.py --run-dir <RUN_DIR>`.

**Submit** (~3.5 h, one GPU; fits inside the 4 h preemption-exempt window):

```bash
sbatch cluster/anomaly_loose_ends_alpha1.sbatch
```

**What must NOT move.** The populations, control matching and counts come from
catalogs and the min2 master, not from the encoder. `n_t` must stay
400/200/154/552/51/326 (+4,267 ROT); if it shifts, the star selection changed and
the comparison is void. The `*_raw` columns are the pre-alignment frozen-z_i
baseline and are encoder-independent by construction -- they are the sharpest
check that nothing but the alignment moved. The sbatch diffs both against the
control and prints `*** MOVED ***` on any violation, then prints the six rows in
table order.

**Carry the caveat forward.** `docs/anomaly_detection_summary.md` records that on
the best-detected population (Li-rich giants) the pre-alignment `raw z_i` BEATS
the alignment residual -- density 0.758 vs 0.637, probe 0.959 vs 0.890. That is a
statement about the alignment, not about eps, so re-check it on the new numbers
rather than assuming the smoothness prior fixed it.

---

## 2. Cross-modal generation (flow matching) -> Fig. `fig:flow_dust`

**What the paper uses.** Three figures -- `fig_flow_dust.png`,
`flow_example_galah.png`, `flow_example_apogee.png` -- plus two prose numbers
(~1-2% RMSE, dR^2 ~ +0.01). `analysis/plot_flow_final_figs.py` reads exactly four
arms: `aboth`/`aparams` (GALAH target) and `kboth`/`kparams` (APOGEE target).

**So this needs 4 training arms, not the full 10.** The other cond-modes
(`full`/`nolatent`/`none`) belong to the wider ablation in
`docs/flow_crossmodal_generation.md`, which the paper does not show.

**The flow is conditioned on FAME's latents**, so a new encoder means rebuilding
the conditioning data and retraining. Order matters:

```bash
M=/home/ilay.kamai/work/MultiDESA
export FLOW_RUN_DIR=$M/multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps

# (a0) PREREQUISITE, easy to miss: build_flow_data reads
#      <RUN_DIR>/abundance_raw_tokens.npz (4.6 GB). A new arm does not have it
#      and the build dies on the FIRST step, which then cascades into four more
#      "FAILED" lines that are NOT independent problems (job 228522).
#      It holds frozen per-modality z_i / masks / star_ids / aux -- the encoder
#      enters only via best_checkpoint.pt -- so SYMLINK it from the control.
#      Sharing it also guarantees an identical star set.
ln -s $M/multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1/abundance_raw_tokens.npz \
      $FLOW_RUN_DIR/abundance_raw_tokens.npz

# (a) data + conditioning, both targets. MUST finish before (b).
sbatch cluster/flow_data_build_galahabund.sbatch "$FLOW_RUN_DIR"

# gate before (b) -- flow_cond_ablation.sbatch refuses to start without this
ls -la $FLOW_RUN_DIR/flow_{galah,apogee}/cond_concat.npy

# (b) the four arms the figures need. Submit only after (a) succeeds.
# 🔑 SWEEP IS THE TAG PREFIX AND IT DIFFERS BY TARGET: apogee -> k*, galah -> a*
# (that is why the arms are kboth/kparams and aboth/aparams). SWEEP defaults to
# `k`, so submitting galah without SWEEP=a writes flow_galah/flow_kboth.pt --
# a misnamed arm that plot_flow_final_figs.py will never find.
for m in both params; do
  SWEEP=k sbatch cluster/flow_cond_ablation.sbatch apogee $m
  SWEEP=a sbatch cluster/flow_cond_ablation.sbatch galah  $m
done

# (c) figures (CPU, ~30 min). Set BOTH env vars or they land in the wrong dir.
export FINAL_FIGS_DIR=$M/multimodal_alignment/plots/final_figs_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps
python3 analysis/plot_flow_final_figs.py --only dust
python3 -m multimodal_alignment.analysis.flow_plot_single --target galah
python3 -m multimodal_alignment.analysis.flow_plot_single --target apogee --logg-range 0,3.5
```

`sbatch --export=` is NOT used above on purpose -- it is broken on AIRCC. The
value is exported into the submitting shell instead, which is what
`flow_cond_ablation.sbatch` reads.

**Cost, measured not guessed.** `--time=24:00:00` is a ceiling, not an estimate.
An old APOGEE log (`flow_apogee-100976.out`) shows ~76 s/epoch at the default
`EPOCHS=60`, i.e. **~1.3 h per arm**. The four arms are independent and run in
parallel, so wall time is set by the data build plus one arm.

**Why that matters.** Neither `flow_cond_ablation.sbatch` nor
`generative/flow_apogee.py` has a SIGTERM handler, a `--resume`, or any
checkpoint-restart path -- they do not satisfy the CLAUDE.md researcher contract
for preemptible jobs. On `spot_320` (`PreemptExemptTime=04:00:00`) a job that ran
past 4 h would be preempted, requeued, and restart FROM SCRATCH, potentially
forever. At ~1.3 h per arm it finishes inside the exempt window and this never
bites. If `EPOCHS` is ever raised past ~150, add checkpoint/resume first.

**Guard already in place.** `flow_cond_ablation.sbatch` refuses a `FLOW_RUN_DIR`
pointing at `align_astro_perceiver_total` (it silently overwrote recorded
artifacts three times). The alpha=1 dir passes; no patch needed.

---

## Both are additive

Neither job writes into the control's directories, and both refuse to start if
their output already exists. The published control artifacts stay intact, so the
old and new numbers can be compared afterwards rather than one replacing the
other.
