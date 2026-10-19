# alpha=1 rerun: the two appendix tables that were never re-run

---

## ✅ 0. DONE 2026-08-29 -- both tables run and written

Jobs **232764**_{0,1,2} (age) and **232765**_{0,1,2} (binarity), all six array
tasks exit 0, both against the alpha=1 run dir. Numbers written into
`tab:age_main` and `tab:binarity` in BOTH trees.

**Encoder-independence check passes exactly.** `zi_tx` reproduces the control
*per seed to five decimals* (0.85114 / 0.84958 / 0.85331 in both arms), not just
on average; binarity's `zi_xgb`, `zi_tx` and `zi_tx_noaux` are all delta = 0.0000.
Only the alignment moved.

### Age -- `tab:age_main` (n_test 98,774, 3 seeds)

| arm | control | alpha=1 | delta |
|---|---:|---:|---:|
| Transformer on frozen FAME latent | 0.8143 | **0.8093** | -0.0050 |
| FAME fine-tuned | 0.8396 | **0.8444** | **+0.0049** |
| Transformer on z_i | 0.8513 | 0.8513 | 0.0000 ✅ |

🔑 `unfrozen_tx` did not just improve, it became far more SEED-STABLE: the
half-range collapses from 0.0045 (control 0.83797/0.83835/0.84247) to **0.0001**
(alpha=1 0.84451/0.84442/0.84441). Written as $0.844 \pm 0.000$.

### Binarity -- `tab:binarity` (n_test 44,526, 3 seeds)

| arm | control ROC | alpha=1 ROC | delta |
|---|---:|---:|---:|
| FAME fine-tuned | 0.9606 | 0.9600 | -0.0006 |
| Transformer on z_i | 0.9618 | 0.9618 | 0.0000 ✅ |
| `frozen_tx` (NOT in the table) | 0.9278 | **0.9436** | **+0.0158** |

Table row 0.902/0.905/0.961 -> **0.901/0.905/0.960**, i.e. essentially unchanged.
The large `frozen_tx` gain is not shown in the paper.

### 🚩 Dangling cross-reference found while editing (pre-existing, NOT alpha=1)

`\label{tab:zi_ladder_appendix}` is **commented out** (`sections/appendix.tex:497`)
but `\ref{tab:zi_ladder_appendix}` is live in TWO places (lines 236 and 256), so
both render as `??`. Needs a decision, not a number fix: either uncomment the
table or rewrite the two sentences. ⚠️ If it is uncommented it also needs alpha=1
numbers -- its age row still reads $0.8396 \pm 0.0023$ (now 0.8444) and it carries
an ACTIVITY ladder row that was never run on alpha=1 (the age jobs used
`STEPS=age_tars`, which skips the activity step).

---

**Written 2026-08-28.** Found by diffing the alpha=1 run dir against the control
run dir, not by reading a plan. Everything below is verified against the parquet
/ CSV on disk; nothing is quoted from an earlier doc.

Target arm: `align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps`
(SVICReg, Coifman-Lafon alpha=1, uniform measure, eps=0.013861).

---

## 1. The gap

`tab:aion`, `tab:desa`, `tab:supervised_mdrop`, `tab:crossmodal`, `tab:anomaly`
and every live figure are now alpha=1. Two APPENDIX tables are not, because the
benchmarks behind them were never launched on this arm:

| table | needed dir | present in alpha=1 run dir? |
|---|---|---|
| `tab:age_main`  | `zi_tx_ladder/seed{42,0,1}/age_full_benchmark_tars` | **NO** |
| `tab:binarity`  | `binarity_unified_ziaux/seed{42,0,1}`              | **NO** |

`binarity_unified_flex_sigbal/` DOES exist under the alpha=1 arm and is NOT a
result: `README_alpha1_harness.md` in that dir says only `latent_geometry/`,
`features*/` and `alpha1_figs/` are real outputs there; the rest are symlinked
sample definitions. It contains one empty `predictions/` dir. Do not mistake it
for a finished binarity run.

## 2. Provenance -- verified, not assumed

Both published tables were traced to a specific directory by RE-DERIVING the
printed numbers from the control's CSVs. This matters: `age_full_benchmark_tars`
at the top level of the control run dir is a DIFFERENT (single-seed) job, and
using it would have produced rows that do not match the paper.

**`tab:age_main`** <- `zi_tx_ladder/seed*/age_full_benchmark_tars/age_gyro_benchmark_summary.csv`,
mean +- half-range over seeds 42/0/1:

| arm | R2 | MAE | paper says |
|---|---:|---:|---|
| `frozen_tx`   | 0.8143 +- 0.0021 | 0.0760 +- 0.0007 | 0.814 +- 0.002 / 0.076 +- 0.001 ✅ |
| `unfrozen_tx` | 0.8396 +- 0.0023 | 0.0690 +- 0.0004 | 0.840 +- 0.002 / 0.069 +- 0.000 ✅ |

**`tab:binarity`** <- `binarity_unified_ziaux/seed*/binarity_unified_summary.csv`,
rows with `label == unified_cs`, 3-seed mean:

| arm | acc | bal acc | ROC | paper says |
|---|---:|---:|---:|---|
| `zi_tx`       | 0.9038 | 0.9077 | 0.9618 | 0.904 / 0.908 / 0.962 ✅ |
| `unfrozen_tx` | 0.9015 | 0.9053 | 0.9606 | 0.902 / 0.905 / 0.961 ✅ |

(The single-seed `binarity_unified/` dir gives `zi_xgb` 0.9048/0.9087/0.9616,
which is the paper's *XGBoost on z_i* row; that arm is encoder-independent.)

## 3. Which rows actually move

Only the arms that see the alignment. Everything else is fit on the frozen
per-modality `z_i` cache and is byte-identical across encoders by construction --
this is the same argument as the `*_raw` columns in the anomaly screen, and it is
the built-in check that nothing but the alignment moved.

| table | moves | does NOT move |
|---|---|---|
| `tab:age_main` | `frozen_tx`, `unfrozen_tx` | all 7 unimodal rows, `zi_xgb`, `zi_tx` |
| `tab:binarity` | `unfrozen_tx` | all 7 unimodal rows, `zi_xgb`, `zi_tx` |

So this is 2 moving arms x 3 seeds for age (plus `zi_tx` as a control) and one
table's worth for binarity, not a full benchmark rebuild.

## 4. Launch

Both launchers take the run dir as `$1`. The raw `z_i` caches are SYMLINKED from
the control so the two arms are scored on byte-identical inputs in the same row
order; the links are created only if absent and never overwrite.

```bash
M=/home/ilay.kamai/work/MultiDESA
L=$M/multimodal_alignment/logs
STEM=align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1
A=$L/${STEM}_alpha1_eps_a1_uni_count10eps
C=$L/$STEM

# --- tab:age_main -- 3 seeds (array 0-2), age TARS step only ---------------
# args: RUN_DIR  REF_DIR  ARMS  STEPS
# zi_tx is included on purpose: it is fit on the linked cache and CANNOT see the
# encoder, so it is the built-in "nothing but the alignment moved" control.
# It costs ~107 s/seed (control fit_s), which is nothing next to the cache load.
sbatch cluster/zi_tx_ladder.sbatch "$A" "$C" frozen_tx,unfrozen_tx,zi_tx age_tars

# --- tab:binarity -- 3 seeds (array 0-2) ----------------------------------
sbatch cluster/binarity_unified_ziaux_3seed.sbatch "$A"

# --- collect, when all 3 seeds of each are done ---------------------------
PYTHONPATH=. python analysis/collect_binarity_ziaux.py --run-dir "$A"

# 🚨 do NOT use analysis/collect_zi_tx_ladder.py on an `age_tars`-only run: its
# main() unconditionally also reads age_gyro_benchmark and activity_xgb_noew and
# raises SystemExit when they are absent (lines 350 / 206). tab:age_main needs
# two numbers, so read them straight off the summaries:
python3 - "$A" <<'EOF'
import glob, sys, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(
    sys.argv[1] + "/zi_tx_ladder/seed*/age_full_benchmark_tars/"
                  "age_gyro_benchmark_summary.csv"))])
assert d.n_test.nunique() == 1, f"n_test drifted: {sorted(d.n_test.unique())}"
g = d.groupby("arm").agg(n=("R2", "size"), n_test=("n_test", "first"),
                         R2=("R2", "mean"),
                         R2hr=("R2", lambda s: (s.max() - s.min()) / 2),
                         MAE=("MAE_dex", "mean"),
                         MAEhr=("MAE_dex", lambda s: (s.max() - s.min()) / 2))
print(g.round(4).to_string())
EOF
```

### The `zi_tx_ladder.sbatch` patch (2026-08-28)

It used to hardcode the control run dir and always run all three steps. It now
takes `RUN_DIR REF_DIR ARMS STEPS` positionally, **every default being the
control**, so a bare `sbatch cluster/zi_tx_ladder.sbatch` is still the job that
produced `docs/zi_tx_arm_results.md`. Verified by dry-running both versions with
no arguments and diffing the expanded inner script: the only difference is three
no-op `if [ 1 -eq 1 ]` gates; every `python -m ...` line is byte-identical.
Backup at `cluster/zi_tx_ladder.sbatch.bak`.

`STEPS=age_tars` skips the gyro-benchmark and activity steps, which feed other
docs and not `tab:age_main` -- about a third of the cost. Drop the 4th argument
to run all three.

## 5. What must NOT move

Read these off the new summaries before trusting any row:

* **age**: `n_test` must stay **98,774**; `zi_tx` must land at 0.8513 +- 0.0019
  (it is fit on the linked cache and cannot see the encoder).
* **binarity**: `n_test` **44,526** (24,526 pos / 20,000 neg); `zi_xgb` must
  reproduce 0.9048 / 0.9087 / 0.9616 at seed 42 exactly.
* If either drifts, the star selection or the cache changed and the alpha=1 vs
  control comparison is void.

`MAX_TRAIN_NEG` must stay at its 60000 default -- the launcher now refuses lower
values, because `min()` makes 0 mean *zero training negatives*, not "uncapped".

## 6. Cost

Both are `--array=0-2` on `power-gpu` / `spot_320`, one GPU each. The age arms
train a 2-layer head on a frozen backbone for three of four arms; the control's
recorded fit times are ~220 s (`frozen_tx`) and ~440 s (`unfrozen_tx`) per seed,
so the wall time is dominated by loading the 5.9 GB cache, not by training. Both
finish inside the 4 h preemption-exempt window.
