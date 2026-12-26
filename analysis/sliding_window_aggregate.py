"""
Aggregate deterministic sliding-window per-window predictions into per-star
rotation-period estimates, and compare the across-window scatter (an independent,
window-position / epistemic uncertainty) against the model's own CQR interval
(aleatoric).

Used two ways:
  1. Imported by `src/kepler.py` (sliding-window inference branch) to aggregate the
     in-memory predictions right after `trainer.predict`.
  2. Standalone, to re-aggregate from the saved per-window CSVs without re-running the
     GPU forward pass:

         python3 analysis/sliding_window_aggregate.py \
             --test-windows  <exp>_sliding_test_windows.csv \
             --val-windows   <exp>_sliding_val_windows.csv  \
             --out-prefix    <exp>_sliding_test \
             --prot-transform bounds

Per-star aggregation:
  * pred_<label>_q0.500_mean : mean over windows of the median prediction
  * pred_<label>_q0.500_std  : std  over windows of the median prediction (epistemic)
  * pred_<label>_q{...}      : median over windows of each quantile  (the "median quantiles")
                               then split-CQR calibrated on the val split.
"""
import argparse
import numpy as np
import pandas as pd

MAX_PROT = 70.0  # BOUNDS scale, matches dataset/dataset.py


# --------------------------------------------------------------------------- #
# building the long (per-window) frame
# --------------------------------------------------------------------------- #
def windows_to_long_df(preds, targets, info, quantiles, prediction_labels, label='Prot'):
    """
    preds   : (N_windows, n_labels, n_quantiles)
    targets : (N_windows, n_labels)
    info    : dict of lists (must contain 'KID'; ideally 'window_start')
    Returns a long DataFrame, one row per window.
    """
    preds = np.asarray(preds)
    targets = np.asarray(targets)
    if label not in prediction_labels:
        raise ValueError(f"label {label!r} not in prediction_labels {prediction_labels}")
    li = list(prediction_labels).index(label)

    n = preds.shape[0]
    kid = np.asarray(info.get('KID', info.get('ID', np.arange(n))))[:n]
    ws = np.asarray(info.get('window_start', np.zeros(n)))[:n]

    data = {'KID': kid, 'window_start': ws}
    if targets.shape[0] == n and targets.ndim == 2 and targets.shape[1] > li:
        data[f'target_{label}'] = targets[:, li]
    else:
        data[f'target_{label}'] = np.full(n, np.nan)
    for qi, q in enumerate(quantiles):
        data[f'q{q:.3f}'] = preds[:, li, qi]
    return pd.DataFrame(data)


# --------------------------------------------------------------------------- #
# per-star aggregation
# --------------------------------------------------------------------------- #
def aggregate_per_star(long_df, quantiles, label='Prot'):
    """Group windows by KID -> per-star median quantiles + mean/std of the median."""
    # DistributedSampler(drop_last=False) pads the last batch by repeating a few
    # windows so the count divides evenly across ranks; drop those exact duplicates
    # so they don't bias the per-star mean/std.
    if 'window_start' in long_df.columns:
        long_df = long_df.drop_duplicates(subset=['KID', 'window_start'])
    qcols = [f'q{q:.3f}' for q in quantiles]
    # index of the central (0.5) quantile
    med_q = min(quantiles, key=lambda q: abs(q - 0.5))
    med_col = f'q{med_q:.3f}'

    agg = {f'target_{label}': ('target_' + label, 'first'),
           'n_windows': (med_col, 'size'),
           f'pred_{label}_q{med_q:.3f}_mean': (med_col, 'mean'),
           f'pred_{label}_q{med_q:.3f}_std': (med_col, 'std')}
    for qc, q in zip(qcols, quantiles):
        agg[f'pred_{label}_q{q:.3f}'] = (qc, 'median')

    star = long_df.groupby('KID', sort=False).agg(**agg).reset_index()
    # std is NaN for single-window stars -> 0 scatter
    star[f'pred_{label}_q{med_q:.3f}_std'] = star[f'pred_{label}_q{med_q:.3f}_std'].fillna(0.0)
    return star


# --------------------------------------------------------------------------- #
# CQR calibration + denorm + metrics
# --------------------------------------------------------------------------- #
def _to_pred_array(star_df, quantiles, label):
    cols = [f'pred_{label}_q{q:.3f}' for q in quantiles]
    return star_df[cols].to_numpy()[:, None, :]  # (n, 1, Q)


def calibrate_and_metrics(test_star, val_star, quantiles, label='Prot',
                          prot_transform='bounds', max_prot=MAX_PROT):
    """
    Split-CQR calibrate the per-star median quantiles (calibrated on val), denorm to
    days, compute headline metrics on labeled test stars, and correlate the
    across-window median-std against the calibrated CQR width.
    Returns (test_star_df_augmented, metrics_dict).
    """
    from nn.optim import CQR

    cqr = CQR(quantiles=list(quantiles), reduction='none')
    med_q = min(quantiles, key=lambda q: abs(q - 0.5))
    qcols = [f'pred_{label}_q{q:.3f}' for q in quantiles]
    std_col = f'pred_{label}_q{med_q:.3f}_std'
    tgt_col = f'target_{label}'

    # calibrate on labeled val stars
    val_lab = val_star[val_star[tgt_col].notna()].reset_index(drop=True)
    if len(val_lab):
        scores = cqr.calibrate(_to_pred_array(val_lab, quantiles, label),
                               val_lab[[tgt_col]].to_numpy())
        cal = cqr.predict(_to_pred_array(test_star, quantiles, label), scores)  # (n,1,Q)
    else:
        print("[sliding] WARNING: no labeled val stars; skipping CQR calibration")
        cal = _to_pred_array(test_star, quantiles, label)

    out = test_star.copy()
    cal_cols = [f'pred_{label}_q{q:.3f}_cqr' for q in quantiles]
    for qi, c in enumerate(cal_cols):
        out[c] = cal[:, 0, qi]

    # denorm helper (applied to a column in-place on a copy)
    def denorm(v):
        v = np.asarray(v, dtype=float)
        if prot_transform == 'log10':
            return np.power(10.0, v)
        return v * max_prot  # bounds

    days = pd.DataFrame({'KID': out['KID']})
    days[f'{label}_true_days'] = denorm(out[tgt_col])
    days[f'{label}_pred_days'] = denorm(out[f'pred_{label}_q{med_q:.3f}'])          # median-of-windows median
    days[f'{label}_pred_mean_days'] = denorm(out[f'pred_{label}_q{med_q:.3f}_mean'])  # mean-of-windows median
    # epistemic scatter (std of the median pred), in days
    days[f'{label}_epistemic_days'] = denorm(out[f'pred_{label}_q{med_q:.3f}'] + out[std_col]) - days[f'{label}_pred_days']
    # aleatoric CQR 80% width in days
    days[f'{label}_cqr_width_days'] = denorm(out[cal_cols[-1]]) - denorm(out[cal_cols[0]])
    days['n_windows'] = out['n_windows']
    for c in days.columns:
        if c != 'KID':
            out[c] = days[c].to_numpy()

    # metrics on labeled test stars
    m = {}
    lab = days[out[tgt_col].notna().to_numpy()]
    if len(lab):
        t = lab[f'{label}_true_days'].to_numpy()
        p = lab[f'{label}_pred_days'].to_numpy()
        ok = np.isfinite(t) & np.isfinite(p) & (t > 0)
        t, p = t[ok], p[ok]
        rel = np.abs(p - t) / t
        m['n_labeled'] = int(len(t))
        m['r'] = float(np.corrcoef(t, p)[0, 1]) if len(t) > 1 else float('nan')
        m['rmse_days'] = float(np.sqrt(np.mean((p - t) ** 2)))
        m['mae_days'] = float(np.mean(np.abs(p - t)))
        m['acc@10pct'] = float(np.mean(rel < 0.10))
        m['acc@20pct'] = float(np.mean(rel < 0.20))
        # science range 0.5-30 d
        sci = (t >= 0.5) & (t <= 30)
        if sci.sum():
            m['rmse_days_sci'] = float(np.sqrt(np.mean((p[sci] - t[sci]) ** 2)))
            m['acc@10pct_sci'] = float(np.mean(rel[sci] < 0.10))
        # epistemic vs aleatoric correlation
        epi = lab[f'{label}_epistemic_days'].to_numpy()[ok]
        ale = lab[f'{label}_cqr_width_days'].to_numpy()[ok]
        good = np.isfinite(epi) & np.isfinite(ale)
        if good.sum() > 2:
            m['corr_epistemic_aleatoric_pearson'] = float(np.corrcoef(epi[good], ale[good])[0, 1])
            er = pd.Series(epi[good]).rank().to_numpy()
            ar = pd.Series(ale[good]).rank().to_numpy()
            m['corr_epistemic_aleatoric_spearman'] = float(np.corrcoef(er, ar)[0, 1])
        # does epistemic scatter track error? (is window-disagreement a quality flag?)
        err = np.abs(p - t)
        good2 = np.isfinite(epi) & np.isfinite(err)
        if good2.sum() > 2:
            m['corr_epistemic_abserr_spearman'] = float(
                np.corrcoef(pd.Series(epi[good2]).rank().to_numpy(),
                            pd.Series(err[good2]).rank().to_numpy())[0, 1])
        m['median_n_windows'] = float(np.median(out['n_windows']))
    return out, m


def run(test_long, val_long, quantiles, prediction_labels, label='Prot',
        prot_transform='bounds', max_prot=MAX_PROT):
    """End-to-end from long per-window frames -> (per-star df, metrics)."""
    test_star = aggregate_per_star(test_long, quantiles, label)
    val_star = aggregate_per_star(val_long, quantiles, label)
    return calibrate_and_metrics(test_star, val_star, quantiles, label,
                                 prot_transform=prot_transform, max_prot=max_prot)


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-windows', required=True)
    ap.add_argument('--val-windows', required=True)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--quantiles', type=float, nargs='+', default=[0.1, 0.25, 0.5, 0.75, 0.9])
    ap.add_argument('--label', default='Prot')
    ap.add_argument('--prot-transform', default='bounds', choices=['bounds', 'log10'])
    ap.add_argument('--max-prot', type=float, default=MAX_PROT)
    args = ap.parse_args()

    test_long = pd.read_csv(args.test_windows)
    val_long = pd.read_csv(args.val_windows)
    star, metrics = run(test_long, val_long, args.quantiles, [args.label],
                        label=args.label, prot_transform=args.prot_transform, max_prot=args.max_prot)
    out_csv = f"{args.out_prefix}_perstar.csv"
    star.to_csv(out_csv, index=False)
    print(f"[sliding] wrote {len(star)} per-star rows -> {out_csv}")
    print("[sliding] metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")


if __name__ == '__main__':
    _main()
