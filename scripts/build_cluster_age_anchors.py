"""Literature age anchors for every Hunt & Reffert open cluster.

Hunt+2024 isochrone ages are badly young for old clusters (M67 1.7 Gyr, NGC 6791
3.8, NGC 188 2.6, flat sigma 0.16 dex), so they cannot be the label. Precedence:

  tier 0  hand anchors (LDB / EB / seismo)      cluster_age_anchors.csv, as is
  tier 1  literature median of Bossini+2019 (Gaia-DR2 Bayesian isochrones),
          Cantat-Gaudin+2020 (ANN), Dias+2021 (isochrone) when >= 2 agree
          within 0.3 dex; sigma = max(half-spread, LIT_FLOOR)
  tier 2  one literature value; sigma = max(quoted, SINGLE_FLOOR)
  tier 3  Hunt only; sigma = max(Hunt 16-84, HUNT_FLOOR), and HUNT_OLD_FLOOR
          above 1 Gyr where Hunt is known to be biased

Output: labeled_datasets/raw_catalogs/ages/cluster_age_anchors_v2.csv
  cluster_id (normalised Hunt name), hunt_name, age_gyr, logage, sig_dex, tier,
  n_lit, refs, hunt_logage, hunt_sig, hunt_n, hunt_cmdclass, hunt_type, holdout

python scripts/build_cluster_age_anchors.py
"""
import re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGES = ROOT / 'multimodal_alignment/labeled_datasets/raw_catalogs/ages'
LIT_FLOOR, SINGLE_FLOOR, HUNT_FLOOR, HUNT_OLD_FLOOR, AGREE = 0.08, 0.15, 0.15, 0.30, 0.30
# hand-anchor ids -> Hunt names
ALIAS = {'pleiades': 'melotte22', 'hyades': 'melotte25', 'praesepe': 'ngc2632', 'aper': 'melotte20',
         'm67': 'ngc2682', 'm44': 'ngc2632', 'blanco1': 'blanco1', 'ngc752': 'ngc752'}


def norm(s):
    s = str(s).strip().lower()
    s = re.sub(r'[\s_\-]+', '', s)
    return s


def main():
    hunt = pd.read_parquet(AGES / 'hunt_reffert_2024_clusters.parquet')
    hunt['cluster_id'] = hunt.Name.map(norm)
    hunt['hunt_logage'] = hunt.logAge50; hunt['hunt_sig'] = (hunt.logAge84 - hunt.logAge16) / 2
    out = hunt[['cluster_id', 'Name', 'Type', 'N', 'CMDCl50', 'hunt_logage', 'hunt_sig', 'dist50']].rename(
        columns={'Name': 'hunt_name', 'Type': 'hunt_type', 'N': 'hunt_n', 'CMDCl50': 'hunt_cmdclass', 'dist50': 'dist_pc'})
    assert out.cluster_id.is_unique, out.cluster_id[out.cluster_id.duplicated()].tolist()

    bos = pd.read_csv(AGES / 'bossini2019_tablea.csv'); bos['cluster_id'] = bos.Cluster.map(norm)
    bos = bos.rename(columns={'logA': 'la_bos'}); bos['sig_bos'] = ((bos.E_logA - bos.e_logA).abs() / 2).clip(lower=0.02)
    cg = pd.read_csv(AGES / 'cantatgaudin2020_table1.csv'); cg['cluster_id'] = cg.Cluster.map(norm)
    cg = cg.rename(columns={'AgeNN': 'la_cg'}); cg['sig_cg'] = np.where(cg.la_cg < 8.5, 0.15, 0.10)   # CG20 §4: ~0.1-0.15 dex
    dias = pd.read_csv(AGES / 'dias2021_table12.csv'); dias['cluster_id'] = dias.Cluster.map(norm)
    dias = dias.rename(columns={'logage': 'la_dias', 'e_logage': 'sig_dias'})
    for d, cols in [(bos, ['la_bos', 'sig_bos']), (cg, ['la_cg', 'sig_cg']), (dias, ['la_dias', 'sig_dias'])]:
        out = out.merge(d[['cluster_id'] + cols].drop_duplicates('cluster_id'), on='cluster_id', how='left')

    hand = pd.read_csv(AGES / 'cluster_age_anchors.csv')
    hand['cluster_id'] = hand.cluster_id.map(lambda s: ALIAS.get(s, s))
    hand['la_hand'] = np.log10(hand.age_gyr * 1e9)
    hand['sig_hand'] = (hand.age_err_gyr / hand.age_gyr / np.log(10)).clip(lower=0.03)
    missing = set(hand.cluster_id) - set(out.cluster_id)
    assert not missing, f'hand anchors not in Hunt list: {missing}'
    out = out.merge(hand[['cluster_id', 'la_hand', 'sig_hand', 'method', 'reference', 'holdout']], on='cluster_id', how='left')

    L = out[['la_bos', 'la_cg', 'la_dias']].to_numpy(); S = out[['sig_bos', 'sig_cg', 'sig_dias']].to_numpy()
    n_lit = np.isfinite(L).sum(1)
    with np.errstate(all='ignore'):
        med = np.nanmedian(L, 1); spread = np.nanmax(L, 1) - np.nanmin(L, 1)
        sig_lit = np.where(n_lit >= 2, np.maximum(spread / 2, LIT_FLOOR), np.maximum(np.nanmax(S, 1), SINGLE_FLOOR))
    agree = (n_lit >= 2) & (spread <= AGREE)
    tier = np.full(len(out), 3); logage = out.hunt_logage.to_numpy().copy()
    sig = np.maximum(out.hunt_sig.fillna(HUNT_FLOOR).to_numpy(), HUNT_FLOOR)
    sig = np.where(logage >= 9.0, np.maximum(sig, HUNT_OLD_FLOOR), sig)
    refs = np.array(['Hunt+2024'] * len(out), dtype=object)
    m1 = n_lit >= 1
    tier[m1] = 2; logage[m1] = med[m1]; sig[m1] = sig_lit[m1]
    refs[m1] = [('Bossini19,' if np.isfinite(a) else '') + ('CG20,' if np.isfinite(b) else '') + ('Dias21' if np.isfinite(c) else '')
                for a, b, c in L[m1]]
    tier[agree] = 1
    # disagreeing literature (n>=2, spread > AGREE): keep the median but widen
    dis = (n_lit >= 2) & ~agree; sig[dis] = np.maximum(sig[dis], spread[dis] / 2)
    h = out.la_hand.notna().to_numpy()
    tier[h] = 0; logage[h] = out.la_hand[h]; sig[h] = out.sig_hand[h]
    refs[h] = (out.method[h].astype(str) + ': ' + out.reference[h].astype(str)).to_numpy()
    out['logage'] = logage; out['age_gyr'] = 10 ** (logage - 9); out['sig_dex'] = sig
    out['tier'] = tier; out['n_lit'] = n_lit; out['refs'] = refs; out['lit_spread'] = spread
    out['holdout'] = out.holdout.fillna(0).astype(int)
    out['hunt_minus_anchor'] = out.hunt_logage - out.logage
    cols = ['cluster_id', 'hunt_name', 'age_gyr', 'logage', 'sig_dex', 'tier', 'n_lit', 'lit_spread', 'refs', 'holdout',
            'hunt_logage', 'hunt_sig', 'hunt_minus_anchor', 'hunt_n', 'hunt_cmdclass', 'hunt_type', 'dist_pc',
            'la_bos', 'la_cg', 'la_dias', 'la_hand']
    out = out[cols].sort_values(['tier', 'age_gyr'], ascending=[True, False])
    p = AGES / 'cluster_age_anchors_v2.csv'; out.to_csv(p, index=False, float_format='%.4f')
    print('wrote', p, len(out))
    print(out.tier.value_counts().sort_index().rename('clusters per tier').to_string())
    o = out[out.hunt_type == 'o']
    for lo, hi in [(0.05, 0.3), (0.3, 1), (1, 2), (2, 4), (4, 20)]:
        q = o[(o.age_gyr >= lo) & (o.age_gyr < hi)]
        print(f'  {lo:>4}-{hi:<3} Gyr: {len(q):5d} clusters  tier0 {int((q.tier==0).sum()):3d} tier1 {int((q.tier==1).sum()):4d} '
              f'tier2 {int((q.tier==2).sum()):4d} hunt-only {int((q.tier==3).sum()):5d}  median sig {q.sig_dex.median():.2f} dex')
    old = o[(o.age_gyr >= 1) & (o.tier <= 1)]
    print(f'\nHunt bias vs anchor for >=1 Gyr tier<=1 clusters (n={len(old)}): median {old.hunt_minus_anchor.median():+.2f} dex, '
          f'16/84 {old.hunt_minus_anchor.quantile(.16):+.2f}/{old.hunt_minus_anchor.quantile(.84):+.2f}')
    print(out[out.cluster_id.isin(['ngc2682', 'ngc6791', 'ngc188', 'ngc6819', 'ngc752', 'ngc7789', 'ruprecht147', 'ngc6811', 'melotte25', 'ngc6939', 'ic4651', 'collinder261', 'melotte66', 'trumpler5'])]
          [['cluster_id', 'age_gyr', 'sig_dex', 'tier', 'refs', 'hunt_logage', 'la_bos', 'la_cg', 'la_dias']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
