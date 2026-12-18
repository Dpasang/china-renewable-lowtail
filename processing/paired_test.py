#!/usr/bin/env python
"""Paired statistics within each (GCM, SSP): the defensible alternative to
comparing medians across unequal member sets.

Members differ between warming levels (15 down to 8), and the loss is not
random. Comparing ensemble medians therefore mixes two things: the warming
effect and the change in who provides the median. Here every change is computed
inside one (GCM, SSP) pair, so the contrast is between two windows of the same
model realisation.

Reports, per warming interval:
  - median paired change and sign-consistency rate
  - the same statistic computed from raw ensemble medians, for comparison
  - whether the two agree in sign and magnitude

Outputs: paired_stats.csv, printed summary.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import os
import numpy as np
import pandas as pd

BASE = _archive_path('analysis','')
V3 = os.path.join(BASE, 'diagnostics_v3')
METRICS = {'p_a': 'P(A) PV', 'p_b': 'P(B) wind', 'p_j': 'P(JOINT)',
           'p_h': 'P(H) drought', 'p_t': 'P(TRIPLE)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--out', default=os.path.join(BASE, 'paired_out'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = pd.read_csv(os.path.join(V3, 'regional_probabilities.csv'))
    d = d[(d.region == 'CN') & (d.season == 'ALL')]
    piv = d.pivot_table(index=['gcm', 'scenario', 'gwl_level'],
                        columns='metric', values='value', aggfunc='mean').reset_index()

    # ensemble medians per level (what the paper tables report)
    ens = piv.groupby('gwl_level')[[c for c in METRICS if c in piv.columns]].median()

    rows = []
    levels = sorted(piv.gwl_level.unique())
    for m, label in METRICS.items():
        if m not in piv.columns:
            continue
        for i in range(len(levels) - 1):
            lo, hi = levels[i], levels[i + 1]
            a = piv[np.isclose(piv.gwl_level, lo)].set_index(['gcm', 'scenario'])[m]
            b = piv[np.isclose(piv.gwl_level, hi)].set_index(['gcm', 'scenario'])[m]
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            delta = (b.loc[common] - a.loc[common]).dropna()
            if len(delta) == 0:
                continue
            ens_delta = ens.loc[hi, m] - ens.loc[lo, m]
            rows.append(dict(metric=m, label=label, level_from=lo, level_to=hi,
                             n_pairs=len(delta),
                             paired_median_delta=float(delta.median()),
                             paired_mean_delta=float(delta.mean()),
                             frac_positive=float((delta > 0).mean()),
                             ensemble_delta=float(ens_delta),
                             sign_agree=bool(np.sign(delta.median()) == np.sign(ens_delta))))
    df = pd.DataFrame(rows)
    p = os.path.join(args.out, 'paired_stats.csv')
    df.to_csv(p, index=False)
    print('SAVED', p, len(df), 'rows')

    print('\n=== adjacent-level paired changes (CN, ALL season) ===')
    for m, label in METRICS.items():
        s = df[df.metric == m]
        if s.empty:
            continue
        print('\n%-14s' % label)
        print(s[['level_from', 'level_to', 'n_pairs', 'paired_median_delta',
                 'frac_positive', 'ensemble_delta', 'sign_agree']]
              .round(4).to_string(index=False))

    # full span 0.5 -> 3.5, same pairing logic
    print('\n=== full span 0.5 -> 3.5, paired within (GCM, SSP) ===')
    out = []
    for m, label in METRICS.items():
        if m not in piv.columns:
            continue
        a = piv[np.isclose(piv.gwl_level, 0.5)].set_index(['gcm', 'scenario'])[m]
        b = piv[np.isclose(piv.gwl_level, 3.5)].set_index(['gcm', 'scenario'])[m]
        common = a.index.intersection(b.index)
        delta = (b.loc[common] - a.loc[common]).dropna()
        rel = (b.loc[common] / a.loc[common] - 1).replace([np.inf, -np.inf], np.nan).dropna()
        ens_delta = ens.loc[3.5, m] - ens.loc[0.5, m]
        out.append(dict(label=label, n_pairs=len(delta),
                        paired_median=float(delta.median()),
                        frac_positive=float((delta > 0).mean()),
                        paired_rel_median=float(rel.median()),
                        ensemble_delta=float(ens_delta),
                        sign_agree_frac='%.0f%%' % (100 * (delta > 0).mean())))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(args.out, 'paired_full_span.csv'), index=False)
    print(o.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
