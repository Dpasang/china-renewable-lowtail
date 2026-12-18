#!/usr/bin/env python3
"""Side-by-side comparison: SPEI-based vs H08 low-flow-based compound risk (GFDL).

Both use the same CF thresholds, windows and spatial weights. The only change
is the H definition, so differences isolate the hydrological proxy choice.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
from pathlib import Path
import numpy as np
import pandas as pd

B = Path(_archive_path('analysis',''))
COLS = ['p_h', 'p_j', 'p_t', 'p_j_h', 'p_j_not_h', 'rr',
        'p_a_h', 'p_a_not_h', 'rr_a', 'p_b_h', 'p_b_not_h', 'rr_b']


def load(path, label):
    d = pd.read_csv(path)
    d = d[(d.region == 'CN') & (d.season == 'ALL')]
    pv = d.pivot_table(index='gwl_level', columns='metric', values='value', aggfunc='mean')
    rows = []
    for lv, r in pv.iterrows():
        rows.append(dict(h_source=label, gwl_level=lv,
                         p_h=r.get('p_h'), p_j=r.get('p_j'), p_t=r.get('p_t'),
                         p_j_h=r.get('p_j_h'), p_j_not_h=r.get('p_j_not_h'),
                         rr=r.get('conditional_rr'),
                         p_a_h=r.get('p_a_h'), p_a_not_h=r.get('p_a_not_h'),
                         rr_a=r.get('conditional_rr_a'),
                         p_b_h=r.get('p_b_h'), p_b_not_h=r.get('p_b_not_h'),
                         rr_b=r.get('conditional_rr_b')))
    return pd.DataFrame(rows)


frames = [load(B/'diagnostics_v3/regional_probabilities.csv', 'SPEI-3<-1')]
for q in (0.10, 0.20):
    p = B/('diagnostics_h08_GFDL_q%.2f' % q)/'regional_probabilities.csv'
    if p.exists():
        frames.append(load(p, 'H08 P%.0f' % (q*100)))
    else:
        print('MISSING', p)

out = pd.concat(frames, ignore_index=True)
print(out[['h_source', 'gwl_level'] + COLS].round(4).to_string(index=False))
out.to_csv(B/'h08_vs_spei_gfdl.csv', index=False)
print('\nwrote h08_vs_spei_gfdl.csv')
