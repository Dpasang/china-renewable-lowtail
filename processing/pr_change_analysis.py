#!/usr/bin/env python
"""China-mean precipitation change per GCM and warming window.

Purpose: the five GCMs disagree strongly on the sign of hydropower potential
change (GFDL near -30%, MRI up to +20% at 3.5 degC). If that disagreement tracks
each model's precipitation response over China, the spread is an interpretable
physical result rather than computational noise.

Precipitation is area-weighted with cos(lat) over the same China mask used for
the resource assessment, and expressed as mm/year.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import glob
import os
import numpy as np
import pandas as pd
import xarray as xr

BASE = _archive_path('analysis','')
RAW = _archive_path('climate','')


def open_pr(gcm, scenario, y0, y1, lat, lon, bbox):
    pats = [
        os.path.join(RAW, scenario, gcm, '*_%s_pr_global_daily_*.nc' % scenario),
    ]
    files = []
    for p in pats:
        for f in sorted(glob.glob(p)):
            tail = os.path.basename(f).rsplit('_', 2)[-2:]
            try:
                a, b = int(tail[0]), int(tail[1].split('.')[0])
            except Exception:
                continue
            if b >= y0 and a <= y1:
                files.append(f)
    if not files:
        return None, None
    ds = xr.open_mfdataset(files, combine='by_coords', chunks={'time': 365})
    v = ds.pr.sel(lat=slice(bbox[3], bbox[1]), lon=slice(bbox[0], bbox[2]))
    v = v.sel(time=slice('%d-01-01' % y0, '%d-12-31' % y1))
    # kg m-2 s-1 -> mm/day
    daily = (v * 86400.0).resample(time='YS').sum(dim='time')
    sub = daily.sel(lat=lat, lon=lon)
    w = np.cos(np.deg2rad(sub.lat))
    ann = (sub * w).sum(dim='lat') / w.sum()
    ann = ann.mean(dim='lon').values
    years = daily.time.dt.year.values
    ds.close()
    return ann, years


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--out', default=os.path.join(BASE, 'hydro_bc'))
    args = ap.parse_args()

    m = np.load(os.path.join(args.base, 'china_mask.npz'))
    lat, lon = m['lat'], m['lon']
    bbox = (float(lon.min()) - 0.5, float(lat.min()) - 0.5,
            float(lon.max()) + 0.5, float(lat.max()) + 0.5)
    wpath = os.path.join(args.base, 'gwl/gwl_windows.csv')
    windows = pd.read_csv(wpath)

    rows = []
    for gcm in ['GFDL-ESM4', 'IPSL-CM6A-LR', 'MPI-ESM1-2-HR', 'MRI-ESM2-0', 'UKESM1-0-LL']:
        sub = windows[windows.gcm == gcm]
        if sub.empty:
            continue
        # 1961-1990 lives in the historical archive, not in any SSP directory
        ref, _ = open_pr(gcm, 'historical', 1961, 1990, lat, lon, bbox)
        if ref is None:
            print('MISS ref', gcm, flush=True)
            continue
        ref_mean = float(np.nanmean(ref))
        print('%s baseline %.0f mm/yr' % (gcm, ref_mean), flush=True)
        for scen, sw in sub.groupby('scenario'):
            for _, w in sw.iterrows():
                ann, yrs = open_pr(gcm, scen, int(w.window_start), int(w.window_end), lat, lon, bbox)
                if ann is None:
                    continue
                val = float(np.nanmean(ann))
                rows.append(dict(gcm=gcm, scenario=scen, gwl_level=w.gwl_level,
                                 window_start=int(w.window_start), window_end=int(w.window_end),
                                 pr_ref_mm=ref_mean, pr_mm=val,
                                 rel_change_pr=val / ref_mean - 1.0))
            print('  %s %s done' % (gcm, scen), flush=True)

    df = pd.DataFrame(rows)
    p = os.path.join(args.out, 'pr_change.csv')
    df.to_csv(p, index=False)
    print('SAVED', p, len(df))

    # merge with the bias-corrected hydropower response
    hp = os.path.join(args.out, 'hydro_potential_all.csv')
    parts = glob.glob(os.path.join(args.out, 'hydro_potential_*.csv'))
    if parts:
        h = pd.concat([pd.read_csv(x) for x in parts])
        j = df.merge(h[['gcm', 'scenario', 'gwl_level', 'rel_change_potential']],
                     on=['gcm', 'scenario', 'gwl_level'], how='inner')
        j.to_csv(os.path.join(args.out, 'pr_vs_hydro.csv'), index=False)
        if len(j) > 3:
            r = np.corrcoef(j.rel_change_pr, j.rel_change_potential)[0, 1]
            rho = j[['rel_change_pr', 'rel_change_potential']].corr('spearman').iloc[0, 1]
            print('\npairs %d  Pearson r = %.3f  Spearman rho = %.3f' % (len(j), r, rho))
            print(j.groupby('gcm')[['rel_change_pr', 'rel_change_potential']].median().round(3).to_string())


if __name__ == '__main__':
    main()
