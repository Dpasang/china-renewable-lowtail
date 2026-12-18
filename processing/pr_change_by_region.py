#!/usr/bin/env python
"""Regional precipitation change on the same dam-weighted basis as the
hydropower potential.

The national mean dilutes the signal: 89% of installed capacity sits in
Southwest China, so a national precipitation average says little about the
water that actually drives the turbines. Here each grid cell enters the
regional average with the weight of the net head of the dams located in it,
matching the head-weighted potential index used on the energy side.

Output feeds a direct test: does regional precipitation change explain
regional hydropower potential change?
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
GCMS = ['GFDL-ESM4', 'IPSL-CM6A-LR', 'MPI-ESM1-2-HR', 'MRI-ESM2-0', 'UKESM1-0-LL']


def pr_files(gcm, scenario, y0, y1):
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, scenario, gcm,
                                           '*_%s_pr_global_daily_*.nc' % scenario))):
        tail = os.path.basename(f).rsplit('_', 2)[-2:]
        try:
            a, b = int(tail[0]), int(tail[1].split('.')[0])
        except Exception:
            continue
        if b >= y0 and a <= y1:
            out.append(f)
    return out


def regional_pr(gcm, scenario, y0, y1, lat, lon, region_masks, bbox):
    """Area-weighted annual precipitation per region, accumulated in numpy.

    Deliberately avoids xarray/dask: a chunked groupby over 3650 time steps cost
    minutes of scheduler overhead with the data already in page cache, whereas
    plain numpy accumulation over three decade files takes seconds.
    """
    files = pr_files(gcm, scenario, y0, y1)
    if not files:
        return None
    total = None
    nyear = 0
    lat_src = lon_src = None
    for f in files:
        ds = xr.open_dataset(f)
        v = ds.pr.sel(time=slice('%d-01-01' % y0, '%d-12-31' % y1),
                      lat=slice(bbox[3], bbox[1]), lon=slice(bbox[0], bbox[2]))
        if v.time.size == 0:
            ds.close()
            continue
        arr = v.values * 86400.0                       # kg/m2/s -> mm/day
        s = arr.sum(axis=0)                            # mm over this span
        total = s if total is None else total + s
        nyear += len(np.unique(pd.DatetimeIndex(v.time.values).year))
        lat_src = v.lat.values
        lon_src = v.lon.values
        ds.close()
    if total is None or nyear == 0:
        return None
    ann = total / nyear                                # mm/yr
    # resample the frame onto the mask grid
    grid = xr.DataArray(ann, dims=('lat', 'lon'),
                        coords={'lat': lat_src, 'lon': lon_src})
    grid = grid.sel(lat=lat, lon=lon).values
    res = {}
    for reg, (mask, w) in region_masks.items():
        ww = np.where(mask, w, 0.0)
        if ww.sum() <= 0:
            continue
        res[reg] = float(np.nansum(grid * ww) / ww.sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--out', default=os.path.join(BASE, 'hydro_bc'))
    args = ap.parse_args()

    m = np.load(os.path.join(args.base, 'china_mask.npz'))
    lat, lon = m['lat'], m['lon']
    bbox = (float(lon.min()) - 0.5, float(lat.min()) - 0.5,
            float(lon.max()) + 0.5, float(lat.max()) + 0.5)

    dams = pd.read_csv(os.path.join(args.base, 'hydro_regions/dams_admin.csv'))
    dams = dams.dropna(subset=['region'])
    region_masks = {}
    for reg, g in dams.groupby('region'):
        mask = np.zeros((len(lat), len(lon)), bool)
        w = np.zeros((len(lat), len(lon)))
        np.add.at(w, (g.iy.values, g.ix.values), g.head_m.values)
        mask[w > 0] = True
        region_masks[reg] = (mask, w)
    print('regions:', {k: int(v[0].sum()) for k, v in region_masks.items()}, flush=True)

    windows = pd.read_csv(os.path.join(args.base, 'gwl/gwl_windows.csv'))
    rows = []
    for gcm in GCMS:
        sub = windows[windows.gcm == gcm]
        if sub.empty:
            continue
        ref = regional_pr(gcm, 'historical', 1961, 1990, lat, lon, region_masks, bbox)
        if ref is None:
            print('MISS ref', gcm, flush=True)
            continue
        print('%s ref: ' % gcm + ', '.join('%s %.0f' % (k, v) for k, v in ref.items()), flush=True)
        for scen, sw in sub.groupby('scenario'):
            for _, w in sw.iterrows():
                cur = regional_pr(gcm, scen, int(w.window_start), int(w.window_end),
                                  lat, lon, region_masks, bbox)
                if cur is None:
                    continue
                for reg, val in cur.items():
                    if reg in ref and ref[reg] > 0:
                        rows.append(dict(gcm=gcm, scenario=scen, gwl_level=w.gwl_level,
                                         region=reg, pr_ref_mm=ref[reg], pr_mm=val,
                                         rel_change_pr=val / ref[reg] - 1.0))
            print('  %s %s done' % (gcm, scen), flush=True)

    df = pd.DataFrame(rows)
    p = os.path.join(args.out, 'pr_change_by_region.csv')
    df.to_csv(p, index=False)
    print('SAVED', p, len(df))

    rg = pd.read_csv(os.path.join(args.base, 'hydro_regions/hydro_regions.csv'))
    rg = rg[rg.level == 'region'][['gcm', 'scenario', 'gwl_level', 'name', 'rel_change']]
    rg = rg.rename(columns={'name': 'region', 'rel_change': 'rel_change_pot'})
    j = df.merge(rg, on=['gcm', 'scenario', 'gwl_level', 'region'], how='inner')
    j.to_csv(os.path.join(args.out, 'pr_vs_hydro_region.csv'), index=False)
    print('\nmerged %d rows' % len(j))
    print('\n=== per-region: precipitation vs potential ===')
    for reg, g in j.groupby('region'):
        if len(g) < 5:
            continue
        r = np.corrcoef(g.rel_change_pr, g.rel_change_pot)[0, 1]
        rho = g[['rel_change_pr', 'rel_change_pot']].corr('spearman').iloc[0, 1]
        print('%-4s n=%3d  Pearson %+.3f  Spearman %+.3f' % (reg, len(g), r, rho))


if __name__ == '__main__':
    main()
