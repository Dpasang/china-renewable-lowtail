#!/usr/bin/env python
"""Use the clipped RiverATLAS table to fix the two weaknesses of the hydropower model.

Input: dams/riveratlas_china.csv.gz, produced locally by clip_riveratlas.py.
Columns come from HydroATLAS v10 and use its own naming, which differs from the
aliases in the catalogue prose:
    dis_m3_pyr  annual mean discharge (m3/s)   [same as DIS_AV_CMS]
    ele_mt_cav  mean elevation of the reach catchment (m)
    slp_dg_cav  catchment-average slope (HydroATLAS units)
    ORD_STRA    Strahler order, used to pick the main stem in a cell
    NEXT_DOWN   downstream reach id, used to build the channel drop

Two products:

1. H08 bias. For each 0.5 deg cell, compare the main-stem atlas discharge with
   the H08 baseline (1961-1990) cell discharge. This quantifies why the implied
   capacity factor was 0.12 instead of ~0.4.

2. Physically based head. Drop from a cell's main stem to the next cell
   downstream, taken from ele_mt_cav. Compared against GDAT dam heights, this
   tests the 0.85 x height assumption.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import os
import numpy as np
import pandas as pd
import xarray as xr

BASE = _archive_path('analysis','')


def load_atlas(base):
    p = os.path.join(base, 'dams/riveratlas_china.csv.gz')
    d = pd.read_csv(p)
    keep = ['HYRIV_ID', 'NEXT_DOWN', 'LENGTH_KM', 'DIS_AV_CMS', 'dis_m3_pyr',
            'slp_dg_cav', 'ele_mt_cav', 'ORD_STRA', 'UPLAND_SKM']
    d = d[[c for c in keep if c in d.columns] + ['lon', 'lat']]
    if 'dis_m3_pyr' in d.columns:
        d['q'] = d.dis_m3_pyr.fillna(d.DIS_AV_CMS)
    else:
        d['q'] = d.DIS_AV_CMS
    print('reaches %d' % len(d))
    return d


def cell_table(d, lat, lon):
    d = d.copy()
    d['iy'] = np.abs(lat[None, :] - d.lat.values[:, None]).argmin(1)
    d['ix'] = np.abs(lon[None, :] - d.lon.values[:, None]).argmin(1)

    # main stem per cell = highest Strahler order, tie-break on discharge
    d = d.sort_values(['iy', 'ix', 'ORD_STRA', 'q'],
                      ascending=[True, True, False, False])
    main = d.drop_duplicates(subset=['iy', 'ix'], keep='first').copy()

    cell = main[['iy', 'ix', 'lon', 'lat', 'HYRIV_ID', 'NEXT_DOWN',
                 'q', 'ele_mt_cav', 'slp_dg_cav', 'ORD_STRA', 'UPLAND_SKM']].copy()
    cell = cell.rename(columns={'q': 'q_main', 'ele_mt_cav': 'ele_main'})

    # channel drop to the next cell downstream
    id2cell = main.set_index('HYRIV_ID')[['iy', 'ix', 'ele_mt_cav']]
    nxt = main.NEXT_DOWN.values
    drop = np.full(len(main), np.nan)
    pos = pd.Series(np.arange(len(main)), index=main.HYRIV_ID.values)
    for k, nd in enumerate(nxt):
        if nd in pos.index:
            j = pos[nd]
            if main.iy.values[j] != main.iy.values[k] or main.ix.values[j] != main.ix.values[k]:
                drop[k] = main.ele_mt_cav.values[k] - main.ele_mt_cav.values[j]
    cell['head_to_next_m'] = np.clip(drop, 0, None)

    # per-cell aggregates as a cross-check
    agg = d.groupby(['iy', 'ix']).agg(
        n_reach=('HYRIV_ID', 'size'),
        q_max=('q', 'max'),
        ele_max=('ele_mt_cav', 'max'),
        ele_min=('ele_mt_cav', 'min')).reset_index()
    agg['drop_in_cell_m'] = agg.ele_max - agg.ele_min
    cell = cell.merge(agg, on=['iy', 'ix'], how='left')
    print('cells with a main stem: %d' % len(cell))
    return cell


def h08_baseline(base, gcm, lat, lon):
    w = os.path.join(base, 'water',
                     'h08_%s_w5e5_historical_1850soc_default_dis_global_monthly_1850_2014.nc' % gcm.lower())
    d = xr.open_dataset(w).sel(lat=lat, lon=lon)
    q = d.dis.sel(time=slice('1961-01-01', '1990-12-31')).values
    out = np.nanmean(q, axis=0)
    d.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--gcm', default='GFDL-ESM4')
    ap.add_argument('--out', default=os.path.join(BASE, 'hydroatlas_out'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = np.load(os.path.join(args.base, 'china_mask.npz'))
    lat, lon, mask = m['lat'], m['lon'], m['mask'].astype(bool)

    d = load_atlas(args.base)
    cell = cell_table(d, lat, lon)
    cell = cell[mask[cell.iy.values, cell.ix.values]].copy()

    q08 = h08_baseline(args.base, args.gcm, lat, lon)
    cell['h08_mean'] = q08[cell.iy.values, cell.ix.values]
    ok = (cell.h08_mean > 1) & (cell.q_main > 1)
    cell['ratio'] = np.where(ok, cell.h08_mean / cell.q_main, np.nan)
    cell.to_csv(os.path.join(args.out, 'cells_atlas.csv'), index=False)

    print('\n=== H08 vs RiverATLAS main-stem discharge (cells >1 m3/s both) ===')
    s = cell[ok]
    print('n = %d' % len(s))
    print('ratio  p10 %.2f  median %.2f  p90 %.2f'
          % (np.nanpercentile(s.ratio, 10), np.nanmedian(s.ratio),
             np.nanpercentile(s.ratio, 90)))
    print('spearman rho %.3f' % s[['h08_mean', 'q_main']].corr(method='spearman').iloc[0, 1])
    # bias split: how much comes from small vs large rivers
    for lo, hi in [(1, 10), (10, 100), (100, 1000), (1000, 1e6)]:
        t = s[(s.q_main >= lo) & (s.q_main < hi)]
        if len(t) > 3:
            print('  atlas %6g-%6g m3/s: n=%4d  median ratio %.2f'
                  % (lo, hi, len(t), np.nanmedian(t.ratio)))

    print('\n=== head statistics ===')
    print('head_to_next_m   p10 %.0f  median %.0f  p90 %.0f  max %.0f'
          % tuple(np.nanpercentile(cell.head_to_next_m.dropna(), [10, 50, 90, 100])))
    print('drop_in_cell_m   p10 %.0f  median %.0f  p90 %.0f'
          % tuple(np.nanpercentile(cell.drop_in_cell_m.dropna(), [10, 50, 90])))

    # compare with GDAT dam heights at the same cells
    gd = os.path.join(args.base, 'dams/gdat/GDAT_data_v1/data/GDAT_v1_dams.shp')
    if os.path.exists(gd):
        import geopandas as gpd
        g = gpd.read_file(gd)
        g['Height'] = pd.to_numeric(g.Height, errors='coerce')
        xi = np.abs(lon[None, :] - g.Long.values[:, None]).argmin(1)
        yi = np.abs(lat[None, :] - g.Lat.values[:, None]).argmin(1)
        g['iy'], g['ix'] = yi, xi
        hb = g[g.Height.notna() & mask[yi, xi]][['iy', 'ix', 'Height']]
        hb = hb.groupby(['iy', 'ix']).Height.max().reset_index()
        j = hb.merge(cell[['iy', 'ix', 'head_to_next_m', 'drop_in_cell_m']],
                     on=['iy', 'ix'], how='inner')
        print('\n=== dam height vs atlas channel drop (same cells, n=%d) ===' % len(j))
        print('dam height      median %.0f m' % j.Height.median())
        print('head_to_next    median %.0f m   ratio to dam height %.2f'
              % (j.head_to_next_m.median(),
                 (j.head_to_next_m / j.Height).median()))
        print('drop_in_cell    median %.0f m   ratio to dam height %.2f'
              % (j.drop_in_cell_m.median(),
                 (j.drop_in_cell_m / j.Height).median()))
    print('\nSAVED', os.path.join(args.out, 'cells_atlas.csv'))


if __name__ == '__main__':
    main()
