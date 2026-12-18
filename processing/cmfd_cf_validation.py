#!/usr/bin/env python
"""Validate the ISIMIP3b capacity-factor conversion against CMFD v2 observations.

CMFD (China Meteorological Forcing Dataset) is a 0.1 deg daily product built
from station observations and reanalysis, covering 1951-2024. It provides the
same driving variables as the ISIMIP3b fields, so applying the identical
conversion (l1_convert.pv_cf / wind_cf) to CMFD gives an observational benchmark
for the ISIMIP capacity factors over the 1961-1990 threshold period.

Purpose of the check: the paper calls its capacity factors "resource quality".
That claim requires that the conversion chain reproduces observed spatial
patterns and seasonal cycles, not merely that it is internally consistent.

Outputs: annual mean CF of both products on the ISIMIP 0.5 deg grid,
correlation, bias, RMSE, and a per-season comparison.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr

BASE = _archive_path('analysis','')
CMFD = _archive_path('cmfd','')
sys.path.insert(0, BASE)
import l1_convert as L1


def cmfd_path(var, year):
    return os.path.join(CMFD, '%s_CMFD_V0200_B-01_01dy_010deg_%d01-%d12.nc' % (var, year, year))


def block_mean(a, f=5):
    """0.1 deg -> 0.5 deg by 5x5 block average; a is (t, lat, lon)."""
    t, ny, nx = a.shape
    ny2, nx2 = ny // f, nx // f
    a = a[:, :ny2 * f, :nx2 * f]
    return a.reshape(t, ny2, f, nx2, f).mean(axis=(2, 4))


def load_year(year):
    ds = {}
    for v in ('srad', 'temp', 'wind', 'pres', 'shum'):
        d = xr.open_dataset(cmfd_path(v, year))
        ds[v] = d[v].values.astype('float32')
        if v == 'temp':
            lat = d.lat.values.copy()
            lon = d.lon.values.copy()
        d.close()
    return ds, lat, lon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--y0', type=int, default=1961)
    ap.add_argument('--y1', type=int, default=1990)
    ap.add_argument('--gcm', default='GFDL-ESM4')
    ap.add_argument('--out', default=os.path.join(BASE, 'validation'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = np.load(os.path.join(BASE, 'china_mask.npz'))
    ilat, ilon, mask = m['lat'], m['lon'], m['mask'].astype(bool)

    # accumulators on the CMFD 0.5 deg grid
    acc_pv = acc_wd = None
    n_yr = 0
    for y in range(args.y0, args.y1 + 1):
        ds, c_lat, c_lon = load_year(y)
        t = ds['temp']
        if float(np.nanmean(t)) > 150:      # Kelvin
            tas = t
        else:
            tas = t + 273.15
        pv = L1.pv_cf(ds['srad'], tas)
        wd = L1.wind_cf(ds['wind'], ds['pres'], tas, ds['shum'])
        # annual mean first: leap years have 366 days and would break the
        # time axis alignment if daily fields were accumulated
        pv5 = block_mean(pv).mean(axis=0)
        wd5 = block_mean(wd).mean(axis=0)
        acc_pv = pv5 if acc_pv is None else acc_pv + pv5
        acc_wd = wd5 if acc_wd is None else acc_wd + wd5
        n_yr += 1
        if y % 5 == 0 or y == args.y1:
            print('  %d done (%d yrs)' % (y, n_yr), flush=True)
    cm_pv = (acc_pv / n_yr).astype('float32')     # (80, 140)
    cm_wd = (acc_wd / n_yr).astype('float32')

    # grid of the block means: centres of 5-cell blocks
    bl_lat = c_lat[:400].reshape(80, 5).mean(axis=1)
    bl_lon = c_lon[:700].reshape(140, 5).mean(axis=1)

    cm = xr.Dataset({'cf_pv': (('lat', 'lon'), cm_pv),
                     'cf_wind': (('lat', 'lon'), cm_wd)},
                    coords={'lat': bl_lat, 'lon': bl_lon})
    # align to the ISIMIP grid
    cm_i = cm.interp(lat=ilat, lon=ilon, method='nearest')
    cm_ann = cm_i

    # ISIMIP annual mean over the same period
    p = os.path.join(BASE, 'l1_out/cf', '%s_historical_1941_2014.nc' % args.gcm)
    d = xr.open_dataset(p)
    d = d.sel(time=slice('%d-01-01' % args.y0, '%d-12-31' % args.y1))
    is_ann = xr.Dataset({'cf_pv': d.cf_pv.mean(dim='time'),
                         'cf_wind': d.cf_wind.mean(dim='time')})
    d.close()

    rows = []
    for v in ('cf_pv', 'cf_wind'):
        a = cm_ann[v].values[mask]
        b = is_ann[v].values[mask]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        rows.append(dict(var=v, n=int(ok.sum()),
                         cmfd_mean=float(a.mean()), isimip_mean=float(b.mean()),
                         bias=float((b - a).mean()), rmse=float(np.sqrt(((b - a) ** 2).mean())),
                         pearson=float(np.corrcoef(a, b)[0, 1]),
                         spearman=float(pd.Series(a).corr(pd.Series(b), method='spearman'))))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(args.out, 'cf_validation_stats.csv'), index=False)
    print('\n=== annual mean CF, CMFD vs ISIMIP (%d-%d, China mask) ===' % (args.y0, args.y1))
    print(st.round(4).to_string(index=False))

    np.savez(os.path.join(args.out, 'cf_validation_fields.npz'),
             lat=ilat, lon=ilon, mask=mask,
             cmfd_pv=cm_ann.cf_pv.values, cmfd_wind=cm_ann.cf_wind.values,
             isimip_pv=is_ann.cf_pv.values, isimip_wind=is_ann.cf_wind.values)
    print('SAVED', args.out)


if __name__ == '__main__':
    main()
