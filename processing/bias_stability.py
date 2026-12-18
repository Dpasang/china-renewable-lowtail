#!/usr/bin/env python
"""Is the CMFD-to-ISIMIP capacity-factor bias constant in time?

The paper uses wind capacity factors only through relative changes, on the
argument that a constant bias is absorbed by the fixed per-cell threshold. That
argument fails if the bias drifts with the climate, in which case a trend in the
bias would be mistaken for a trend in the resource.

This script samples a set of years across 1961-1990, computes annual mean
capacity factors from CMFD and from ISIMIP for the same years, and tests whether
the difference or ratio shows a trend or large interannual scatter.

Metrics per year: national mean CF for both products, absolute difference, ratio.
Summary: coefficient of variation of the difference, its linear trend, and the
correlation of the difference with year.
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
    t, ny, nx = a.shape
    ny2, nx2 = ny // f, nx // f
    a = a[:, :ny2 * f, :nx2 * f]
    return a.reshape(t, ny2, f, nx2, f).mean(axis=(2, 4))


def cmfd_year(year, ilat, ilon):
    vals = {}
    for v in ('srad', 'temp', 'wind', 'pres', 'shum'):
        d = xr.open_dataset(cmfd_path(v, year))
        vals[v] = d[v].values.astype('float32')
        if v == 'srad':
            clat = d.lat.values.copy()
            clon = d.lon.values.copy()
        d.close()
    t = vals['temp']
    tas = t if float(np.nanmean(t)) > 150 else t + 273.15
    pv = L1.pv_cf(vals['srad'], tas)
    wd = L1.wind_cf(vals['wind'], vals['pres'], tas, vals['shum'])
    pv5 = block_mean(pv).mean(axis=0)
    wd5 = block_mean(wd).mean(axis=0)
    bl_lat = clat[:400].reshape(80, 5).mean(axis=1)
    bl_lon = clon[:700].reshape(140, 5).mean(axis=1)
    ds = xr.Dataset({'cf_pv': (('lat', 'lon'), pv5), 'cf_wind': (('lat', 'lon'), wd5)},
                    coords={'lat': bl_lat, 'lon': bl_lon})
    return ds.interp(lat=ilat, lon=ilon, method='nearest')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gcm', default='GFDL-ESM4')
    ap.add_argument('--out', default=os.path.join(BASE, 'validation'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = np.load(os.path.join(BASE, 'china_mask.npz'))
    lat, lon, mask = m['lat'], m['lon'], m['mask'].astype(bool)
    years = [1961, 1966, 1971, 1976, 1981, 1986, 1990]

    p = os.path.join(BASE, 'l1_out/cf', '%s_historical_1941_2014.nc' % args.gcm)
    d = xr.open_dataset(p)

    rows = []
    for y in years:
        cm = cmfd_year(y, lat, lon)
        sl = slice('%d-01-01' % y, '%d-12-31' % y)
        isv = d.sel(time=sl)
        for v in ('cf_pv', 'cf_wind'):
            a = cm[v].values[mask]
            b = isv[v].mean(dim='time').values[mask]
            ok = np.isfinite(a) & np.isfinite(b)
            rows.append(dict(year=y, var=v,
                             cmfd=float(np.nanmean(a[ok])),
                             isimip=float(np.nanmean(b[ok])),
                             diff=float(np.nanmean(b[ok] - a[ok])),
                             ratio=float(np.nanmean(b[ok] / a[ok])),
                             pearson=float(np.corrcoef(a[ok], b[ok])[0, 1])))
        print('  %d done' % y, flush=True)
    d.close()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'bias_stability.csv'), index=False)

    print('\n=== year-by-year national means ===')
    for v in ('cf_pv', 'cf_wind'):
        s = df[df.var == v].sort_values('year')
        print('\n%s' % v)
        print(s[['year', 'cmfd', 'isimip', 'diff', 'ratio', 'pearson']].round(4).to_string(index=False))
        dif = s['diff'].values
        rat = s['ratio'].values
        ty = s['year'].values
        cv = dif.std() / abs(dif.mean()) if dif.mean() != 0 else np.nan
        r_year = np.corrcoef(ty, dif)[0, 1]
        slope = np.polyfit(ty, dif, 1)[0]
        print('  diff mean %+.4f  sd %.4f  CV %.2f' % (dif.mean(), dif.std(), cv))
        print('  ratio mean %.3f  sd %.3f' % (rat.mean(), rat.std()))
        print('  diff vs year: r %+.3f  slope %+.2e per yr' % (r_year, slope))
        print('  -> %s' % ('bias stable (no detectable drift)' if abs(r_year) < 0.5
                           else 'bias DRIFTS with year'))


if __name__ == '__main__':
    main()
