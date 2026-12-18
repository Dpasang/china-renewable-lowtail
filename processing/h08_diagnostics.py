#!/usr/bin/env python3
"""H08 discharge-based hydrological low-flow hazard, same schema as
compound_diagnostics.py so results are directly comparable.

H is redefined as monthly discharge below the 1961-1990 same-calendar-month
P10 (or P20) threshold. This replaces SPEI-3 < -1. It is a low-flow hazard
proxy, NOT simulated hydropower output (no head, turbine or reservoir model).

Only cells with non-trivial baseline flow are evaluated; zero-flow desert
cells would otherwise make H trivially false or trivially true.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
from pathlib import Path
import argparse
import itertools
import json
import numpy as np
import pandas as pd
import xarray as xr

from compound_diagnostics import SEASONS, probabilities, region_rows, paired_fields
from l2_risk_gwl import cal_index, load_mask, REGIONS


def open_discharge(base, gcm, scenario, lat, lon):
    """Open H08 dis and crop to the China sub-grid used by L1 CF/thresholds."""
    wdir = base/'water'
    tag = gcm.lower()
    hist = wdir/('h08_%s_w5e5_historical_1850soc_default_dis_global_monthly_1850_2014.nc' % tag)
    fut = wdir/('h08_%s_w5e5_%s_1850soc_default_dis_global_monthly_2015_2100.nc' % (tag, scenario))
    assert hist.exists(), hist
    paths = [hist]
    if not fut.exists():
        print('  WARN no future file for %s %s' % (gcm, scenario), flush=True)
    else:
        paths.append(fut)
    parts = []
    for p in paths:
        d = xr.open_dataset(p)
        # exact 0.5-degree grid; sel keeps the requested (descending-lat) order
        parts.append(d.sel(lat=lat, lon=lon))
    return parts


def monthly_threshold(parts, q):
    """Threshold (12, nlat, nlon) and baseline mean flow from 1961-1990."""
    base = xr.concat([d.dis.sel(time=slice('1961-01-01', '1990-12-31')) for d in parts],
                     dim='time').sortby('time')
    assert base.time.size == 360, ('baseline months', base.time.size)
    vals = np.asarray(base.values, dtype='float32')
    months = pd.DatetimeIndex(base.time.values).month
    q_thr = np.full((12,) + vals.shape[1:], np.nan, dtype='float32')
    for m in range(1, 13):
        q_thr[m-1] = np.nanquantile(vals[months == m], q, axis=0)
    mean_flow = np.nanmean(vals, axis=0)
    return q_thr, mean_flow, base.lat.values, base.lon.values


def window_counts(base, row, mask, thr_m, dis_parts, q_thr_m, min_flow_m):
    gcm, scen = row.gcm, row.scenario
    ws, we = int(row.window_start), int(row.window_end)
    cfdir = base/'l1_out/cf'
    files = sorted(cfdir.glob(gcm+'_historical_*.nc'))
    if we >= 2015:
        files += sorted(cfdir.glob(gcm+'_'+scen+'_*.nc'))
    assert files, (gcm, scen, 'no CF')
    parts = [xr.open_dataset(p) for p in files]
    alltimes = pd.DatetimeIndex(np.concatenate([d.time.values for d in parts]))
    assert alltimes.is_unique, 'overlapping CF segments'
    counts = np.zeros((5, 8, int(mask.sum())), dtype=np.int64)
    try:
        for year in range(ws, we+1):
            slices = [d.sel(time=slice('%d-01-01' % year, '%d-12-31' % year)) for d in parts]
            slices = [d for d in slices if d.time.size]
            assert slices, ('empty year', year)
            ds = xr.concat(slices, dim='time').sortby('time')
            expected = pd.DatetimeIndex(pd.date_range('%d-01-01' % year, '%d-12-31' % year))
            times = pd.DatetimeIndex(ds.time.values).normalize()
            assert times.is_unique and times.equals(expected), ('incomplete CF days', year)
            av = ds.cf_pv.values[:, mask]
            bv = ds.cf_wind.values[:, mask]
            assert np.isfinite(av).all() and np.isfinite(bv).all()
            keys = cal_index(times)
            a = av < thr_m['cf_pv'][keys]
            b = bv < thr_m['cf_wind'][keys]
            dsl = [d.dis.sel(time=slice('%d-01-01' % year, '%d-12-31' % year)) for d in dis_parts]
            dsl = [d for d in dsl if d.time.size]
            assert dsl, ('empty discharge year', year)
            dv = xr.concat(dsl, dim='time').sortby('time')
            mt = pd.DatetimeIndex(dv.time.values)
            assert len(mt) == 12, ('discharge months', year, len(mt))
            qv = dv.values[:, mask]
            okq = np.isfinite(qv)
            if min_flow_m.any():
                assert okq[:, min_flow_m].all(), ('discharge nonfinite at evaluated cells', year)
            qv = np.where(okq, qv, 0.0)
            mapping = {m: i for i, m in enumerate(mt.month)}
            midx = np.array([mapping[m] for m in times.month], dtype=int)
            h = qv[midx] < q_thr_m[times.month.to_numpy() - 1]
            h &= min_flow_m[None, :]
            j, t = a & b, a & b & h
            ah, bh = a & h, b & h
            season_index = (times.month.to_numpy() % 12)//3 + 1
            for k in range(5):
                take = np.ones(len(times), bool) if k == 0 else season_index == k
                counts[k, 0] += take.sum()
                for index, flag in enumerate((a, b, h, j, t, ah, bh), 1):
                    counts[k, index] += flag[take].sum(axis=0)
    finally:
        for d in parts:
            d.close()
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=_archive_path('analysis',''))
    ap.add_argument('--out', default=None)
    ap.add_argument('--gcm', required=True)
    ap.add_argument('--quantile', type=float, default=0.10)
    ap.add_argument('--min-flow', type=float, default=1.0,
                    help='baseline mean discharge m3/s required to evaluate a cell')
    args = ap.parse_args()
    base = Path(args.base)
    out = Path(args.out) if args.out else base/('diagnostics_h08_%s' % args.gcm)
    out.mkdir(parents=True, exist_ok=True)

    lat, lon, mask = load_mask()
    la, lo = np.meshgrid(lat, lon, indexing='ij')
    weights = np.cos(np.deg2rad(la[mask]))
    regions_all = {'CN': np.ones(int(mask.sum()), bool)}
    regions_all.update({r: fn(la, lo)[mask] for r, fn in REGIONS.items()})

    wn = pd.read_csv(base/'gwl/gwl_windows.csv')
    wn = wn[wn.gcm == args.gcm]
    assert len(wn), 'no windows for gcm'

    summary, paired = [], []
    for scen, sw in wn.groupby('scenario'):
        dis_parts = open_discharge(base, args.gcm, scen, lat, lon)
        q_thr, mean_flow, dlat, dlon = monthly_threshold(dis_parts, args.quantile)
        assert np.array_equal(dlat, lat) and np.array_equal(dlon, lon), 'grid mismatch'
        min_flow = np.isfinite(mean_flow) & (mean_flow >= args.min_flow)
        q_thr_m = q_thr[:, mask]
        min_flow_m = (min_flow & mask)[mask]
        # keep every metric on the same flow-valid domain for a fair comparison
        regions = {r: (sel & min_flow_m) for r, sel in regions_all.items()}
        print('SCEN %s cells_with_flow=%d / %d' %
              (scen, int((min_flow & mask).sum()), int(mask.sum())), flush=True)
        with np.load(base/'l2_out'/('thr_%s_1961_1990.npz' % args.gcm)) as z:
            thr_m = {k: z[k][:, mask] for k in ('cf_pv', 'cf_wind')}
        cache = {}
        for row in sw.itertuples():
            key = '%s_%s_%g_%d_%d' % (args.gcm, scen, row.gwl_level, row.window_start, row.window_end)
            path = out/(key+'.npz')
            if path.exists():
                with np.load(path) as z:
                    counts = z['counts']
            else:
                counts = window_counts(base, row, mask, thr_m, dis_parts, q_thr_m, min_flow_m)
                temp = out/(key+'.partial.npz')
                np.savez_compressed(temp, counts=counts, lat=la[mask], lon=lo[mask],
                                    seasons=np.array(SEASONS))
                temp.replace(path)
            probs = {s: probabilities(counts[k]) for k, s in enumerate(SEASONS)}
            cache[float(row.gwl_level)] = probs
            ident = dict(gcm=args.gcm, scenario=scen, gwl_level=row.gwl_level,
                         window_start=row.window_start, window_end=row.window_end,
                         h_source='h08_dis', q=args.quantile, min_flow=args.min_flow)
            summary += region_rows(probs, regions, weights, ident)
            print('DONE', key, flush=True)
        for low, high in itertools.combinations(sorted(cache), 2):
            fields = {s: paired_fields(cache[low][s], cache[high][s]) for s in SEASONS}
            paired += region_rows(fields, regions, weights,
                dict(gcm=args.gcm, scenario=scen, level_from=low, level_to=high,
                     h_source='h08_dis', q=args.quantile))
        for d in dis_parts:
            d.close()

    pd.DataFrame(summary).to_csv(out/'regional_probabilities.csv', index=False)
    pd.DataFrame(paired).to_csv(out/'paired_changes.csv', index=False)
    meta = {'h_source': 'H08 monthly discharge (1850soc, climate-only)',
            'h_definition': 'dis < same-calendar-month P%.0f of 1961-1990' % (args.quantile*100),
            'min_flow_m3s': args.min_flow,
            'note': 'low-flow hazard proxy, not simulated hydropower output',
            'spatial_weight': 'cos(latitude); local metrics first, spatial mean second',
            'uncertainty': 'descriptive only; no significance tests'}
    (out/'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('COMPLETE', len(summary), 'rows;', len(paired), 'paired', flush=True)


if __name__ == '__main__':
    main()
