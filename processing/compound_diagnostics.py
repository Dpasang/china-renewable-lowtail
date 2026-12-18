#!/usr/bin/env python3
"""Grid-first, season-conditioned compound probabilities; no significance claims.

Writes reusable per-window NPZ counts/probabilities, area-weighted regional
summaries, and paired same-GCM/SSP changes. Zero probabilities remain zero;
unestimable conditional probabilities are NaN, never pseudo-count adjusted.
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
from l2_risk_gwl import cal_index, load_mask, REGIONS

SEASONS = ('ALL', 'DJF', 'MAM', 'JJA', 'SON')
METRICS = ('p_a', 'p_b', 'p_h', 'p_j', 'p_t', 'p_j_h', 'p_j_not_h',
           'p_a_h', 'p_a_not_h', 'p_b_h', 'p_b_not_h',
           'independent_ab', 'excess_ab', 'ratio_ab', 'excess_jh', 'ratio_jh',
           'conditional_rr', 'conditional_rr_a', 'conditional_rr_b')


def divide(a, b):
    out = np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan)
    return np.divide(a, b, out=out, where=np.asarray(b) > 0)


def probabilities(counts):
    n, a, b, h, j, t, ah, bh = counts
    pa, pb, ph, pj, pt = [divide(v, n) for v in (a, b, h, j, t)]
    qh, qn = divide(t, h), divide(j-t, n-h)
    # Single-source conditional probabilities: is the RR<1 effect PV or wind?
    qah, qan = divide(ah, h), divide(a-ah, n-h)
    qbh, qbn = divide(bh, h), divide(b-bh, n-h)
    ind = pa*pb
    return dict(zip(METRICS, (pa, pb, ph, pj, pt, qh, qn,
                qah, qan, qbh, qbn,
                ind, pj-ind, divide(pj, ind), pt-pj*ph, divide(pt, pj*ph),
                divide(qh, qn), divide(qah, qan), divide(qbh, qbn))))


def window_counts(base, row, mask, thr):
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
    wn = pd.read_csv(base/'gwl/gwl_windows.csv')
    group = wn[(wn.gcm == gcm) & (wn.scenario == scen)]
    sp = base/'l1_out/spei'/('spei3_%s_%s_%d_%d.nc' %
                (gcm, scen, group.window_start.min(), group.window_end.max()))
    counts = np.zeros((5, 8, int(mask.sum())), dtype=np.int64)
    try:
        with xr.open_dataset(sp) as hydro:
            reference = parts[0]
            assert np.array_equal(reference.lat, hydro.lat)
            assert np.array_equal(reference.lon, hydro.lon)
            for year in range(ws, we+1):
                slices = [d.sel(time=slice('%d-01-01'%year, '%d-12-31'%year))
                          for d in parts]
                slices = [d for d in slices if d.time.size]
                assert slices, ('empty year', year)
                ds = xr.concat(slices, dim='time').sortby('time')
                expected = pd.DatetimeIndex(pd.date_range('%d-01-01'%year, '%d-12-31'%year))
                # CF time stamps differ by GCM (some at 00:00, some at 12:00);
                # compare calendar dates, then use normalized times downstream.
                times = pd.DatetimeIndex(ds.time.values).normalize()
                assert times.is_unique and times.equals(expected), ('incomplete CF days', year)
                for d in slices:
                    assert np.array_equal(reference.lat, d.lat)
                    assert np.array_equal(reference.lon, d.lon)
                av = ds.cf_pv.values[:, mask]
                bv = ds.cf_wind.values[:, mask]
                assert np.isfinite(av).all() and np.isfinite(bv).all()
                keys = cal_index(times)
                a = av < thr['cf_pv'][keys][:, mask]
                b = bv < thr['cf_wind'][keys][:, mask]
                mon = hydro.spei3.sel(time=slice('%d-01-01'%year, '%d-12-31'%year))
                mt = pd.DatetimeIndex(mon.time.values)
                assert len(mt) == 12 and set(mt.month) == set(range(1, 13))
                mv = mon.values[:, mask]
                assert np.isfinite(mv).all(), ('SPEI nonfinite', year)
                mapping = {m: i for i, m in enumerate(mt.month)}
                h = mv[[mapping[m] for m in times.month]] < -1.0
                j, t = a & b, a & b & h
                ah, bh = a & h, b & h
                season_index = (times.month.to_numpy() % 12)//3 + 1
                for k in range(5):
                    take = np.ones(len(times), bool) if k == 0 else season_index == k
                    counts[k, 0] += take.sum()
                    for index, flag in enumerate((a, b, h, j, t, ah, bh), 1):
                        counts[k, index] += flag[take].sum(axis=0)
    finally:
        for ds in parts:
            ds.close()
    return counts


def weighted(values, weights):
    ok = np.isfinite(values)
    return float(np.sum(values[ok]*weights[ok])/weights[ok].sum()) if ok.any() else np.nan


def region_rows(values, regions, weights, identity):
    rows = []
    for region, select in regions.items():
        for season, fields in values.items():
            for metric, vector in fields.items():
                valid = select & np.isfinite(vector)
                rows.append(dict(identity, region=region, season=season, metric=metric,
                    value=weighted(vector[select], weights[select]),
                    n_cells=int(select.sum()), n_valid_cells=int(valid.sum()),
                    valid_weight_fraction=float(weights[valid].sum()/weights[select].sum())))
    return rows


def paired_fields(p0, p1):
    # Exact additive split: joint change = independent-marginal + excess change.
    out = {'delta_'+m: p1[m]-p0[m] for m in ('p_a','p_b','p_h','p_j','p_t')}
    out['ab_marginal_component'] = p1['independent_ab']-p0['independent_ab']
    out['ab_excess_component'] = p1['excess_ab']-p0['excess_ab']
    np.testing.assert_allclose(out['delta_p_j'], out['ab_marginal_component']+
                              out['ab_excess_component'], atol=1e-12)
    # Symmetric two-factor identity pT = pH * P(J|H).
    h0, h1, q0, q1 = p0['p_h'], p1['p_h'], p0['p_j_h'], p1['p_j_h']
    out['triple_background_component'] = (h1-h0)*(q0+q1)/2
    out['triple_conditional_component'] = (q1-q0)*(h0+h1)/2
    valid = np.isfinite(q0) & np.isfinite(q1)
    np.testing.assert_allclose(out['delta_p_t'][valid],
        (out['triple_background_component']+out['triple_conditional_component'])[valid], atol=1e-12)
    # Log identity estimates dependence change only where all factors are positive.
    positive = np.ones_like(h0, dtype=bool)
    for m in ('p_a','p_b','p_j','ratio_ab'):
        positive &= (p0[m] > 0) & (p1[m] > 0) & np.isfinite(p0[m]) & np.isfinite(p1[m])
    for m in ('p_a','p_b','p_j','ratio_ab'):
        v = np.full_like(h0, np.nan)
        v[positive] = np.log(p1[m][positive]/p0[m][positive])
        out['log_change_'+m] = v
    np.testing.assert_allclose(out['log_change_p_j'][positive],
        (out['log_change_p_a']+out['log_change_p_b']+out['log_change_ratio_ab'])[positive], atol=1e-12)
    return out


def self_test():
    # rows: n, a, b, h, j, t, ah, bh
    c = np.array([[100, 100], [20, 10], [30, 10], [40, 0], [10, 2], [8, 0], [12, 0], [15, 0]])
    p = probabilities(c)
    np.testing.assert_allclose(p['p_j_h'][0], .2)
    np.testing.assert_allclose(p['p_j_not_h'][0], 2/60)
    assert np.isnan(p['p_j_h'][1])
    np.testing.assert_allclose(p['p_a_h'][0], 12/40)
    np.testing.assert_allclose(p['p_a_not_h'][0], 8/60)
    np.testing.assert_allclose(p['p_b_h'][0], 15/40)
    np.testing.assert_allclose(p['p_b_not_h'][0], 15/60)
    np.testing.assert_allclose(p['conditional_rr_a'][0], (12/40)/(8/60))
    assert np.isnan(p['conditional_rr_b'][1])
    c1 = c.copy(); c1[1:6,0] = [25, 35, 50, 15, 12]; c1[6:,0] = [18, 20]
    d = paired_fields(p, probabilities(c1))
    np.testing.assert_allclose(d['delta_p_j'][0], .05)
    print('PASS: conditional probabilities, zero handling, additive and log identities', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=_archive_path('analysis',''))
    ap.add_argument('--out', default=None)
    ap.add_argument('--gcm'); ap.add_argument('--scenario')
    ap.add_argument('--level', type=float)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    base = Path(args.base); out = Path(args.out) if args.out else base/'diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    lat, lon, mask = load_mask()
    la, lo = np.meshgrid(lat, lon, indexing='ij')
    weights = np.cos(np.deg2rad(la[mask]))
    regions = {'CN': np.ones(int(mask.sum()), bool)}
    regions.update({r: fn(la, lo)[mask] for r, fn in REGIONS.items()})
    wn = pd.read_csv(base/'gwl/gwl_windows.csv')
    for col, value in [('gcm',args.gcm), ('scenario',args.scenario), ('gwl_level',args.level)]:
        if value is not None:
            wn = wn[wn[col] == value]
    assert len(wn), 'no requested windows'
    summary, paired = [], []
    for gcm, gw in wn.groupby('gcm'):
        with np.load(base/'l2_out'/('thr_%s_1961_1990.npz'%gcm)) as z:
            thr = {k: z[k] for k in ('cf_pv','cf_wind')}
        assert all(np.isfinite(v[:,mask]).all() for v in thr.values())
        for scen, sw in gw.groupby('scenario'):
            cache = {}
            for row in sw.itertuples():
                key = '%s_%s_%g_%d_%d' % (gcm, scen, row.gwl_level, row.window_start, row.window_end)
                path = out/(key+'.npz')
                if path.exists():
                    with np.load(path) as z:
                        counts = z['counts']
                else:
                    counts = window_counts(base, row, mask, thr)
                    temp = out/(key+'.partial.npz')
                    np.savez_compressed(temp, counts=counts, lat=la[mask], lon=lo[mask],
                                        seasons=np.array(SEASONS))
                    temp.replace(path)
                probs = {s: probabilities(counts[k]) for k,s in enumerate(SEASONS)}
                cache[float(row.gwl_level)] = probs
                ident = dict(gcm=gcm, scenario=scen, gwl_level=row.gwl_level,
                             window_start=row.window_start, window_end=row.window_end)
                summary += region_rows(probs, regions, weights, ident)
                print('DONE', key, flush=True)
            for low, high in itertools.combinations(sorted(cache), 2):
                fields = {s: paired_fields(cache[low][s], cache[high][s]) for s in SEASONS}
                paired += region_rows(fields, regions, weights,
                    dict(gcm=gcm, scenario=scen, level_from=low, level_to=high))
    pd.DataFrame(summary).to_csv(out/'regional_probabilities.csv', index=False)
    pd.DataFrame(paired).to_csv(out/'paired_changes.csv', index=False)
    metadata = {'season_order': SEASONS, 'count_order': ['n','a','b','h','j','t','ah','bh'],
        'spatial_weight': 'cos(latitude); local metrics first, spatial mean second',
        'conditional_zero_policy': 'NaN if conditioning event absent; no pseudocount',
        'uncertainty': 'descriptive only; no significance tests',
        'pairing': 'same GCM and SSP, both levels reached; overlapping windows not independent',
        'excess_component': 'joint probability minus marginal product; not pure dependence change',
        'cache': 'NPZ belongs to this L1 version; use a fresh output directory after input regeneration'}
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('COMPLETE', len(summary), 'regional rows;',len(paired),'paired rows', flush=True)


if __name__ == '__main__':
    main()
