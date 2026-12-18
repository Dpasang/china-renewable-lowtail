#!/usr/bin/env python
"""Grid-consistent hydropower potential from GDAT dams and H08 monthly discharge.

Defensible design decisions (each one is a stated assumption, not a hidden one):

1. Head: gross head = GDAT dam height, net head = 0.85 x height (tailwater,
   intake and penstock losses). Dams without a recorded height are given the
   median height of the retained set and flagged.
2. Capacity: GDAT installed capacity summed per 0.5 deg cell. Several dams can
   share a cell, but the cell carries one upstream-integrated discharge, so
   summing capacity without duplicating flow is the consistent choice.
   Unbuilt Yarlung Tsangpo bend projects are excluded by name.
3. Power: P = eta * rho * g * Q * H_net, capped at installed capacity.
   eta = 0.85 (turbine 0.90 x generator 0.98 x auxiliaries 0.96).
4. Only RELATIVE change is defensible. Absolute generation is biased high or
   low because H08 discharge is the cell's upstream-integrated flow, not the
   diversion flow of an individual plant.
5. Present-day capacity is applied to every period. Re-optimising design per
   warming window would confound climate impact with re-design.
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
RHO_G = 1000.0 * 9.81
ETA = 0.85
NET_HEAD_FACTOR = 0.85
EXCLUDE_DAMS = ('Daduqia', 'Motuo')


def build_dams(base, verbose=True):
    import geopandas as gpd
    shp = os.path.join(base, 'dams/gdat/GDAT_data_v1/data/GDAT_v1_dams.shp')
    g = gpd.read_file(shp)
    for c in ('Height', 'Capac', 'Year_Fin'):
        g[c] = pd.to_numeric(g[c], errors='coerce')
    g = g[~g.Dam_Name.isin(EXCLUDE_DAMS)]
    g = g[(g.P_Hydro == 1) | (g.Capac > 0)].copy()

    m = np.load(os.path.join(base, 'china_mask.npz'))
    lat, lon, mask = m['lat'], m['lon'], m['mask'].astype(bool)
    xi = np.abs(lon[None, :] - g.Long.values[:, None]).argmin(1)
    yi = np.abs(lat[None, :] - g.Lat.values[:, None]).argmin(1)
    keep = mask[yi, xi]
    g = g[keep].copy()
    g['iy'], g['ix'] = yi[keep], xi[keep]

    h_med = float(g.Height.median())
    g['H_net'] = g.Height.fillna(h_med) * NET_HEAD_FACTOR
    g['height_imputed'] = g.Height.isna()

    # One row per DAM, not per cell. Cascade plants on the same river are in
    # series: the same water is reused stage by stage, each with its own head.
    # Summing capacity per cell and applying the cell discharge once would
    # suppress generation by the number of stages (measured CF drops to ~0.07
    # against ~0.4 for China), so each dam keeps its own head and capacity.
    dams = pd.DataFrame(dict(
        iy=yi[keep].astype(int), ix=xi[keep].astype(int),
        name=g.Dam_Name.values, cap_mw=g.Capac.values,
        head_m=g.H_net.values, height_imputed=g.Height.isna().values,
        lat=g.Lat.values, lon=g.Long.values,
        basin=g.Main_basin.values))
    dams = dams.sort_values(['iy', 'ix']).reset_index(drop=True)
    if verbose:
        print('dams retained %d, cells %d, installed %.1f GW (missing capacity %d)'
              % (len(dams), dams.groupby(['iy', 'ix']).ngroups,
                 dams.cap_mw.sum() / 1000, int(dams.cap_mw.isna().sum())), flush=True)
    return dams


def open_parts(base, gcm, scenario, lat, lon):
    """Open H08 monthly discharge, cropped to the China sub-grid.

    The crop is mandatory: every downstream index (iy, ix) refers to the 80x128
    China box, while the raw H08 files are 360x720 global. Passing cell indices
    into the global grid silently samples Antarctica, which is why this is
    asserted rather than left to the caller.

    lat must be passed in the same order as the mask array so that returned
    fields keep that order; xarray.sel with a list preserves the given order.
    """
    w = os.path.join(base, 'water')
    g = gcm.lower()
    hist = os.path.join(w, 'h08_%s_w5e5_historical_1850soc_default_dis_global_monthly_1850_2014.nc' % g)
    fut = os.path.join(w, 'h08_%s_w5e5_%s_1850soc_default_dis_global_monthly_2015_2100.nc' % (g, scenario))
    assert os.path.exists(hist), hist
    parts = [xr.open_dataset(hist)]
    if os.path.exists(fut):
        parts.append(xr.open_dataset(fut))
    parts = [p.sel(lat=lat, lon=lon) for p in parts]
    nlat, nlon = parts[0].sizes['lat'], parts[0].sizes['lon']
    assert (nlat, nlon) == (len(lat), len(lon)), ('crop failed', nlat, nlon, len(lat), len(lon))
    return parts


def period_series(parts, y0, y1, iy, ix):
    """Return monthly discharge (T, n_dams) and a DatetimeIndex for [y0, y1]."""
    chunks, times = [], []
    for p in parts:
        v = p.dis.sel(time=slice('%d-01-01' % y0, '%d-12-31' % y1))
        if v.time.size == 0:
            continue
        assert iy.max() < v.sizes['lat'] and ix.max() < v.sizes['lon'], \
            ('cell index outside grid: iy_max=%d nlat=%d ix_max=%d nlon=%d'
             % (iy.max(), v.sizes['lat'], ix.max(), v.sizes['lon']))
        q = v.values[:, iy, ix].astype(float)
        chunks.append(q)
        times.append(pd.DatetimeIndex(v.time.values))
    if not chunks:
        return None, None
    q = np.concatenate(chunks, axis=0)
    t = pd.DatetimeIndex(np.concatenate([t.values for t in times]))
    order = np.argsort(t.values)
    return q[order], t[order]


def power_matrix(q, cap_mw, head_m):
    """Monthly mean power (MW), shape (T, n_units)."""
    p = ETA * RHO_G * q * head_m[None, :] / 1e6
    p = np.where(np.isfinite(p), p, 0.0)
    p = np.minimum(p, cap_mw[None, :])
    return p


def potential_flow(q, head_m):
    """Head-weighted discharge sum (m3/s x m).

    With fixed head and efficiency, potential generation is proportional to this
    quantity, so its relative change equals the relative change of potential
    generation. Being free of any installed-capacity assumption, it avoids the
    bias that appears when GDAT capacities are paired with cell-scale discharge
    (H08 gives Loess Plateau / upper Yangtze cells roughly half the observed
    flow at the dam axis, which depresses the implied capacity factor).
    """
    q = np.where(np.isfinite(q), q, 0.0)
    return float((q * head_m[None, :]).sum())


def annual_energy(p, times, days=30.4375):
    """Annual generation (TWh) summed over units, one value per calendar year."""
    e = p * days * 24.0 / 1e6            # MW*h -> TWh per month per unit
    df = pd.DataFrame(e.sum(axis=1), index=times, columns=['twh'])
    return df.groupby(df.index.year).twh.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--gcm', default='GFDL-ESM4')
    ap.add_argument('--ref0', type=int, default=1961)
    ap.add_argument('--ref1', type=int, default=1990)
    ap.add_argument('--out', default=None)
    ap.add_argument('--limit-windows', type=int, default=0,
                    help='for smoke tests: only first N windows per scenario')
    ap.add_argument('--bias-correct', action='store_true',
                    help='anchor each cell mean flow to the RiverATLAS main-stem '
                         'value; rescales magnitude only, not the relative trend')
    args = ap.parse_args()

    outdir = args.out or os.path.join(args.base, 'hydro_out')
    os.makedirs(outdir, exist_ok=True)

    dams = build_dams(args.base)
    mm = np.load(os.path.join(args.base, 'china_mask.npz'))
    lat_arr, lon_arr = mm['lat'], mm['lon']
    iy = dams.iy.to_numpy()
    ix = dams.ix.to_numpy()
    head = dams.head_m.to_numpy()

    anchor = None
    if args.bias_correct:
        ca = pd.read_csv(os.path.join(args.base, 'hydroatlas_out/cells_atlas.csv'))
        anchor = np.full((len(lat_arr), len(lon_arr)), np.nan)
        anchor[ca.iy.values, ca.ix.values] = ca.q_main.values
        print('bias correction on: atlas anchor available for %d cells' % int(np.isfinite(anchor).sum()),
              flush=True)

    windows = pd.read_csv(os.path.join(args.base, 'gwl/gwl_windows.csv'))
    windows = windows[windows.gcm == args.gcm]

    rows = []
    for scen, sub in windows.groupby('scenario'):
        if args.limit_windows:
            sub = sub.head(args.limit_windows)
        parts = open_parts(args.base, args.gcm, scen, lat_arr, lon_arr)
        try:
            q, t = period_series(parts, args.ref0, args.ref1, iy, ix)
            scale = None
            if anchor is not None:
                a = anchor[iy, ix]
                mr = np.nanmean(q, axis=0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    scale = np.where(np.isfinite(a) & (mr > 0.1), a / mr, 1.0)
                # a handful of cells are river-network mismatches (one gave 41x);
                # clipping keeps a single cell from dominating the national total
                clipped = int(((scale < 0.25) | (scale > 8.0)).sum())
                scale = np.clip(scale, 0.25, 8.0)
                q = q * scale
                print('  scale: median %.2f  p10 %.2f  p90 %.2f  clipped %d dams'
                      % (np.median(scale), np.percentile(scale, 10),
                         np.percentile(scale, 90), clipped), flush=True)
            cap = dams.cap_mw.to_numpy(dtype=float).copy()
            miss = ~np.isfinite(cap)
            if miss.any():
                # Dams without a capacity record get one implied by their own
                # median flow, so they contribute instead of being dropped.
                q50 = np.nanmedian(q, axis=0)
                cap[miss] = ETA * RHO_G * np.nan_to_num(q50[miss]) * head[miss] / 1e6
            tot_cap = float(cap.sum())
            e_ref = annual_energy(power_matrix(q, cap, head), t)
            e_ref_mean = float(e_ref.mean())
            # head-weighted potential, expressed per year so baseline (30 yr)
            # and windows (20 yr) are comparable
            n_ref_yr = len(np.unique(t.year))
            pi_ref = potential_flow(q, head) / n_ref_yr
            print('  %s baseline %d-%d: %.1f TWh/yr  CF %.3f  installed %.1f GW  PI %.3e'
                  % (scen, args.ref0, args.ref1, e_ref_mean,
                     e_ref_mean / (tot_cap * 8.76e-3), tot_cap / 1000, pi_ref), flush=True)
            for _, w in sub.iterrows():
                qw, tw = period_series(parts, int(w.window_start), int(w.window_end), iy, ix)
                if scale is not None:
                    qw = qw * scale
                e = annual_energy(power_matrix(qw, cap, head), tw)
                em = float(e.mean())
                pi_w = potential_flow(qw, head) / len(np.unique(tw.year))
                rows.append(dict(gcm=args.gcm, scenario=scen, gwl_level=w.gwl_level,
                                 window_start=int(w.window_start),
                                 window_end=int(w.window_end),
                                 energy_ref_twh_yr=e_ref_mean, energy_twh_yr=em,
                                 rel_change=em / e_ref_mean - 1.0,
                                 potential_index_ref=pi_ref, potential_index=pi_w,
                                 rel_change_potential=pi_w / pi_ref - 1.0,
                                 cap_gw=tot_cap / 1000,
                                 cf_ref=e_ref_mean / (tot_cap * 8.76e-3)))
                print('  %s %.1fC %d-%d: %.1f TWh/yr  rel %+.3f'
                      % (scen, w.gwl_level, w.window_start, w.window_end, em, em / e_ref_mean - 1), flush=True)
        finally:
            for p in parts:
                p.close()

    df = pd.DataFrame(rows)
    p = os.path.join(outdir, 'hydro_potential_%s.csv' % args.gcm)
    df.to_csv(p, index=False)
    dams.to_csv(os.path.join(outdir, 'dams_%s.csv' % args.gcm), index=False)
    print('SAVED', p)
    if len(df):
        print('\nmedian relative change by warming level:')
        print(df.groupby('gwl_level').rel_change.median().round(4).to_string())


if __name__ == '__main__':
    main()
