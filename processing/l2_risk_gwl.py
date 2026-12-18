#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L2 single-energy resource risk, aligned to the GWL window table.

Design decisions that matter for comparability:

1. Thresholds are computed once per GCM from the historical run and reused by
   every scenario and every warming level. If each window carried its own
   threshold, "risk" would be relative to itself and cross-level comparison
   would be meaningless.

2. The threshold keeps the seasonal cycle: P10 is taken per day-of-year over a
   +/-7 day window and the baseline years (366 thresholds per grid cell). A
   single annual P10 would instead select the ~36 worst days of the year,
   which is a seasonal-climatology artefact, not an low-output extreme.

3. Baseline period is a parameter. ISIMIP3b only provides rsds/sfcwind/ps/huss
   from 1941 onwards, so 1850-1900 is impossible for capacity factors even
   though it is available for tas (and is what the GWL detection uses).

Metrics per (GCM, scenario, GWL level, year, region, energy):
  risk_days      days with CF below the DOY threshold
  risk_freq      risk_days / valid days
  risk_intensity mean (threshold - CF) over risk days, in CF units
  max_streak     longest run of consecutive risk days
  mean_cf        annual mean CF over the region
  deficit_energy sum (threshold - CF) over risk days, i.e. lost output

Usage:
  python l2_risk_gwl.py --windows gwl/gwl_windows.csv --cf-dir l1_out/cf \
      --ref0 1961 --ref1 1990 --out-dir l2_out
"""
from __future__ import annotations

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

MASK_FILE = _archive_path('analysis','china_mask.npz')
HALF_WIN = 7          # +/-7 days -> 15-day window for the DOY percentile

REGIONS = {
    "NW":  lambda la, lo: (lo < 106) & (la >= 35),
    "NC":  lambda la, lo: (lo >= 106) & (lo < 120) & (la >= 35),
    "NE":  lambda la, lo: (lo >= 120) & (la >= 40),
    "SW":  lambda la, lo: (lo < 106) & (la < 35),
    "CC":  lambda la, lo: (lo >= 106) & (lo < 120) & (la >= 25) & (la < 35),
    "EC":  lambda la, lo: (lo >= 120) & (la >= 25) & (la < 40),
    "SC":  lambda la, lo: (la < 25),
}


def load_mask():
    d = np.load(MASK_FILE)
    return d["lat"], d["lon"], d["mask"].astype(bool)


def open_cf(cf_dir, gcm, scen):
    """Open every L1 segment one (GCM, SSP) may need, historical included.

    A GWL window is not confined to the scenario run. At 0.5 K it lies wholly
    inside `historical` (GFDL 1991-2010, IPSL 1960-1979, ...); at 1.0-1.5 K it
    straddles the 2014/2015 seam (UKESM 2014-2033). Globbing only
    `<gcm>_<scen>_*.nc` therefore yields an EMPTY selection for the low levels,
    and the caller would drop them without raising anything. The historical
    segments are hence always concatenated in front.
    """
    hist = sorted(glob.glob(os.path.join(cf_dir, "%s_historical_*.nc" % gcm)))
    if scen == "historical":
        files = hist
    else:
        files = hist + sorted(glob.glob(os.path.join(cf_dir, "%s_%s_*.nc" % (gcm, scen))))
    if not files:
        return None, []
    # lazy: only the requested window is ever materialised by the callers
    dss = [xr.open_dataset(p, chunks={"time": 366}) for p in files]
    ds = xr.concat(dss, dim="time", coords="minimal", compat="override",
                   join="override").sortby("time")
    # a scenario slice may repeat the seam year; keep the first occurrence
    # (historical) so the daily axis stays unique
    t = pd.to_datetime(ds.time.values)
    if not t.is_unique:
        _, idx = np.unique(t.values, return_index=True)
        ds = ds.isel(time=np.sort(idx))
    return ds, files


def window_slice(ds, gcm, scen, level, ws, we):
    """Select one GWL window, and say so loudly when the series cannot cover it.

    Silent truncation is the failure mode that matters here: a partially
    covered window would still yield rows, just averaged over the wrong years.
    """
    win = ds.sel(time=slice("%d-01-01" % ws, "%d-12-31" % we))
    n_expect = (pd.Timestamp("%d-12-31" % we) - pd.Timestamp("%d-01-01" % ws)).days + 1
    if win.time.size == 0:
        print("  EMPTY WINDOW %s/%s %gK %d-%d | series %s..%s"
              % (gcm, scen, level, ws, we, str(ds.time.values[0])[:10],
                 str(ds.time.values[-1])[:10]), flush=True)
        return None
    if win.time.size < n_expect - 3:
        print("  SHORT WINDOW %s/%s %gK %d-%d: %d of %d days"
              % (gcm, scen, level, ws, we, win.time.size, n_expect), flush=True)
    return win


def cal_index(dates):
    """Calendar index 0..364 that ignores leap days.

    dayofyear is NOT usable here: 1 March is doy 61 in a leap year and 60 in a
    normal year, so a doy-indexed threshold table shifts by one day after
    February whenever the baseline mixes leap and non-leap years. Mapping
    29 Feb onto 28 Feb keeps the same physical day in the same bin.
    """
    d = pd.DatetimeIndex(dates)
    mo, dy = d.month.values, d.day.values
    dy = np.where((mo == 2) & (dy == 29), 28, dy)
    cum = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
    return cum[mo - 1] + dy - 1


def doy_threshold(cf, ref0, ref1, q=10.0):
    """(365, lat, lon) P10 of CF per calendar day over the baseline period."""
    ref = cf.sel(time=slice("%d-01-01" % ref0, "%d-12-31" % ref1))
    if ref.time.size == 0:
        raise ValueError("baseline %d-%d empty for this variable" % (ref0, ref1))
    vals = ref.values.astype("float32")
    keys = cal_index(ref.time.values)
    thr = np.full((365,) + vals.shape[1:], np.nan, dtype="float32")
    for k in range(365):
        days = {(k + delta) % 365 for delta in range(-HALF_WIN, HALF_WIN + 1)}
        sel = np.isin(keys, list(days))
        if not sel.any():
            continue
        thr[k] = np.nanpercentile(vals[sel], q, axis=0)
    if np.isnan(thr).all():
        raise ValueError("threshold table all NaN")
    return thr


def region_mask(mask, mlat, mlon, lat, lon, fn):
    """Boolean mask restricted to a region, resampled onto the CF grid."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    sel = fn(la, lo) & mask
    return sel


def window_metrics(cf, thr, mask, mlat, mlon, gcm, scen, level,
                   var_name, ws, we):
    # cf is an xarray Dataset (open_mfdataset result), not a DataArray.
    da = cf[var_name] if hasattr(cf, "data_vars") else cf
    win = window_slice(da, gcm, scen, level, ws, we)
    if win is None:
        return []
    vals = win.values.astype("float32")
    times = pd.to_datetime(win.time.values)
    keys = cal_index(times)
    yrs = times.year.values
    lat = win.lat.values
    lon = win.lon.values

    regions = {"CN": mask}
    for name, fn in REGIONS.items():
        regions[name] = region_mask(mask, mlat, mlon, lat, lon, fn)

    rows = []
    for yr in sorted(set(yrs.tolist())):
        sel = yrs == yr
        t = vals[sel]                       # (nday, lat, lon)
        th = thr[keys[sel]]                 # (nday, lat, lon), season-aware
        risk = t < th
        deficit = np.where(risk, th - t, 0.0).astype("float32")
        nday = int(sel.sum())
        for rname, rmask in regions.items():
            if not rmask.any():
                continue
            sub_risk = risk[:, rmask]       # (nday, ncells)
            ncell = rmask.sum()
            rdays = sub_risk.sum(axis=1)    # (nday,)
            freq_cell = sub_risk.mean(axis=1)
            cf_cell = t[:, rmask]
            # longest run of days where >50% of the region is in deficit
            flag = freq_cell > 0.5
            streak = best = 0
            for v in flag:
                streak = streak + 1 if v else 0
                best = max(best, streak)
            rows.append({
                "gcm": gcm, "scenario": scen, "gwl_level": level,
                "window_start": ws, "window_end": we,
                "year": int(yr), "region": rname, "energy": var_name,
                "n_days": nday,
                "risk_day_mean": float(rdays.mean()),
                "risk_freq": float(sub_risk.mean()),
                "risk_area_frac": float((sub_risk.any(axis=0)).mean()),
                "risk_intensity": float(deficit[:, rmask].sum() / max(rdays.sum(), 1e-9)),
                "deficit_energy": float(deficit[:, rmask].mean()),
                "max_streak": int(best),
                "mean_cf": float(np.nanmean(cf_cell)),
                "p10_ref": float(np.nanmean(thr[:, rmask])),
                "n_cells": int(ncell),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=_archive_path('analysis','gwl/gwl_windows.csv'))
    ap.add_argument("--cf-dir", default=_archive_path('analysis','l1_out/cf'))
    ap.add_argument("--out-dir", default=_archive_path('analysis','l2_out'))
    ap.add_argument("--ref0", type=int, default=1961)
    ap.add_argument("--ref1", type=int, default=1990)
    ap.add_argument("--energies", default="cf_pv,cf_wind")
    ap.add_argument("--only-gcm", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    mlat, mlon, mask = load_mask()
    wn = pd.read_csv(args.windows)
    if args.only_gcm:
        wn = wn[wn.gcm == args.only_gcm]
    energies = [e.strip() for e in args.energies.split(",") if e.strip()]

    all_rows = []
    for gcm, g in wn.groupby("gcm", sort=True):
        hist, files = open_cf(args.cf_dir, gcm, "historical")
        if hist is None:
            print("MISS historical CF for %s" % gcm, flush=True)
            continue
        print("=== %s | baseline %d-%d | %d files" % (gcm, args.ref0, args.ref1, len(files)),
              flush=True)
        thr_path = os.path.join(args.out_dir, "thr_%s_%d_%d.npz" % (gcm, args.ref0, args.ref1))
        thrset = {}
        for var in energies:
            if var not in hist:
                print("  skip %s (absent in L1 output)" % var, flush=True)
                continue
            if os.path.exists(thr_path):
                thrset[var] = np.load(thr_path)[var]
            else:
                thr = doy_threshold(hist[var], args.ref0, args.ref1)
                thrset[var] = thr
                print("  thr %-8s median=%.4f  p05=%.4f  p95=%.4f"
                      % (var, np.nanmedian(thr), np.nanpercentile(thr, 5),
                         np.nanpercentile(thr, 95)), flush=True)
        if not os.path.exists(thr_path) and thrset:
            np.savez_compressed(thr_path, **thrset)
            print("  saved %s" % thr_path, flush=True)
        hist.close()

        for scen, gs in g.groupby("scenario", sort=True):
            cf, files = open_cf(args.cf_dir, gcm, scen)
            if cf is None:
                print("  MISS %s/%s" % (gcm, scen), flush=True)
                continue
            for _, r in gs.iterrows():
                for var, thr in thrset.items():
                    rows = window_metrics(cf, thr, mask, mlat, mlon, gcm, scen,
                                          float(r.gwl_level), var,
                                          int(r.window_start), int(r.window_end))
                    all_rows.extend(rows)
            cf.close()
            print("  done %s/%s" % (gcm, scen), flush=True)

    if not all_rows:
        print("no metrics produced", flush=True)
        return
    df = pd.DataFrame(all_rows)
    # One file per worker: five GCMs are computed in parallel and a shared
    # filename would let the last finisher silently overwrite the others.
    tag = ("_" + args.only_gcm) if args.only_gcm else ""
    out = os.path.join(args.out_dir, "l2_risk_annual_ref%d_%d%s.csv"
                       % (args.ref0, args.ref1, tag))
    df.to_csv(out, index=False)
    print("WROTE %s (%d rows)" % (out, len(df)), flush=True)

    cn = df[df.region == "CN"]
    piv = (cn.groupby(["energy", "gwl_level"])["risk_freq"]
             .agg(["count", "median"]).reset_index())
    print("\n=== national median risk_freq by GWL ===")
    print(piv.to_string(index=False))


if __name__ == "__main__":
    main()
