#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L1 hydro: SPEI-3 with a genuinely concatenated series, window-aligned output.

Why this exists next to l1_hydro.py
-----------------------------------
l1_hydro.py standardises SPEI over whatever year span it is handed, so the
result depends on the span. That breaks the GWL design in two ways:

  * the 3-month water deficit D3 cannot be computed independently inside each
    20-year window: its first two months would be NaN and the rolling sum
    would restart at every window edge;
  * if each window were standardised against itself, "drought" would be
    relative to the window and warming levels would not be comparable.

This script therefore does what the analysis actually needs:

  stage A (once per GCM)   historical 1960-1990 -> monthly P, PET -> D3
                           -> store the 12 x m x ncell baseline sample table
  stage B (per GCM, SSP)   historical+SSP concatenated across the 2014/2015
                           seam over [min(window)-1, max(window)] -> D3
                           -> standardise each month against stage A samples

Output: one NetCDF per (GCM, SSP) holding spei3 for the months needed by the
windows, plus D3/P/PET for auditing.

Usage:
  python l1_hydro_gwl.py --windows gwl/gwl_windows.csv --mode ref  --gcm GFDL-ESM4
  python l1_hydro_gwl.py --windows gwl/gwl_windows.csv --mode win  --gcm GFDL-ESM4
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
import xarray as xr
from scipy.stats import norm

from l1_hydro import pet_daily_3d, empirical_spei

DATA = _archive_path('climate','')
LAT_SLICE = slice(55.0, 15.0)
LON_SLICE = slice(72.0, 136.0)
SEAM = 2014                 # historical ends 2014, SSP starts 2015
VARS = ("pr", "tas", "tasmax", "tasmin")
SLICE_RE = re.compile(r"_(\d{4})_(\d{4})\.nc$")


def blocks(gcm, scen, y0, y1):
    """Year blocks available for one variable, restricted to [y0, y1].

    A GWL window can straddle the 2014/2015 seam (e.g. IPSL ssp585 starts in
    2009). Both directories must therefore be scanned: years <= 2014 come
    from historical, years >= 2015 from the scenario. Scanning only the SSP
    directory silently drops the historical part of the window.
    """
    subs = ["historical"] if scen == "historical" else ["historical", scen]
    out = []
    for sub in subs:
        lo, hi = (y0, min(y1, SEAM)) if sub == "historical" else (max(y0, SEAM + 1), y1)
        if lo > hi:
            continue
        pat = os.path.join(DATA, sub, gcm, "*_pr_global_daily_*.nc")
        for p in sorted(glob.glob(pat)):
            m = SLICE_RE.search(p)
            if not m:
                continue
            a, b = int(m.group(1)), int(m.group(2))
            if b < lo or a > hi:
                continue
            out.append((max(a, lo), min(b, hi)))
    return sorted(set(out))


def read_var(gcm, scen, var, t0, t1):
    """Read one variable for [t0, t1] (inclusive years) as a loaded DataArray."""
    d = os.path.join(DATA, scen, gcm)
    parts = []
    for p in sorted(glob.glob(os.path.join(d, "*_%s_global_daily_*.nc" % var))):
        m = SLICE_RE.search(p)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if b < t0 or a > t1:
            continue
        with xr.open_dataset(p) as ds:
            sub = ds[var].sel(lat=LAT_SLICE, lon=LON_SLICE,
                              time=slice("%d-01-01" % t0, "%d-12-31" % t1))
            if sub.time.size:
                parts.append(sub.load())
    if not parts:
        return None
    return xr.concat(parts, dim="time").sortby("time")


def monthly_pet_p(gcm, scen, y0, y1):
    """Monthly P and PET (mm/month) over [y0, y1], block by block to cap RAM."""
    out = []
    for (a, b) in blocks(gcm, scen, y0, y1):
        src = "historical" if b <= SEAM else scen
        t0 = a if src == "historical" else max(a, SEAM + 1)
        ds_ = [read_var(gcm, src, v, t0, b) for v in VARS]
        if any(x is None for x in ds_):
            continue
        pr, tas, tmax, tmin = ds_
        common = pr.time.values
        for x in (tas, tmax, tmin):
            common = np.intersect1d(common, x.time.values)
        pr, tas, tmax, tmin = [x.sel(time=common) for x in (pr, tas, tmax, tmin)]
        doy = pr.time.dt.dayofyear.values
        pet = pet_daily_3d(tas.values, tmax.values, tmin.values,
                           pr.lat.values, doy)
        p_mm = pr.values * 86400.0
        ds = xr.Dataset({"P": (("time", "lat", "lon"), p_mm.astype("float32")),
                         "PET": (("time", "lat", "lon"), pet.astype("float32"))},
                        coords={"time": common, "lat": pr.lat.values,
                                "lon": pr.lon.values})
        out.append(ds.resample(time="1MS").sum())
        print("    block %d-%d (%s) -> %d months" % (t0, b, src, out[-1].time.size),
              flush=True)
    if not out:
        return None
    mon = xr.concat(out, dim="time").sortby("time")
    # drop duplicated months at block seams, keeping the first occurrence
    _, idx = np.unique(mon.time.values, return_index=True)
    return mon.isel(time=np.sort(idx))


def d3_of(mon):
    d3 = (mon["P"] - mon["PET"]).rolling(time=3, min_periods=3).sum()
    return d3


def stage_ref(gcm, ref0, ref1, out_dir):
    """Baseline sample table: per calendar month, the m baseline D3 fields."""
    y0 = ref0 - 1                      # D3 needs one month of lead-in
    mon = monthly_pet_p(gcm, "historical", y0, ref1)
    if mon is None:
        raise RuntimeError("no monthly data for %s baseline" % gcm)
    d3 = d3_of(mon)
    sel = (d3.time.dt.year >= ref0) & (d3.time.dt.year <= ref1)
    d3 = d3.isel(time=np.flatnonzero(sel.values))
    months = d3.time.dt.month.values
    nlat, nlon = d3.shape[1], d3.shape[2]
    Dv = d3.values.reshape(d3.time.size, -1)
    store = {}
    for m in range(1, 13):
        sub = Dv[months == m]
        if sub.shape[0] >= 10:
            store["m%02d" % m] = sub.astype("float32")
    path = os.path.join(out_dir, "spei_ref_%s_%d_%d.npz" % (gcm, ref0, ref1))
    np.savez_compressed(path, nlat=nlat, nlon=nlon, **store)
    print("  ref table %s  months=%s  samples=%s"
          % (path, len(store), {k: v.shape[0] for k, v in list(store.items())[:3]}),
          flush=True)
    return path


def stage_win(gcm, scen, ws, we, ref_path, out_nc):
    """SPEI-3 over [ws-1, we] on the concatenated historical+SSP series."""
    mon = monthly_pet_p(gcm, scen, ws - 1, we)
    if mon is None:
        raise RuntimeError("no monthly data for %s/%s" % (gcm, scen))
    d3 = d3_of(mon)
    ref = np.load(ref_path)
    nlat, nlon = int(ref["nlat"]), int(ref["nlon"])
    months = d3.time.dt.month.values
    Dv = d3.values.reshape(d3.time.size, -1)
    out = np.full(Dv.shape, np.nan, dtype="float32")
    for m in range(1, 13):
        sel = months == m
        key = "m%02d" % m
        if key not in ref or not sel.any():
            continue
        out[sel] = empirical_spei(Dv[sel], ref[key])
    ds = xr.Dataset(
        {"spei3": (("time", "lat", "lon"), out.reshape(-1, nlat, nlon))},
        coords={"time": d3.time.values, "lat": mon.lat.values, "lon": mon.lon.values})
    ds.spei3.attrs = {"long_name": "SPEI-3 (Gringorten, baseline-standardised)",
                      "note": "negative = water deficit = higher hydro risk",
                      "baseline": os.path.basename(ref_path)}
    ds.to_netcdf(out_nc, encoding={"spei3": {"zlib": True, "complevel": 3}})
    print("  wrote %s  time=%s..%s" % (out_nc, str(d3.time.values[0])[:7],
                                       str(d3.time.values[-1])[:7]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=_archive_path('analysis','gwl/gwl_windows.csv'))
    ap.add_argument("--out-dir", default=_archive_path('analysis','l1_out/spei'))
    ap.add_argument("--mode", choices=["ref", "win", "both"], default="both")
    ap.add_argument("--gcm", default=None)
    ap.add_argument("--ref0", type=int, default=1961)
    ap.add_argument("--ref1", type=int, default=1990)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import pandas as pd
    wn = pd.read_csv(args.windows)
    gcms = [args.gcm] if args.gcm else sorted(wn.gcm.unique())
    for gcm in gcms:
        g = wn[wn.gcm == gcm]
        if g.empty:
            continue
        ref_path = os.path.join(
            args.out_dir, "spei_ref_%s_%d_%d.npz" % (gcm, args.ref0, args.ref1))
        if args.mode in ("ref", "both") and not os.path.exists(ref_path):
            print("=== REF %s %d-%d" % (gcm, args.ref0, args.ref1), flush=True)
            stage_ref(gcm, args.ref0, args.ref1, args.out_dir)
        if args.mode in ("win", "both"):
            for scen, gs in g.groupby("scenario", sort=True):
                ws, we = int(gs.window_start.min()), int(gs.window_end.max())
                out_nc = os.path.join(
                    args.out_dir, "spei3_%s_%s_%d_%d.nc" % (gcm, scen, ws, we))
                if os.path.exists(out_nc) and os.path.getsize(out_nc) > 0:
                    print("  SKIP %s" % out_nc, flush=True)
                    continue
                # GWL windows ending before the scenario seam are identical:
                # all three SSPs run the same historical climate, so a link is
                # exact. Once the window enters an SSP (we >= 2015), the same
                # [ws, we] under two SSPs represents DIFFERENT trajectories;
                # linking there silently substitutes one scenario's drought
                # history for another's (caught 2026-11-18: UKESM ssp126/ssp370
                # 1991-2070 were the same inode with identical 2050 values).
                if we <= SEAM:
                    pat = os.path.join(args.out_dir, "spei3_%s_*_%d_%d.nc" % (gcm, ws, we))
                    prior = [p for p in glob.glob(pat) if p != out_nc]
                    if prior:
                        os.link(prior[0], out_nc)
                        print("  LINK %s <- %s" % (os.path.basename(out_nc),
                                                   os.path.basename(prior[0])), flush=True)
                        continue
                print("=== WIN %s %s %d-%d" % (gcm, scen, ws, we), flush=True)
                stage_win(gcm, scen, ws, we, ref_path, out_nc)


if __name__ == "__main__":
    main()
