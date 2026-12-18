#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L3 compound low-output risk at each GWL window.

Two layers:
  wind-solar  PV and wind are simultaneously below their own season-aware P10
  water-wind-solar  the same days additionally fall in a month with SPEI-3 < -1

The dependence ratio P(A and B) / (P(A) P(B)) is reported: >1 means the two
energies fail together more often than independence would predict. That is the
quantity that matters for grid reliability and is the core difference from
single-energy risk metrics.

Usage:
  python l3_compound_gwl.py --windows gwl/gwl_windows.csv --cf-dir l1_out/cf \
      --thr-dir l2_out --spei-dir l1_out/spei --out l3_out/l3_compound.csv
"""
from __future__ import annotations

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

from l2_risk_gwl import cal_index, open_cf, load_mask, REGIONS, window_slice

HYDRO_DROUGHT = -1.0


def spei_daily(spei_path, t0, t1):
    """Monthly SPEI broadcast onto the daily timestamps of a CF window."""
    with xr.open_dataset(spei_path) as ds:
        s = ds.spei3.sel(time=slice("%d-01-01" % t0, "%d-12-31" % t1))
        if s.time.size == 0:
            return None
        # map each monthly value to every day of that month
        idx = pd.to_datetime(s.time.values).to_period("M")
        return s, idx


def daily_from_month(spei_da, daily_times):
    """(nday, lat, lon) SPEI by repeating the month value for its days."""
    t = pd.DatetimeIndex(daily_times)
    keys = t.year * 100 + t.month
    mon_keys = np.array([d.year * 100 + d.month for d in pd.to_datetime(spei_da.time.values)])
    vals = spei_da.values
    out = np.full((t.size,) + vals.shape[1:], np.nan, dtype="float32")
    for k in np.unique(keys):
        j = np.flatnonzero(mon_keys == k)
        if not j.size:
            continue
        out[keys == k] = vals[j[0]]
    return out


def longest_run(flag):
    best = cur = 0
    for v in flag:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best)


def metrics_one(cf, thr, mask, mlat, mlon, spei_path,
                gcm, scen, level, ws, we):
    win = window_slice(cf, gcm, scen, level, ws, we)
    if win is None:
        return []
    t = pd.DatetimeIndex(win.time.values)
    keys = cal_index(t)
    yrs = t.year.values
    lat, lon = win.lat.values, win.lon.values

    pv = win["cf_pv"].values.astype("float32")
    wd = win["cf_wind"].values.astype("float32")
    rp = pv < thr["cf_pv"][keys]
    rw = wd < thr["cf_wind"][keys]
    joint = rp & rw

    spei = None
    if spei_path and os.path.exists(spei_path):
        with xr.open_dataset(spei_path) as ds:
            sm = ds.spei3.sel(time=slice("%d-01-01" % ws, "%d-12-31" % we))
            if sm.time.size:
                spei = daily_from_month(sm, t)
    tri = joint & (spei < HYDRO_DROUGHT) if spei is not None else np.zeros_like(joint)

    regions = {"CN": mask}
    for name, fn in REGIONS.items():
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        regions[name] = fn(la, lo) & mask

    rows = []
    for yr in sorted(set(yrs.tolist())):
        sel = yrs == yr
        for rname, rmask in regions.items():
            if not rmask.any():
                continue
            a = rp[sel][:, rmask]
            b = rw[sel][:, rmask]
            j = joint[sel][:, rmask]
            h = tri[sel][:, rmask]
            pa, pb, pj = float(a.mean()), float(b.mean()), float(j.mean())
            flag = j.mean(axis=1) > 0.5
            hflag = h.mean(axis=1) > 0.5
            rows.append({
                "gcm": gcm, "scenario": scen, "gwl_level": level,
                "window_start": ws, "window_end": we, "year": int(yr),
                "region": rname, "n_days": int(sel.sum()), "n_cells": int(rmask.sum()),
                "freq_pv": pa, "freq_wind": pb,
                "freq_joint": pj,
                "freq_joint_independent": pa * pb,
                "dependence_ratio": pj / (pa * pb) if pa * pb > 1e-9 else np.nan,
                "max_streak_joint": longest_run(flag),
                "freq_triple": float(h.mean()),
                "max_streak_triple": longest_run(hflag),
                "has_spei": spei is not None,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=_archive_path('analysis','gwl/gwl_windows.csv'))
    ap.add_argument("--cf-dir", default=_archive_path('analysis','l1_out/cf'))
    ap.add_argument("--thr-dir", default=_archive_path('analysis','l2_out'))
    ap.add_argument("--spei-dir", default=_archive_path('analysis','l1_out/spei'))
    ap.add_argument("--ref0", type=int, default=1961)
    ap.add_argument("--ref1", type=int, default=1990)
    ap.add_argument("--only-gcm", default=None)
    ap.add_argument("--out", default=None,
                    help="output CSV; defaults to l3_compound_<GCM>.csv when "
                         "--only-gcm is set, so parallel workers do not clash")
    args = ap.parse_args()
    tag = ("_" + args.only_gcm) if args.only_gcm else ""
    out = args.out or (_archive_path('analysis','l3_out/l3_compound%s.csv') % tag)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    mlat, mlon, mask = load_mask()
    wn = pd.read_csv(args.windows)
    if args.only_gcm:
        wn = wn[wn.gcm == args.only_gcm]

    rows = []
    for gcm, g in wn.groupby("gcm", sort=True):
        tp = os.path.join(args.thr_dir, "thr_%s_%d_%d.npz" % (gcm, args.ref0, args.ref1))
        if not os.path.exists(tp):
            print("MISS threshold %s" % tp, flush=True)
            continue
        thr = np.load(tp)
        for scen, gs in g.groupby("scenario", sort=True):
            cf, _ = open_cf(args.cf_dir, gcm, scen)
            if cf is None:
                print("MISS cf %s/%s" % (gcm, scen), flush=True)
                continue
            ws, we = int(gs.window_start.min()), int(gs.window_end.max())
            sp = os.path.join(args.spei_dir, "spei3_%s_%s_%d_%d.nc" % (gcm, scen, ws, we))
            for _, r in gs.iterrows():
                rows.extend(metrics_one(cf, thr, mask, mlat, mlon, sp,
                                        gcm, scen, float(r.gwl_level),
                                        int(r.window_start), int(r.window_end)))
            cf.close()
            print("  done %s/%s  spei=%s" % (gcm, scen, os.path.exists(sp)), flush=True)

    if not rows:
        print("no compound metrics produced", flush=True)
        return
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print("WROTE %s (%d rows)" % (out, len(df)), flush=True)
    cn = df[df.region == "CN"]
    print("\n=== national compound risk by GWL ===")
    print(cn.groupby("gwl_level")[["freq_joint", "freq_joint_independent",
                                   "dependence_ratio", "freq_triple"]]
          .median().to_string())


if __name__ == "__main__":
    main()
