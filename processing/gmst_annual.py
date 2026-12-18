#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Annual, area-weighted global mean near-surface air temperature from ISIMIP3b tas.

Replaces gmst.py / gmst_fast.py. Key points:
  * Weights normalised on the 2-D (lat, lon) grid (see gwl_core.py).
  * Global grid INCLUDING ocean. Never apply a land-only or China mask here.
    The ISIMIP3b `tas` field is 2 m air temperature everywhere, i.e. GSAT-like,
    not the observational blended GMST (land 2 m air + ocean SST).
  * Only annual scalars are kept. Every file is cached, so an interrupted run
    resumes without recomputing anything.
  * Strict assertions: no masked cells, no NaN, no 1e20 fill, plausible K range.

Usage:
  python -u gmst_annual.py                       # full run, resume as needed
  python -u gmst_annual.py --only-gcm GFDL-ESM4 --limit 2
  python -u gmst_annual.py --merge-only         # rebuild CSV from cache
"""
from __future__ import annotations

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path

import argparse
import glob
import os
import sys
import time

import numpy as np
import netCDF4 as nc

from gwl_core import area_weights_flat

DATA = _archive_path('climate','')
WORK = _archive_path('analysis','gwl')
OUT = os.path.join(WORK, "gmst_annual.csv")
CACHE = os.path.join(WORK, "cache")

GCMS = ("GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL")
SCENS = ("historical", "ssp126", "ssp370", "ssp585")

T_MIN, T_MAX = 150.0, 350.0   # K, generous sanity bounds for near-surface air
DEFAULT_CHUNK = 120           # days per read; aligns with HDF5 chunk [1,360,720]


def annual_from_file(path, chunk=DEFAULT_CHUNK):
    """One NetCDF file -> (years int32, annual mean GMST float64)."""
    with nc.Dataset(path) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        nlon = len(ds.dimensions["lon"])
        w = area_weights_flat(lat, nlon)

        tvar = ds.variables["time"]
        dates = nc.num2date(tvar[:], tvar.units, tvar.calendar)
        years = np.array([int(d.year) for d in dates], dtype=np.int32)

        var = ds.variables["tas"]
        if var.shape[1:] != (lat.size, nlon):
            raise ValueError("unexpected tas spatial shape %s" % (var.shape,))
        n = len(tvar)
        if n != years.size:
            raise ValueError("time length mismatch")

        daily = np.empty(n, dtype=np.float64)
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            block = var[i:j, :, :]
            if np.ma.isMaskedArray(block) and np.ma.count_masked(block) > 0:
                raise ValueError("masked cells at timesteps %d:%d (weight "
                                 "renormalisation would be required)" % (i, j))
            a = np.asarray(np.ma.getdata(block), dtype=np.float64)
            if not np.isfinite(a).all():
                raise ValueError("NaN/Inf at timesteps %d:%d" % (i, j))
            lo, hi = float(a.min()), float(a.max())
            if lo < T_MIN or hi > T_MAX:
                raise ValueError("implausible tas range %.2f..%.2f K at %d:%d "
                                 "(fill value leaked?)" % (lo, hi, i, j))
            daily[i:j] = a.reshape(j - i, -1) @ w

        uy = np.unique(years)
        ann = np.array([daily[years == y].mean() for y in uy], dtype=np.float64)
        return uy.astype(np.int32), ann


def cache_path(cache_dir, gcm, scen, basename):
    stem = basename[:-3] if basename.endswith(".nc") else basename
    return os.path.join(cache_dir, "%s__%s__%s.npz" % (gcm, scen, stem))


def read_cache(path):
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path) as z:
            return z["years"], z["gmst"]
    except Exception:
        return None


def merge_cache(cache_dir, out_csv):
    rows = []
    dup = {}
    for p in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        try:
            gcm, scen = os.path.basename(p).split("__")[:2]
        except ValueError:
            print("SKIP bad cache name %s" % p, flush=True)
            continue
        res = read_cache(p)
        if res is None:
            continue
        ys, vs = res
        for y, v in zip(ys, vs):
            rows.append((gcm, scen, int(y), float(v)))
            dup.setdefault((gcm, scen, int(y)), []).append(float(v))
    if not rows:
        raise RuntimeError("no valid cache entries in %s" % cache_dir)
    collisions = {k: v for k, v in dup.items() if len(v) > 1}
    if collisions:
        spread = max(max(v) - min(v) for v in collisions.values())
        print("WARNING %d duplicated (gcm, scen, year) keys, max spread %.4f K; "
              "taking mean" % (len(collisions), spread), flush=True)

    import pandas as pd
    df = pd.DataFrame(rows, columns=["gcm", "scenario", "year", "gmst_K"])
    df = (df.groupby(["gcm", "scenario", "year"], as_index=False)["gmst_K"]
            .mean().sort_values(["gcm", "scenario", "year"]))
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False, float_format="%.6f")
    print("WROTE %s (%d rows, %d gcm/scenario groups)"
          % (out_csv, len(df), df.groupby(["gcm", "scenario"]).ngroups), flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--only-gcm", default=None)
    ap.add_argument("--only-scenario", default=None)
    ap.add_argument("--limit", type=int, default=0, help="max files to process (0=all)")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    if not args.merge_only:
        t0 = time.time()
        jobs = []
        for scen in SCENS:
            if args.only_scenario and scen != args.only_scenario:
                continue
            for gcm in GCMS:
                if args.only_gcm and gcm != args.only_gcm:
                    continue
                pat = os.path.join(args.data, scen, gcm, "*_tas_global_daily_*.nc")
                for p in sorted(glob.glob(pat)):
                    jobs.append((gcm, scen, p))
        if args.limit:
            jobs = jobs[:args.limit]
        print("JOBS %d files" % len(jobs), flush=True)

        n_ok = n_skip = n_err = 0
        for k, (gcm, scen, p) in enumerate(jobs, 1):
            cp = cache_path(args.cache, gcm, scen, os.path.basename(p))
            if read_cache(cp) is not None:
                n_skip += 1
                continue
            ts = time.time()
            try:
                ys, vs = annual_from_file(p, args.chunk)
                np.savez_compressed(cp, years=ys, gmst=vs)
                n_ok += 1
                print("OK   [%d/%d] %-16s %-10s %4d-%4d  %.1fs  %s"
                      % (k, len(jobs), gcm, scen, ys.min(), ys.max(),
                         time.time() - ts, os.path.basename(p)), flush=True)
            except Exception as e:
                n_err += 1
                print("ERR  [%d/%d] %s : %s" % (k, len(jobs), p, e), flush=True)
        print("DONE ok=%d skip=%d err=%d elapsed=%.1fs"
              % (n_ok, n_skip, n_err, time.time() - t0), flush=True)
        if n_err:
            print("NOTE %d files failed; rerun after fixing (cache makes it cheap)"
                  % n_err, flush=True)

    merge_cache(args.cache, args.out)


if __name__ == "__main__":
    main()
