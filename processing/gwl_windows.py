#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GWL crossing years and sampling windows from a 20-year centred running mean.

Replaces gwl_crossing.py and the hard-coded gwl_windows_lit.py.

For every (GCM, SSP):
  historical (1850-2014) + one SSP (2015-2100) -> continuous annual GMST
  -> anomaly relative to that GCM's own 1850-1900 mean
  -> 20-year centred running mean, label year y = window [y-10, y+9]
  -> first label year reaching 1.5 / 2.0 / 2.5 / 3.0 / 3.5 K
  -> the SAME 20-year window is used for data extraction

Outputs (all in --out-dir):
  gwl_crossings.csv   all 15 x 5 combinations, including NOT REACHED rows
  gwl_windows.csv     reached rows only, for downstream L1/L2/L3/L4
  gwl_series.csv      annual anomaly and smoothed anomaly, for auditing
  gwl_coverage.csv    per-variable year coverage inside each window
  gwl_coverage_summary.csv
  gwl_varspan.csv     actual on-disk year span per variable, per (GCM, SSP)

Coverage is derived from NetCDF FILENAMES (nominal 10-year slices) merged
across the historical and SSP directories, so it is a first-pass screen. It
does not open the time axis; confirm any reported gap by reading the actual
file before acting on it.

Usage:
  python gwl_windows.py --gmst gmst_annual.csv --out-dir /path/to/analysis/gwl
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

from gwl_core import (GWL_LEVELS, REF_START, REF_END, LEFT, RIGHT,
                      centred_mean, first_crossing, window_for)

SCENS = ("ssp126", "ssp370", "ssp585")
FNAME_RE = re.compile(r"_([a-zA-Z]+)_global_daily_(\d{4})_(\d{4})\.nc$")
CHECK_VARS = ("rsds", "sfcwind", "ps", "pr", "tasmax", "tasmin",
              "hurs", "prsn", "huss", "rlds")


def build_series(df, gcm, scen):
    """Merge historical + SSP into one continuous annual series."""
    hist = df[(df.gcm == gcm) & (df.scenario == "historical")]
    ssp = df[(df.gcm == gcm) & (df.scenario == scen)]
    if hist.empty or ssp.empty:
        return None, "missing historical or ssp rows"

    vals = {}
    for y, v in zip(hist.year.values, hist.gmst_K.values):
        vals[int(y)] = float(v)
    conflicts = []
    for y, v in zip(ssp.year.values, ssp.gmst_K.values):
        y, v = int(y), float(v)
        if y in vals:
            conflicts.append((y, abs(vals[y] - v)))
        else:
            vals[y] = v
    years = np.array(sorted(vals), dtype=np.int64)
    gmst = np.array([vals[y] for y in years], dtype=np.float64)
    note = ""
    if conflicts:
        worst = max(d for _, d in conflicts)
        note = "%d overlap years (max diff %.3f K)" % (len(conflicts), worst)
        if worst > 0.5:
            note += " WARNING: historical/SSP seam discontinuity"
    return (years, gmst), note


def reference_mean(years, gmst):
    need = set(range(REF_START, REF_END + 1))
    have = need & set(years.tolist())
    if have != need:
        missing = sorted(need - have)
        raise ValueError("1850-1900 baseline incomplete, missing %d years "
                         "(e.g. %s)" % (len(missing), missing[:5]))
    sel = (years >= REF_START) & (years <= REF_END)
    return float(gmst[sel].mean())


def scan_var_coverage(data_root, gcm, scen):
    """{var: set(nominal years)} from filenames, historical + scenario merged.

    The GMST series used for the crossing year is historical (1850-2014) plus
    the SSP (2015-2100) concatenated. The window that straddles the seam must
    therefore be screened against BOTH directories; scanning only the SSP
    directory reports a spurious gap over 2010-2014.
    """
    cov = {}
    dirs = [os.path.join(data_root, "historical", gcm)]
    if scen != "historical":
        dirs.append(os.path.join(data_root, scen, gcm))
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.nc")):
            m = FNAME_RE.search(os.path.basename(p))
            if not m:
                continue
            var, y0, y1 = m.group(1), int(m.group(2)), int(m.group(3))
            cov.setdefault(var, set()).update(range(y0, y1 + 1))
    return cov


def var_span(data_root, gcm, scen, var):
    """(min year, max year, n nominal years) present on disk for one variable."""
    have = scan_var_coverage(data_root, gcm, scen).get(var, set())
    if not have:
        return None
    return min(have), max(have), len(have)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gmst", default=_archive_path('analysis','gwl/gmst_annual.csv'))
    ap.add_argument("--data", default=_archive_path('climate',''))
    ap.add_argument("--out-dir", default=_archive_path('analysis','gwl'))
    ap.add_argument("--min-stable-years", type=int, default=0,
                    help="0 = AR6 first crossing; N = require N+1 consecutive years")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.gmst)
    print("Loaded %d rows | %s | years %d-%d"
          % (len(df), ", ".join(sorted(df.scenario.unique())),
             df.year.min(), df.year.max()), flush=True)

    crossing_rows, series_rows, window_rows = [], [], []
    for gcm in sorted(df.gcm.unique()):
        for scen in SCENS:
            merged, note = build_series(df, gcm, scen)
            if merged is None:
                print("MISS  %-16s %-7s %s" % (gcm, scen, note), flush=True)
                continue
            years, gmst = merged
            if note:
                print("NOTE  %-16s %-7s %s" % (gcm, scen, note), flush=True)
            try:
                ref = reference_mean(years, gmst)
                cy, sm = centred_mean(years, gmst - ref)
            except ValueError as e:
                print("SKIP  %-16s %-7s %s" % (gcm, scen, e), flush=True)
                continue
            print("REF   %-16s %-7s %.4f K | smoothed %d-%d"
                  % (gcm, scen, ref, cy.min(), cy.max()), flush=True)

            sm_map = {int(y): float(v) for y, v in zip(cy, sm)}
            for y, a in zip(years, gmst - ref):
                series_rows.append({"gcm": gcm, "scenario": scen,
                                    "year": int(y), "anomaly_K": float(a),
                                    "anomaly_20yr_K": sm_map.get(int(y), np.nan)})

            for lv in GWL_LEVELS:
                hit = first_crossing(cy, sm, lv, args.min_stable_years)
                if hit is None:
                    crossing_rows.append({"gcm": gcm, "scenario": scen,
                                          "gwl_level": lv, "crossing_year": pd.NA,
                                          "smoothed_K": np.nan,
                                          "window_start": pd.NA,
                                          "window_end": pd.NA,
                                          "n_years": 0, "reached": False})
                    print("  %-16s %-7s %.1f K -> NOT REACHED"
                          % (gcm, scen, lv), flush=True)
                    continue
                ws, we = window_for(hit)
                row = {"gcm": gcm, "scenario": scen, "gwl_level": lv,
                       "crossing_year": hit, "smoothed_K": sm_map[hit],
                       "window_start": ws, "window_end": we,
                       "n_years": we - ws + 1, "reached": True}
                crossing_rows.append(row)
                window_rows.append(row)
                print("  %-16s %-7s %.1f K -> %d  window %d-%d (%d yr)"
                      % (gcm, scen, lv, hit, ws, we, we - ws + 1), flush=True)

    cr = pd.DataFrame(crossing_rows)
    sr = pd.DataFrame(series_rows)
    wn = pd.DataFrame(window_rows)
    cr.to_csv(os.path.join(args.out_dir, "gwl_crossings.csv"), index=False)
    sr.to_csv(os.path.join(args.out_dir, "gwl_series.csv"), index=False)
    wn.to_csv(os.path.join(args.out_dir, "gwl_windows.csv"), index=False)
    print("WROTE gwl_crossings.csv (%d), gwl_series.csv (%d), gwl_windows.csv (%d)"
          % (len(cr), len(sr), len(wn)), flush=True)

    # ---- coverage screen ----
    cov_rows, cov_sum = [], []
    for _, r in wn.iterrows():
        cov = scan_var_coverage(args.data, r.gcm, r.scenario)
        window_years = set(range(int(r.window_start), int(r.window_end) + 1))
        worst_var, worst_n = "", 0
        for var in CHECK_VARS:
            have = cov.get(var, set())
            missing = sorted(window_years - have)
            if not have:
                status = "VARIABLE_ABSENT"
            elif missing:
                status = "GAP"
            else:
                status = "OK"
            cov_rows.append({"gcm": r.gcm, "scenario": r.scenario,
                             "gwl_level": r.gwl_level,
                             "window_start": r.window_start,
                             "window_end": r.window_end,
                             "var": var, "status": status,
                             "n_missing": len(missing),
                             "missing_years": ",".join(map(str, missing[:12]))})
            if len(missing) > worst_n:
                worst_var, worst_n = var, len(missing)
        cov_sum.append({"gcm": r.gcm, "scenario": r.scenario,
                        "gwl_level": r.gwl_level,
                        "window_start": r.window_start,
                        "window_end": r.window_end,
                        "worst_var": worst_var,
                        "worst_n_missing": worst_n,
                        "window_ok": worst_n == 0})
    pd.DataFrame(cov_rows).to_csv(
        os.path.join(args.out_dir, "gwl_coverage.csv"), index=False)
    cs = pd.DataFrame(cov_sum)
    cs.to_csv(os.path.join(args.out_dir, "gwl_coverage_summary.csv"), index=False)

    # ---- actual on-disk span per variable, to separate real truncation from
    # ---- filename-slice artefacts ----
    span_rows = []
    for gcm in sorted(df.gcm.unique()):
        for scen in SCENS:
            for var in CHECK_VARS:
                sp = var_span(args.data, gcm, scen, var)
                span_rows.append({"gcm": gcm, "scenario": scen, "var": var,
                                  "year_min": sp[0] if sp else pd.NA,
                                  "year_max": sp[1] if sp else pd.NA,
                                  "n_years": sp[2] if sp else 0})
    pd.DataFrame(span_rows).to_csv(
        os.path.join(args.out_dir, "gwl_varspan.csv"), index=False)

    if len(cs):
        bad = cs[~cs.window_ok]
        print("COVERAGE: %d / %d windows fully covered; %d with gaps"
              % (len(cs) - len(bad), len(cs), len(bad)), flush=True)
        if len(bad):
            print(bad.to_string(index=False), flush=True)

    reached = cr[cr.reached]
    if len(reached):
        print("\n=== crossing year range by GWL ===", flush=True)
        print(reached.groupby("gwl_level")["crossing_year"]
              .agg(["count", "min", "max"]).to_string(), flush=True)


if __name__ == "__main__":
    main()
