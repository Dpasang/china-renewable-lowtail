#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L5: paired-ensemble and GCM-balanced summaries of L2/L3 regional metrics.

Why this exists
---------------
Descriptive medians computed on "all members available at each GWL" are not
like-for-like: the member set changes with warming level (14 at 1.5 C, 8 at
3.5 C), and the 3.5 C members are a subset of the high-emission scenarios.
This script reports three ensemble conventions side by side:

  A. all-available   median over every member at each GWL (descriptive only);
  B. paired delta    for each member present at BOTH endpoints, delta =
                     value(level_hi) - value(level_lo); median over those
                     deltas, with sign consistency and n reported;
  C. GCM-balanced    average members within each GCM first, then median
                     across GCMs, so models with more reaching members do not
                     dominate.

Member identity
---------------
A window ending in 2014 or earlier is on `historical`, which all three SSPs
share: its data are identical and it is one member. A window reaching past
2014 belongs to a specific SSP: under the same dates, ssp370 and ssp585 are
different trajectories and remain separate members.

Usage:
  python l5_paired.py [--l2 PATH] [--l3 PATH] [--out PATH]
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

LEVELS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
DEFAULT_LO = 1.5
DEFAULT_HI = 3.5


def member_key(df: pd.DataFrame) -> pd.Series:
    hist = df.window_end <= 2014
    return np.where(hist, df.gcm + "|historical", df.gcm + "|" + df.scenario)


def member_means(df: pd.DataFrame, value: str, region: str = "CN") -> pd.DataFrame:
    """One row per (member, GWL): mean over the 20 annual values in a window."""
    d = df[df.region == region].copy()
    d["member"] = member_key(d)
    g = (d.groupby(["member", "gcm", "gwl_level", "window_start", "window_end"])[value]
           .mean().reset_index())
    return g


def all_available(m: pd.DataFrame, value: str) -> pd.DataFrame:
    out = m.groupby("gwl_level")[value].agg(
        median="median", p05=lambda x: np.percentile(x, 5),
        p95=lambda x: np.percentile(x, 95), n="size").reset_index()
    out.insert(0, "metric", value)
    out.insert(1, "convention", "A_all_available")
    return out


def paired_delta(m: pd.DataFrame, value: str, lo: float, hi: float) -> pd.DataFrame:
    p = m[m.gwl_level.isin((lo, hi))].pivot_table(
        index=["member", "gcm"], columns="gwl_level", values=value)
    if lo not in p or hi not in p:
        return pd.DataFrame()
    p = p.dropna(subset=[lo, hi])
    if p.empty:
        return pd.DataFrame()
    d = (p[hi] - p[lo]).reset_index(name="delta")
    rows = [{
        "metric": value, "convention": "B_paired_delta",
        "gwl_level": np.nan,
        "contrast": "%.1f_minus_%.1f" % (hi, lo),
        "median": d.delta.median(),
        "p05": np.percentile(d.delta, 5), "p95": np.percentile(d.delta, 95),
        "n": len(d), "same_sign_frac": float(np.mean(np.sign(d.delta) == np.sign(d.delta.median()))),
        "lo_level": lo, "hi_level": hi,
    }]
    return pd.DataFrame(rows)


def gcm_balanced(m: pd.DataFrame, value: str) -> pd.DataFrame:
    per_gcm = m.groupby(["gcm", "gwl_level"])[value].mean().reset_index()
    out = per_gcm.groupby("gwl_level")[value].agg(
        median="median", p05=lambda x: np.percentile(x, 5),
        p95=lambda x: np.percentile(x, 95), n="size").reset_index()
    out.insert(0, "metric", value)
    out.insert(1, "convention", "C_gcm_balanced")
    return out


def read_any(path: str, pattern: str) -> pd.DataFrame:
    """Read the merged CSV when present, otherwise concatenate the workers."""
    if os.path.exists(path):
        return pd.read_csv(path)
    parts = sorted(glob.glob(pattern))
    if not parts:
        raise FileNotFoundError("%s and no files matching %s" % (path, pattern))
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", default=_archive_path('analysis','l2_out/l2_risk_annual_ref1961_1990.csv'))
    ap.add_argument("--l3", default=_archive_path('analysis','l3_out/l3_compound.csv'))
    ap.add_argument("--out", default=_archive_path('analysis','l5_out/paired_summary.csv'))
    ap.add_argument("--lo", type=float, default=DEFAULT_LO)
    ap.add_argument("--hi", type=float, default=DEFAULT_HI)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    l2 = read_any(args.l2, args.l2.replace(".csv", "_*.csv"))
    l3 = read_any(args.l3, args.l3.replace(".csv", "_*.csv"))
    frames = []
    for energy in ("cf_pv", "cf_wind"):
        frames.append(paired_for(l2, "risk_freq", energy, args.lo, args.hi))
    for value in ("freq_joint", "dependence_ratio", "freq_triple",
                  "freq_joint_independent"):
        frames.append(paired_for(l3, value, None, args.lo, args.hi))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(args.out, index=False)
    print("WROTE %s (%d rows)" % (args.out, len(out)))

    if "contrast" not in out.columns:
        out["contrast"] = np.nan
    show = out[["source", "subset", "metric", "convention", "gwl_level",
                "contrast", "median", "n", "same_sign_frac"]].copy()
    show["median"] = show["median"].map(lambda x: "%.5f" % x if pd.notna(x) else "NA")
    print(show.to_string(index=False))


def paired_for(df: pd.DataFrame, value: str, energy: str | None,
               lo: float, hi: float) -> pd.DataFrame:
    d = df if energy is None else df[df.energy == energy]
    m = member_means(d, value)
    t = pd.concat([all_available(m, value),
                   paired_delta(m, value, lo, hi),
                   gcm_balanced(m, value)], ignore_index=True)
    t.insert(0, "subset", energy or "all")
    t.insert(0, "source", "L3" if energy is None else "L2")
    return t


if __name__ == "__main__":
    main()
