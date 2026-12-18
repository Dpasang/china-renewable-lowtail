#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GWL judgement core maths. Pure numpy, no netCDF4 dependency.

Method conventions (IPCC AR6 GWL):
  * Pre-industrial reference: 1850-1900 inclusive, per GCM from its own
    historical run. Never anchor model GMST to an observational product.
  * Global mean: area-weighted by cos(lat), over ALL grid cells (land + ocean).
  * 20-year centred running mean. Label year y maps to window [y-10, y+9],
    i.e. 20 years with y as the 11th year (an even window cannot be perfectly
    symmetric). This is exactly pandas rolling(20, center=True, min_periods=20).
  * The sampling window IS the judgement window. No separate +/-10 (21-year)
    window.
  * Crossings are found per (GCM, SSP); never average models first.
"""
from __future__ import annotations

import numpy as np

GWL_LEVELS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
WINDOW = 20
LEFT = WINDOW // 2         # 10
RIGHT = WINDOW // 2 - 1     # 9
REF_START, REF_END = 1850, 1900


def area_weights_flat(lat, nlon):
    """Return a 1-D (lat*nlon,) weight vector whose sum is exactly 1.

    Normalisation MUST happen on the 2-D (lat, lon) matrix. Normalising on
    (lat,) first and then broadcasting to (lat, lon) inflates the total weight
    by nlon (=720) and inflates GMST by the same factor. That was the bug in
    the old gmst_fast.py.
    """
    c = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)))
    if c.ndim != 1 or not np.isfinite(c).all():
        raise ValueError("lat must be a finite 1-D array")
    if nlon < 1:
        raise ValueError("nlon must be positive")
    w = np.repeat(c[:, None], int(nlon), axis=1)
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid total area weight")
    w /= total
    return w.ravel()


def centred_mean(years, values, window=WINDOW, left=LEFT):
    """Centred running mean with a strict full window.

    Returns (center_years, smoothed). Positions with fewer than `window`
    available years are dropped (no partial windows). `years` must be
    consecutive integers; gaps would silently turn "20 years" into 20
    observations spanning more than 20 calendar years.
    """
    years = np.asarray(years, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if years.ndim != 1 or values.ndim != 1 or years.size != values.size:
        raise ValueError("years and values must be 1-D with equal length")
    if window < 2 or not (0 <= left < window):
        raise ValueError("invalid window/left")
    if years.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    if years.size < window:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    if not np.all(np.diff(years) == 1):
        raise ValueError("years must be consecutive (no gaps, no duplicates)")
    if not np.isfinite(values).all():
        raise ValueError("values contain NaN or Inf")

    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    center_years = years[left:left + smoothed.size].astype(np.int64)
    return center_years, smoothed


def first_crossing(center_years, smoothed, level, min_stable_years=0):
    """First label year whose smoothed anomaly reaches `level`, else None.

    min_stable_years=0  -> AR6 "first crossing" (may be transient in SSP1-2.6).
    min_stable_years=N  -> require N+1 consecutive years at or above the level,
                           which filters a brief overshoot followed by a dip.
    """
    cy = np.asarray(center_years, dtype=np.int64)
    sm = np.asarray(smoothed, dtype=np.float64)
    if cy.size != sm.size:
        raise ValueError("center_years and smoothed differ in length")
    hit = sm >= float(level)
    if min_stable_years <= 0:
        idx = np.flatnonzero(hit)
        return None if idx.size == 0 else int(cy[idx[0]])
    need = int(min_stable_years) + 1
    if need > hit.size:
        return None
    for i in range(hit.size - need + 1):
        if hit[i:i + need].all():
            return int(cy[i])
    return None


def window_for(crossing_year, left=LEFT, right=RIGHT):
    """The 20-year window used for judgement, reused for data extraction."""
    cy = int(crossing_year)
    return cy - left, cy + right
