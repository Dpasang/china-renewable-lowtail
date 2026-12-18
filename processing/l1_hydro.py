#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
L1 水电模块：SPEI-3 水文干旱指数（资源风险导向）

物理链：pr 与 Hargreaves PET -> 月水分平衡 D=P-PET -> 3 月累积
        -> 经验分位数标准化（Gringorten）-> 标准正态 -> SPEI-3

为什么用经验分位而非 log-logistic：
  实测检验显示三参数 log-logistic 在 ISIMIP3b 上系统性失效——冬季月份
  拟合不收敛，干旱区（西北）std 达 1.41、P(SPEI<0)=0.84，会严重扭曲
  干旱频率。经验分位法在全部站点/月份给出 std≈0.97、P(<0)≈0.50，
  标准化正确，且无分布假设。基准期取 1961-2014（54 年），保证 P10
  仍有约 5 个样本支撑。

用法：
  python l1_hydro.py --gcm GFDL-ESM4 --scenario historical \
                      --y0 1961 --y1 2014 --ref0 1961 --ref1 2014 --out spei3.nc
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import numpy as np
import xarray as xr
from scipy.stats import norm

from l1_convert import load_var, extraterrestrial_radiation


def pet_daily_3d(tas, tasmax, tasmin, lat, doy):
    """日潜在蒸散 (mm/day)，FAO-56 Hargreaves

    注意 0.408 这个系数：Ra 单位是 MJ m-2 d-1，需除以汽化潜热 2.45
    才能换算成 mm/day 等效水深。漏掉它会让 PET 高估约 2.6 倍。
    """
    Ra = extraterrestrial_radiation(lat, doy)          # (nlat, ntime) MJ m-2 d-1
    Ra3 = Ra.T[:, :, None]                             # (ntime, nlat, 1)
    tmean = tas - 273.15
    tr = np.clip(tasmax - tasmin, 0.0, None)
    pet = 0.0023 * 0.408 * Ra3 * (tmean + 17.8) * np.sqrt(tr)
    return np.clip(pet, 0.0, None)


# ---------- 经验分位标准化 ----------

def empirical_spei(x, ref):
    """x: (n, ncells) 待转换；ref: (m, ncells) 基准期。
    用 Gringorten plotting position 做经验累积概率，再转标准正态。"""
    m = ref.shape[0]
    ref_sorted = np.sort(ref, axis=0)
    F = (np.arange(1, m + 1) - 0.44) / (m + 0.12)
    out = np.full(x.shape, np.nan, dtype='float32')
    for c in range(ref.shape[1]):
        r = ref_sorted[:, c]
        ok = np.isfinite(r)
        if ok.sum() < 10:
            continue
        rr, ff = r[ok], F[ok]
        p = np.interp(x[:, c], rr, ff)
        p = np.clip(p, 1e-4, 1.0 - 1e-4)
        out[:, c] = norm.ppf(p).astype('float32')
    return out


# ---------- log-logistic（保留作对比，默认不用） ----------

def fit_loglogistic(x):
    xs = np.sort(x, axis=0)
    n = xs.shape[0]
    F = ((np.arange(1, n + 1) - 0.35) / n).reshape([-1] + [1] * (xs.ndim - 1))
    w0 = xs.mean(axis=0)
    w1 = (xs * (1.0 - F)).mean(axis=0)
    w2 = (xs * (1.0 - F) ** 2).mean(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        beta = (2.0 * w1 - w0) / (6.0 * w1 - w0 - 6.0 * w2)
    beta = np.where(np.isfinite(beta) & (beta > 1.01), beta, np.nan)
    from scipy.special import gamma as gfn
    g1 = gfn(1.0 + 1.0 / beta)
    g2 = gfn(1.0 - 1.0 / beta)
    alpha = (w0 - 2.0 * w1) * beta / (g1 * g2)
    xi = w0 - alpha * g1 * g2
    return alpha, beta, xi


def spei_loglogistic(x, ref):
    a, b, g = fit_loglogistic(ref)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = a / (x - g)
        p = 1.0 - 1.0 / (1.0 + z ** b)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.where(np.isfinite(p), norm.ppf(p), np.nan).astype('float32')


# ---------- 主流程 ----------

def compute_spei(gcm, scenario, y0, y1, ref0, ref1, method='empirical'):
    print('[load] %s / %s / %d-%d' % (gcm, scenario, y0, y1), flush=True)
    pr = load_var(gcm, scenario, 'pr', y0, y1)
    tas = load_var(gcm, scenario, 'tas', y0, y1)
    tmax = load_var(gcm, scenario, 'tasmax', y0, y1)
    tmin = load_var(gcm, scenario, 'tasmin', y0, y1)

    common = pr.time.values
    for x in (tas, tmax, tmin):
        common = np.intersect1d(common, x.time.values)
    pr, tas, tmax, tmin = [x.sel(time=common) for x in (pr, tas, tmax, tmin)]
    print('[load] done time=%d lat=%d lon=%d' % pr.shape, flush=True)

    doy = pr.time.dt.dayofyear.values
    pet = pet_daily_3d(tas.values, tmax.values, tmin.values, pr.lat.values, doy)
    p_mm = pr.values * 86400.0

    ds = xr.Dataset({'P': (('time', 'lat', 'lon'), p_mm.astype('float32')),
                     'PET': (('time', 'lat', 'lon'), pet.astype('float32'))},
                    coords={'time': common, 'lat': pr.lat.values, 'lon': pr.lon.values})
    mon = ds.resample(time='1MS').sum()
    D = mon['P'] - mon['PET']
    D3 = D.rolling(time=3, min_periods=3).sum()

    ref_sel = (D3.time.dt.year >= ref0) & (D3.time.dt.year <= ref1)
    print('[fit] ref %d-%d  n_month=%d  method=%s' % (ref0, ref1, int(ref_sel.sum()), method), flush=True)

    nlat, nlon = D3.shape[1], D3.shape[2]
    out = np.full(D3.shape, np.nan, dtype='float32')
    months = D3.time.dt.month.values
    Dv = D3.values.reshape(len(D3.time), -1)

    for m in range(1, 13):
        sel = (months == m)
        ref = Dv[sel & ref_sel.values]                 # (n_year, ncells)
        if ref.shape[0] < 10:
            continue
        sub = Dv[sel]
        if method == 'loglogistic':
            res = spei_loglogistic(sub, ref)
        else:
            res = empirical_spei(sub, ref)
        out[sel] = res.reshape(-1, nlat, nlon)

    ds_out = xr.Dataset(
        {'spei3': (('time', 'lat', 'lon'), out),
         'D3': (('time', 'lat', 'lon'), D3.values.astype('float32')),
         'PET': (('time', 'lat', 'lon'), mon['PET'].values.astype('float32')),
         'P': (('time', 'lat', 'lon'), mon['P'].values.astype('float32'))},
        coords={'time': D3.time.values, 'lat': pr.lat.values, 'lon': pr.lon.values})
    ds_out.spei3.attrs = {'long_name': 'SPEI-3 (%s standardisation)' % method,
                          'units': '1', 'ref_period': '%d-%d' % (ref0, ref1),
                          'note': 'negative = water deficit = higher hydro risk'}
    ds_out.attrs = {'source': 'ISIMIP3b bias-adjusted', 'gcm': gcm, 'scenario': scenario}
    return ds_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gcm', default='GFDL-ESM4')
    ap.add_argument('--scenario', default='historical')
    ap.add_argument('--y0', type=int, default=1961)
    ap.add_argument('--y1', type=int, default=2014)
    ap.add_argument('--ref0', type=int, default=1961)
    ap.add_argument('--ref1', type=int, default=2014)
    ap.add_argument('--method', default='empirical', choices=['empirical', 'loglogistic'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    ds = compute_spei(a.gcm, a.scenario, a.y0, a.y1, a.ref0, a.ref1, a.method)
    if a.out:
        enc = {v: {'zlib': True, 'complevel': 3} for v in ('spei3', 'D3', 'P', 'PET')}
        ds[['spei3', 'D3', 'P', 'PET']].to_netcdf(a.out, encoding=enc)
        print('[save] %s' % a.out, flush=True)

    s = ds.spei3.values
    try:
        m = np.load(_archive_path('analysis','china_mask.npz'))['mask'].astype(bool)
        s = s[:, m]
    except Exception:
        pass
    sv = s[~np.isnan(s)]
    print('\n[SPEI-3 检验]  有效值 %d / %d (NaN %.1f%%)' % (sv.size, s.size, 100 * (1 - sv.size / s.size)))
    print('  mean=%.3f  std=%.3f   (目标 0 / 1)' % (sv.mean(), sv.std()))
    for th in (0.0, -1.0, -1.5, -2.0):
        print('  P(SPEI<%.1f) = %.4f' % (th, (sv < th).mean()))


if __name__ == '__main__':
    main()
