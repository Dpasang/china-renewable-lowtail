#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
L1 出力转换器：ISIMIP3b 日尺度气候变量 -> 风光水容量因子

资源风险导向：
  - 光伏 CF  = (rsds/1000) * eta(T_cell) * PR
  - 风电 CF  = Weibull 积分下的功率曲线期望（避免日均风速代入的 Jensen 低估）
  - 水电指标 = SPEI-3（P-PET 累积），仅作相对风险代理，非绝对发电量

用法：
  python l1_convert.py --gcm GFDL-ESM4 --scenario historical --y0 2011 --y1 2014
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import os
import re
import glob
import argparse
import numpy as np
import xarray as xr

DATA = _archive_path('climate','')
MASK_FILE = _archive_path('analysis','china_mask.npz')
LAT_SLICE = slice(55.0, 15.0)      # lat 递减
LON_SLICE = slice(72.0, 136.0)

# 粗略分区（用于分区统计）
REGIONS = {
    '西北': (lambda la, lo: (lo < 106) & (la >= 35)),
    '华北': (lambda la, lo: (lo >= 106) & (lo < 120) & (la >= 35)),
    '东北': (lambda la, lo: (lo >= 120) & (la >= 40)),
    '西南': (lambda la, lo: (lo < 106) & (la < 35)),
    '华中': (lambda la, lo: (lo >= 106) & (lo < 120) & (la >= 25) & (la < 35)),
    '华东': (lambda la, lo: (lo >= 120) & (la >= 25) & (la < 40)),
    '华南': (lambda la, lo: (la < 25)),
}


def load_mask():
    d = np.load(MASK_FILE)
    return d['lat'], d['lon'], d['mask'].astype(bool)

# ---------- 风电参数 ----------
K_W = 2.0                          # Weibull 形状参数（北方内陆 1.8-2.0，沿海 2.2-2.5）
V_CI, V_R, V_CO = 3.0, 12.0, 25.0  # 切入 / 额定 / 切出风速
Z0 = 0.03                          # 地表粗糙度 (m)
H_HUB = 100.0                      # 轮毂高度 (m)
RHO0 = 1.225                       # 标准空气密度 (kg/m3)

# ---------- 光伏参数 ----------
PV_GAMMA = -0.004                  # 功率温度系数 (/K)
PV_NOCT = 45.0                     # 标称工作温度 (degC)
PV_PR = 0.80                       # 系统性能比


def _power_curve(v):
    p = np.zeros_like(v)
    m = (v >= V_CI) & (v < V_R)
    p[m] = (v[m] ** 3 - V_CI ** 3) / (V_R ** 3 - V_CI ** 3)
    p[(v >= V_R) & (v < V_CO)] = 1.0
    return p


def _weibull_pdf(v, k, scale):
    """Weibull 概率密度（scale 形式），纯 numpy 实现"""
    with np.errstate(divide='ignore', invalid='ignore'):
        p = (k / scale) * (v / scale) ** (k - 1.0) * np.exp(-(v / scale) ** k)
    p[~np.isfinite(p)] = 0.0
    return p


def build_wind_lut(k=K_W, lam_max=30.0, n_lam=1500, n_v=800):
    """预计算 CF(lambda) 查找表。k 固定时 CF 只是 Weibull 尺度参数 lambda 的函数。

    注意：这里做的是 E[P(v)] = \int P(v) f(v) dv，而不是 P(E[v])。
    日均风速直接代入功率曲线会因 Jensen 不等式系统性低估出力。
    """
    import math
    lam = np.linspace(0.05, lam_max, n_lam)
    v = np.linspace(0.0, 45.0, n_v)
    pc = _power_curve(v)
    g1 = math.gamma(1.0 + 1.0 / k)          # mean = scale * Gamma(1+1/k)
    cf = np.empty(n_lam)
    for i, l in enumerate(lam):
        scale = l / g1
        prod = pc * _weibull_pdf(v, k, scale)
        cf[i] = np.sum((prod[:-1] + prod[1:]) * 0.5 * np.diff(v))
    cf = np.clip(cf, 0.0, 1.0)
    return lam, cf


_WIND_LUT = None


def wind_cf(v10, ps, tas, huss, k=K_W):
    """10m 风速 -> 轮毂高度容量因子（含空气密度修正与日内变率积分）"""
    global _WIND_LUT
    if _WIND_LUT is None:
        _WIND_LUT = build_wind_lut(k)
    lam, cflut = _WIND_LUT
    vh = v10 * np.log(H_HUB / Z0) / np.log(10.0 / Z0)          # 对数律外推
    tv = tas * (1.0 + 0.608 * huss)                             # 虚温
    rho = ps / (287.05 * tv)
    veq = vh * np.clip(rho / RHO0, 0.7, 1.3) ** (1.0 / 3.0)     # 密度等效风速
    out = np.interp(veq, lam, cflut)                            # 查表
    return out.astype('float32')


def pv_cf(rsds, tas, gamma=PV_GAMMA, noct=PV_NOCT, pr=PV_PR):
    """短波下行辐射 -> 光伏容量因子（含组件温度降效）"""
    tcell = (tas - 273.15) + (noct - 20.0) / 800.0 * rsds
    eta = 1.0 + gamma * (tcell - 25.0)
    eta = np.clip(eta, 0.5, 1.15)
    return ((rsds / 1000.0) * eta * pr).astype('float32')


def extraterrestrial_radiation(lat_deg, doy):
    """FAO-56 大气顶辐射 Ra (MJ m-2 d-1)，用于 Hargreaves PET"""
    phi = np.deg2rad(lat_deg)[:, None]
    J = np.asarray(doy, dtype='float64')[None, :]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * J / 365.0)
    dec = 0.409 * np.sin(2.0 * np.pi * J / 365.0 - 1.39)
    x = np.clip(-np.tan(phi) * np.tan(dec), -1.0, 1.0)
    ws = np.arccos(x)
    Ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    return Ra


def pet_hargreaves(tas, tasmax, tasmin, lat_deg, doy):
    """Hargreaves 潜在蒸散 (mm/day)，只需气温

    0.408 是把 Ra 从 MJ m-2 d-1 换算成 mm/day 等效水深的系数（除以汽化潜热 2.45）。
    漏掉它会让 PET 高估约 2.45 倍——2026-12-13 用 PSP/HCD01 ET 对照时正是因此
    算出 2270 mm/yr（实际蒸散仅 418 mm/yr）。生产链路的 SPEI 用的是
    l1_hydro.pet_daily_3d，本就带 0.408；本函数此前是未被调用的死代码。
    """
    Ra = extraterrestrial_radiation(lat_deg, doy)
    tmean = tas - 273.15
    tr = np.clip(tasmax - tasmin, 0.0, None)
    return np.clip(0.0023 * 0.408 * Ra * (tmean + 17.8) * np.sqrt(tr), 0.0, None)


def year_blocks(gcm, scenario, y0, y1):
    """Available year blocks for this (GCM, scenario), clipped to [y0, y1].

    Driven by the rsds filename slices: rsds is the first variable that the PV
    calculation needs, and the SSP/historical files are cut in matching blocks.
    """
    out = []
    pat = os.path.join(DATA, scenario, gcm, '*_rsds_global_daily_*.nc')
    for p in sorted(glob.glob(pat)):
        m = re.search(r'_(\d{4})_(\d{4})\.nc$', p)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if b < y0 or a > y1:
            continue
        out.append((max(a, y0), min(b, y1)))
    return out


def read_var_block(gcm, scenario, var, a, b):
    """Load one variable for [a, b] with the data actually materialised.

    load() happens inside the `with` block on purpose: the previous version
    appended a lazy view and let the file handle close, so the values were read
    from a closed dataset.
    """
    d = os.path.join(DATA, scenario, gcm)
    parts = []
    for p in sorted(glob.glob(os.path.join(d, '*_%s_global_daily_*.nc' % var))):
        m = re.search(r'_(\d{4})_(\d{4})\.nc$', p)
        if not m:
            continue
        if int(m.group(2)) < a or int(m.group(1)) > b:
            continue
        with xr.open_dataset(p) as ds:
            sub = ds[var].sel(lat=LAT_SLICE, lon=LON_SLICE,
                              time=slice('%d-01-01' % a, '%d-12-31' % b))
            if sub.time.size:
                parts.append(sub.load())
    if not parts:
        return None
    return xr.concat(parts, dim='time').sortby('time')


def load_var(gcm, scenario, var, y0, y1):
    """Read one variable for [y0, y1], concatenating slices, China box only."""
    pat = os.path.join(DATA, scenario, gcm, '*_%s_global_daily_*.nc' % var)
    if not glob.glob(pat):
        raise FileNotFoundError(pat)
    out = read_var_block(gcm, scenario, var, y0, y1)
    if out is None:
        raise ValueError('no data in %d-%d for %s' % (y0, y1, var))
    return out


def compute(gcm, scenario, y0, y1, out=None):
    """Streaming conversion: one 10-year block in memory at a time.

    The naive version held all five variables for the whole span (~5.6 GB per
    worker at 74 years), which does not fit when several GCMs run in parallel.
    """
    print('[load] %s / %s / %d-%d' % (gcm, scenario, y0, y1), flush=True)
    blocks = year_blocks(gcm, scenario, y0, y1)
    if not blocks:
        raise ValueError('no rsds files covering %d-%d for %s/%s'
                         % (y0, y1, gcm, scenario))
    print('[load] %d block(s): %s' % (len(blocks), blocks[:3]), flush=True)

    pv_parts, wd_parts, t_parts = [], [], []
    lat_vals = lon_vals = None
    for (a, b) in blocks:
        got = [read_var_block(gcm, scenario, v, a, b)
               for v in ('rsds', 'tas', 'sfcwind', 'ps', 'huss')]
        if any(x is None for x in got):
            print('  SKIP block %d-%d: variable missing' % (a, b), flush=True)
            continue
        rsds, tas, sfc, ps, huss = got
        common = rsds.time.values
        for x in (tas, sfc, ps, huss):
            common = np.intersect1d(common, x.time.values)
        rsds, tas, sfc, ps, huss = [x.sel(time=common)
                                    for x in (rsds, tas, sfc, ps, huss)]
        pv_parts.append(pv_cf(rsds.values, tas.values))
        wd_parts.append(wind_cf(sfc.values, ps.values, tas.values, huss.values))
        t_parts.append(common)
        lat_vals, lon_vals = tas.lat.values, tas.lon.values
        del rsds, tas, sfc, ps, huss, got
        print('  block %d-%d ok (%d steps)' % (a, b, len(common)), flush=True)

    if not pv_parts:
        raise ValueError('no usable blocks for %s/%s %d-%d'
                         % (gcm, scenario, y0, y1))
    cf_pv = np.concatenate(pv_parts)
    del pv_parts
    cf_w = np.concatenate(wd_parts)
    del wd_parts
    common = np.concatenate(t_parts)
    print('[calc] pv cf mean=%.4f  wind cf mean=%.4f  n=%d'
          % (cf_pv.mean(), cf_w.mean(), cf_pv.shape[0]), flush=True)

    ds = xr.Dataset(
        {'cf_pv': (('time', 'lat', 'lon'), cf_pv),
         'cf_wind': (('time', 'lat', 'lon'), cf_w)},
        coords={'time': common, 'lat': lat_vals, 'lon': lon_vals})
    ds.cf_pv.attrs = {'long_name': 'PV capacity factor', 'units': '1'}
    ds.cf_wind.attrs = {'long_name': 'Wind capacity factor at 100m',
                        'units': '1', 'weibull_k': K_W, 'hub_height': H_HUB}
    ds.attrs = {'source': 'ISIMIP3b bias-adjusted', 'gcm': gcm, 'scenario': scenario,
                'note': 'L1 converter, resource-risk oriented'}
    if out:
        ds.to_netcdf(out, encoding={'cf_pv': {'zlib': True, 'complevel': 3},
                                    'cf_wind': {'zlib': True, 'complevel': 3}})
        print('[save] %s' % out, flush=True)
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gcm', default='GFDL-ESM4')
    ap.add_argument('--scenario', default='historical')
    ap.add_argument('--y0', type=int, default=2011)
    ap.add_argument('--y1', type=int, default=2014)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    ds = compute(a.gcm, a.scenario, a.y0, a.y1, a.out)

    mlat, mlon, mask = load_mask()
    assert ds.cf_pv.shape[1:] == mask.shape, \
        'grid mismatch %s vs %s' % (ds.cf_pv.shape[1:], mask.shape)

    pv = ds.cf_pv.mean('time').values
    wd = ds.cf_wind.mean('time').values
    la, lo = np.meshgrid(ds.lat.values, ds.lon.values, indexing='ij')

    print('\n[中国区域年均容量因子]')
    print('%-6s %8s %8s %6s' % ('区域', 'PV', 'Wind', '格点'))
    print('%-6s %8.3f %8.3f %6d' % ('全国', pv[mask].mean(), wd[mask].mean(), mask.sum()))
    for name, fn in REGIONS.items():
        sub = mask & fn(la, lo)
        if sub.sum() > 5:
            print('%-6s %8.3f %8.3f %6d' % (name, pv[sub].mean(), wd[sub].mean(), sub.sum()))


if __name__ == '__main__':
    main()
