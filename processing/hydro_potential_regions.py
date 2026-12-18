#!/usr/bin/env python
"""Hydropower potential by province and by standard Chinese region.

Same physics as hydro_potential.py (per-dam power, net head = 0.85 x dam
height), but aggregated by administrative unit. Dams are assigned to provinces
by point-in-polygon on the official provincial boundaries rather than by GDAT's
Admin1 field, which is missing for 52% of the retained dams.

The reported quantity is rel_change_potential: the relative change of the
head-weighted discharge sum. It needs no installed-capacity assumption, so it
stays valid despite the known mismatch between 0.5 deg cell discharge and the
true catchment area of a dam.

Outputs go to hydro_regions/.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import hydro_potential as HP

BASE = _archive_path('analysis','')
PROV_JSON = os.path.join(BASE, 'dams/china_prov.json')

PROV2REG = {
    '北京市': '华北', '天津市': '华北', '河北省': '华北', '山西省': '华北', '内蒙古自治区': '华北',
    '辽宁省': '东北', '吉林省': '东北', '黑龙江省': '东北',
    '上海市': '华东', '江苏省': '华东', '浙江省': '华东', '安徽省': '华东',
    '福建省': '华东', '江西省': '华东', '山东省': '华东',
    '河南省': '华中', '湖北省': '华中', '湖南省': '华中',
    '广东省': '华南', '广西壮族自治区': '华南', '海南省': '华南',
    '重庆市': '西南', '四川省': '西南', '贵州省': '西南', '云南省': '西南', '西藏自治区': '西南',
    '陕西省': '西北', '甘肃省': '西北', '青海省': '西北',
    '宁夏回族自治区': '西北', '新疆维吾尔自治区': '西北',
}


def attach_admin(dams):
    prov = gpd.read_file(PROV_JSON)
    prov = prov.set_crs('EPSG:4326', allow_override=True)
    prov = prov[prov.name.isin(PROV2REG.keys())][['name', 'geometry']].copy()
    prov = prov.rename(columns={'name': 'province'})

    pts = gpd.GeoDataFrame(
        dams.copy(),
        geometry=gpd.points_from_xy(dams.lon, dams.lat), crs='EPSG:4326')
    j = gpd.sjoin(pts, prov, how='left', predicate='within')
    j = j[~j.index.duplicated(keep='first')]

    # dams falling just outside a boundary (coastline, river cen[terline) get
    # the nearest province so no dam is silently dropped
    miss = j.province.isna()
    if miss.any():
        near = gpd.sjoin_nearest(pts[miss.values], prov, how='left')
        near = near[~near.index.duplicated(keep='first')]
        j.loc[miss.values, 'province'] = near.province.values
    j['region'] = j.province.map(PROV2REG)
    print('dams with province: %d / %d' % (int(j.province.notna().sum()), len(j)))
    print(j.groupby('region').cap_mw.agg(['size', 'sum']).assign(
        sum=lambda d: (d['sum'] / 1000).round(1)).to_string())
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--out', default=os.path.join(BASE, 'hydro_regions'))
    ap.add_argument('--gcm', default=None, help='single GCM; default all five')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dams = HP.build_dams(args.base)
    dams = attach_admin(dams)
    mm = np.load(os.path.join(args.base, 'china_mask.npz'))
    lat, lon = mm['lat'], mm['lon']
    iy = dams.iy.to_numpy()
    ix = dams.ix.to_numpy()
    head = dams.head_m.to_numpy()

    regions = sorted(dams.region.dropna().unique())
    masks_reg = {r: (dams.region == r).to_numpy() for r in regions}
    masks_reg['全国'] = np.ones(len(dams), bool)
    provs = sorted(dams.province.dropna().unique())
    masks_prov = {p: (dams.province == p).to_numpy() for p in provs}

    gcms = [args.gcm] if args.gcm else ['GFDL-ESM4', 'IPSL-CM6A-LR',
                                        'MPI-ESM1-2-HR', 'MRI-ESM2-0', 'UKESM1-0-LL']
    windows = pd.read_csv(os.path.join(args.base, 'gwl/gwl_windows.csv'))

    rows = []
    for gcm in gcms:
        sub_w = windows[windows.gcm == gcm]
        for scen, sw in sub_w.groupby('scenario'):
            parts = HP.open_parts(args.base, gcm, scen, lat, lon)
            try:
                q, t = HP.period_series(parts, 1961, 1990, iy, ix)
                n_ref = len(np.unique(t.year))
                pi_ref = {k: HP.potential_flow(q[:, m], head[m]) / n_ref
                          for k, m in {**masks_reg, **masks_prov}.items()}
                for _, w in sw.iterrows():
                    qw, tw = HP.period_series(parts, int(w.window_start), int(w.window_end), iy, ix)
                    n_w = len(np.unique(tw.year))
                    for lvl, masks in (('region', masks_reg), ('province', masks_prov)):
                        for name, m in masks.items():
                            if m.sum() == 0:
                                continue
                            piw = HP.potential_flow(qw[:, m], head[m]) / n_w
                            ref = pi_ref.get(name)
                            if not ref or ref <= 0:
                                continue
                            rows.append(dict(
                                gcm=gcm, scenario=scen, gwl_level=w.gwl_level,
                                window_start=int(w.window_start), window_end=int(w.window_end),
                                level=lvl, name=name, n_dams=int(m.sum()),
                                cap_gw=float(dams.cap_mw.to_numpy()[m].sum()) / 1000,
                                pi_ref=ref, pi=piw, rel_change=piw / ref - 1.0))
                print('  %s %s done' % (gcm, scen), flush=True)
            finally:
                for p in parts:
                    p.close()

    df = pd.DataFrame(rows)
    p = os.path.join(args.out, 'hydro_regions.csv')
    df.to_csv(p, index=False)
    dams.to_csv(os.path.join(args.out, 'dams_admin.csv'), index=False)
    print('SAVED', p, len(df), 'rows')

    reg = df[df.level == 'region']
    print('\n=== regional median rel_change_potential ===')
    print(reg.pivot_table(index='gwl_level', columns='name',
                          values='rel_change', aggfunc='median').round(3).to_string())


if __name__ == '__main__':
    main()
