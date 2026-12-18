#!/usr/bin/env python
"""Aggregate the 5-GCM SPEI vs H08 (runoff) comparison into tables and a figure.

Inputs (all produced by the same diagnostics code path, so metric definitions
are identical; only the water-stress indicator differs):
  diagnostics_v3/regional_probabilities.csv            SPEI-3 < -1
  diagnostics_h08_<GCM>_q0.10/regional_probabilities.csv   discharge < P10
  diagnostics_h08_<GCM>_q0.20/regional_probabilities.csv   discharge < P20

Aggregation: member = (gcm, scenario, gwl_level). Each member contributes one
regional aggregate per (region, season, metric). We report the ensemble median
and the P5-P95 spread across members. No spatial pooling across GCMs.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ultraplot as uplt

BASE = _archive_path('analysis','')
GCM_STD = ['GFDL-ESM4', 'IPSL-CM6A-LR', 'MPI-ESM1-2-HR', 'MRI-ESM2-0', 'UKESM1-0-LL']
CORE = ['p_h', 'p_a', 'p_b', 'p_j', 'p_t', 'p_j_h', 'p_j_not_h',
        'conditional_rr', 'conditional_rr_a', 'conditional_rr_b', 'ratio_ab']
COLORS = {'SPEI-3': '#c0392b', 'H08 P10': '#2166ac', 'H08 P20': '#4393c3'}


def read_csv_safe(path):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    return d[d.metric.isin(CORE)]


def collect():
    frames = []
    d = read_csv_safe(os.path.join(BASE, 'diagnostics_v3', 'regional_probabilities.csv'))
    if d is not None:
        frames.append(d.assign(source='SPEI-3'))
    for q, lab in (('0.10', 'H08 P10'), ('0.20', 'H08 P20')):
        for g in GCM_STD:
            p = os.path.join(BASE, 'diagnostics_h08_%s_q%s' % (g, q), 'regional_probabilities.csv')
            d = read_csv_safe(p)
            if d is None:
                print('  MISS %s' % p)
                continue
            frames.append(d.assign(source=lab))
    if not frames:
        raise SystemExit('no diagnostics found')
    return pd.concat(frames, ignore_index=True)


def member_table(d):
    """One row per (source, gcm, scenario, gwl_level, region, season)."""
    idx = ['source', 'gcm', 'scenario', 'gwl_level', 'region', 'season']
    return d.pivot_table(index=idx, columns='metric', values='value', aggfunc='mean').reset_index()


def band(df, metric, stat='median'):
    """Ensemble median plus P5/P95 across members, per (source, gwl_level)."""
    g = df.groupby(['source', 'gwl_level'])[metric]
    out = pd.DataFrame({'med': g.median(),
                        'lo': g.quantile(0.05),
                        'hi': g.quantile(0.95),
                        'n': g.size()})
    return out.reset_index()


def write_tables(mt, outdir):
    cn = mt[(mt.region == 'CN') & (mt.season == 'ALL')]
    levels = sorted(mt.gwl_level.unique())

    # table 1: correlation ratios
    rows = []
    for src in ['SPEI-3', 'H08 P10', 'H08 P20']:
        s = cn[cn.source == src]
        if s.empty:
            continue
        for lv in levels:
            t = s[s.gwl_level == lv]
            if t.empty:
                continue
            rows.append(dict(source=src, gwl=lv, n_members=len(t),
                             RR=t.conditional_rr.median(),
                             RR_pv=t.conditional_rr_a.median(),
                             RR_wind=t.conditional_rr_b.median(),
                             ratio_ab=t.ratio_ab.median(),
                             p_h=t.p_h.median(), p_j=t.p_j.median(),
                             p_t=t.p_t.median()))
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(outdir, 'summary_ratios.csv'), index=False)

    # table 2: per-GCM medians (all GWLs pooled)
    rows = []
    for src in t1.source.unique():
        s = cn[cn.source == src]
        for g in sorted(s.gcm.unique()):
            t = s[s.gcm == g]
            rows.append(dict(source=src, gcm=g, n_members=len(t),
                             RR=t.conditional_rr.median(),
                             RR_pv=t.conditional_rr_a.median(),
                             RR_wind=t.conditional_rr_b.median(),
                             frac_members_RR_lt1=float((t.conditional_rr < 1).mean())))
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(outdir, 'summary_by_gcm.csv'), index=False)

    # table 3: regions x source (all GWLs pooled)
    rows = []
    for src in t1.source.unique():
        s = mt[(mt.source == src) & (mt.season == 'ALL')]
        for r in sorted(s.region.unique()):
            t = s[s.region == r]
            rows.append(dict(source=src, region=r,
                             RR=t.conditional_rr.median(),
                             RR_pv=t.conditional_rr_a.median(),
                             RR_wind=t.conditional_rr_b.median()))
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(outdir, 'summary_by_region.csv'), index=False)

    # markdown
    def md(df, cols, fmt):
        head = '| ' + ' | '.join(cols) + ' |\n|' + '|'.join(['---'] * len(cols)) + '|\n'
        body = ''
        for _, r in df.iterrows():
            body += '| ' + ' | '.join(fmt(c, r) for c in cols) + ' |\n'
        return head + body

    f3 = lambda c, r: ('%s' % r[c]) if not isinstance(r[c], float) else '%.3f' % r[c]
    with open(os.path.join(outdir, 'summary_tables.md'), 'w') as fh:
        fh.write('# SPEI vs H08 runoff, China, annual\n\n')
        fh.write('Members = (GCM, SSP, GWL window); values are ensemble medians. '
                 'RR = P(wind-solar joint low | water low) / P(... | no water low).\n\n')
        fh.write('## Table 1  Ensemble medians by warming level\n\n')
        fh.write(md(t1.round(4), list(t1.columns), f3))
        fh.write('\n## Table 2  Per-GCM medians (all warming levels pooled)\n\n')
        fh.write(md(t2.round(4), list(t2.columns), f3))
        fh.write('\n## Table 3  Regional medians (all warming levels pooled)\n\n')
        fh.write(md(t3.round(4), list(t3.columns), f3))
    return t1, t2, t3


def make_figure(mt, outdir):
    cn = mt[(mt.region == 'CN') & (mt.season == 'ALL')]
    srcs = [s for s in ['SPEI-3', 'H08 P10', 'H08 P20'] if s in set(mt.source)]
    levels = sorted(mt.gwl_level.unique())

    fig, axs = uplt.subplots(nrows=2, ncols=3, sharey=False, figsize=(13.2, 7.4),
                             spanx=False, spany=False)

    # (a)-(c) RR curves with ensemble spread
    for k, (metric, lab) in enumerate([('conditional_rr', r'RR (joint)'),
                                       ('conditional_rr_a', r'RR$_{PV}$'),
                                       ('conditional_rr_b', r'RR$_{wind}$')]):
        ax = axs[k]
        for src in srcs:
            b = band(cn[cn.source == src], metric)
            if b.empty:
                continue
            ax.plot(b.gwl_level, b.med, marker='o', ms=4, lw=1.8,
                    color=COLORS[src], label=src)
            ax.fill_between(b.gwl_level, b.lo, b.hi, color=COLORS[src], alpha=0.16, lw=0,
                            label='_nolegend_')
        ax.axhline(1.0, color='0.35', lw=1.0, ls='--')
        ax.format(title='(%s) %s' % ('abc'[k], lab),
                  xlabel='Global warming level (degC)', ylabel='Risk ratio',
                  xlim=(0.2, 3.8), ylim=(0.62, 1.06), xticks=levels,
                  xrotation=0, grid=False)
        ax.legend(loc='lower right', ncol=1, fontsize=8)

    # (d) water-stress frequency
    ax = axs[3]
    for src in srcs:
        b = band(cn[cn.source == src], 'p_h')
        if b.empty:
            continue
        ax.plot(b.gwl_level, b.med * 100, marker='s', ms=4, lw=1.8,
                color=COLORS[src], label=src)
        ax.fill_between(b.gwl_level, b.lo * 100, b.hi * 100, color=COLORS[src], alpha=0.16, lw=0,
                        label='_nolegend_')
    ax.format(title='(d) Water-stress frequency P(H)', xlabel='Global warming level (degC)',
              ylabel='Frequency (%)', xlim=(0.2, 3.8), xticks=levels, grid=False)
    ax.legend(loc='lower right', fontsize=8)

    # (e) regional RR
    ax = axs[4]
    regions = sorted(mt.region.unique())
    width = 0.36
    xs = np.arange(len(regions))
    show = [s for s in ['SPEI-3', 'H08 P10'] if s in srcs]
    for i, src in enumerate(show):
        vals = []
        for r in regions:
            t = mt[(mt.source == src) & (mt.region == r) & (mt.season == 'ALL')]
            vals.append(t.conditional_rr.median() if len(t) else np.nan)
        ax.bar(xs + (i - 0.5) * width, vals, width=width, color=COLORS[src],
               edgecolor='black', linewidth=0.4, label=src)
    ax.axhline(1.0, color='0.35', lw=1.0, ls='--')
    ax.format(title='(e) Regional RR (all GWLs)', xlabel='Region', ylabel='Risk ratio',
              xticks=xs, xticklabels=regions, xrotation=0, ylim=(0.35, 1.30), grid=False)
    ax.legend(loc='upper center', ncol=2, fontsize=8)

    # (f) per-GCM consistency
    ax = axs[5]
    gcm_show = [s for s in ['SPEI-3', 'H08 P10'] if s in srcs]
    allg = sorted(cn[cn.source.isin(gcm_show)].gcm.unique())
    width = 0.36 if len(gcm_show) > 1 else 0.6
    xs = np.arange(len(allg))
    for i, src in enumerate(gcm_show):
        vals = [cn[(cn.source == src) & (cn.gcm == g)].conditional_rr.median() for g in allg]
        ax.bar(xs + (i - (len(gcm_show) - 1) / 2) * width, vals, width=width,
               color=COLORS[src], edgecolor='black', linewidth=0.4, label=src)
    ax.axhline(1.0, color='0.35', lw=1.0, ls='--')
    short = [g.replace('1-2-HR', '1-2').replace('-CM6A-LR', '').replace('-ESM4', '')
              .replace('-ESM2-0', '').replace('1-0-LL', '').replace('UKE', 'UKESM')
             for g in allg]
    ax.format(title='(f) Consistency across GCMs', xlabel='GCM', ylabel='Risk ratio',
              xticks=xs, xticklabels=short, xrotation=0, ylim=(0.35, 1.30), grid=False)
    ax.legend(loc='upper center', ncol=2, fontsize=8)

    fig.format(suptitle='Compound wind-solar low output under water stress, China')
    for ext in ('png', 'pdf'):
        p = os.path.join(outdir, 'h08_vs_spei_5gcm.' + ext)
        fig.savefig(p, dpi=300, bbox_inches='tight')
        print('SAVED', p)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(BASE, 'summary_5gcm'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams['axes.unicode_minus'] = False

    d = collect()
    print('rows', len(d), 'sources', sorted(d.source.unique()))
    print(d.groupby(['source', 'gcm']).size().to_string())
    mt = member_table(d)
    mt.to_csv(os.path.join(args.out, 'members_long.csv'), index=False)
    t1, t2, t3 = write_tables(mt, args.out)
    print('\n=== Table 1 ===')
    print(t1.round(4).to_string(index=False))
    print('\n=== Table 2 ===')
    print(t2.round(3).to_string(index=False))
    make_figure(mt, args.out)
    print('AGG_DONE')


if __name__ == '__main__':
    main()
