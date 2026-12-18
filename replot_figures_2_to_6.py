"""Nature-format figures for the Earth's Future manuscript.

Final size: 183 mm double column (89 mm for the single-column study-area map),
Arial sans-serif, 5-7 pt text, 8 pt bold lowercase panel letters, editable
TrueType text in vector PDF, 600 dpi PNG preview.

Outputs -> figures_nature/ ; alignment / QA files -> figures_nature/qa/
Data    -> data_v3/ (v3 diagnostics pulled from the analysis server)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data_v3')
OUT = os.path.join(BASE, 'figures_nature')
QA = os.path.join(OUT, 'qa')
os.makedirs(QA, exist_ok=True)
sys.path.insert(0, QA)
MM = 1.0 / 25.4
W2 = 183 * MM
W1 = 89 * MM
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6.5, 'xtick.labelsize': 5.8, 'ytick.labelsize': 5.8, 'legend.fontsize': 5.2, 'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.labelpad': 2.0, 'axes.spines.right': False, 'axes.spines.top': False, 'lines.linewidth': 1.0, 'lines.markersize': 2.6, 'lines.markeredgewidth': 0.6, 'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': 0.5, 'legend.labelspacing': 0.28, 'legend.borderaxespad': 0.25, 'legend.columnspacing': 1.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False, 'savefig.dpi': 600})
C_PV = '#D98E04'
C_WIND = '#1F6FB2'
C_JOINT = '#7A5195'
C_TRIPLE = '#B2182B'
C_MARG = '#1F6FB2'
C_EXC = '#B2182B'
C_OBS = '#B2182B'
C_HIST = '#8C8C8C'
C_FUT = '#1F6FB2'
C_SPEI = '#B2182B'
C_P10 = '#1F6FB2'
C_P20 = '#6BAED6'
C_NAT = '#1A1A1A'
C_SW = '#B2182B'
C_NW = '#D98E04'
C_NE = '#1F6FB2'
C_OTHER = '#B9B9B9'
REG_NAME = {'CN': 'National', 'NE': 'Northeast', 'NW': 'Northwest', 'NC': 'North China', 'EC': 'East China', 'SC': 'South China', 'CC': 'Central China', 'SW': 'Southwest'}
REG_COL = {'NE': '#4C72B0', 'NW': '#E1A94F', 'NC': '#B5524A', 'EC': '#5FA2A8', 'CC': '#8C7BB0', 'SC': '#C97B84', 'SW': '#7FA36B'}
HEAT_CMAP = LinearSegmentedColormap.from_list('rr_blue_red', ['#2166AC', '#67A9CF', '#D1E5F0', '#F7F7F7', '#FDDBC7', '#EF8A62', '#B2182B'])

def tag(ax, letter, x=-0.155, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')

def save_fig(fig, name, row_groups=None, column_groups=None, exemptions=None, exclude_axes=None):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.svg'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=600)
    plt.close(fig)
    print('SAVED', name)

def load_v3():
    return pd.read_csv(os.path.join(DATA, 'diagnostics_v3', 'regional_probabilities.csv'))

def fig2_single_joint():
    d = load_v3()
    d = d[(d.region == 'CN') & (d.season == 'ALL')]
    piv = d.pivot_table(index=['gcm', 'scenario', 'gwl_level'], columns='metric', values='value', aggfunc='mean').reset_index()
    lv = sorted(piv.gwl_level.unique())
    n = piv.groupby('gwl_level').size()
    fig = plt.figure(figsize=(W2, 2.32))
    gs = fig.add_gridspec(1, 3, left=0.062, right=0.995, bottom=0.205, top=0.855, wspace=0.3)
    specs = [('a', 'Single-source low output', ['p_a', 'p_b']), ('b', 'Wind-solar joint low output', ['p_j']), ('c', 'Triple event with drought', ['p_t'])]
    ylims = [(9.3, 15.8), (1.05, 2.35), (0.0, 1.25)]
    yticks = [[10, 12, 14], [1.0, 1.5, 2.0], [0, 0.4, 0.8, 1.2]]
    for k, (letter, title, cols) in enumerate(specs):
        ax = fig.add_subplot(gs[0, k])
        ax.set_gid(letter)
        for c in cols:
            g = piv.groupby('gwl_level')[c]
            med, lo, hi = (g.median(), g.quantile(0.05), g.quantile(0.95))
            col = {'p_a': C_PV, 'p_b': C_WIND, 'p_j': C_JOINT, 'p_t': C_TRIPLE}[c]
            lab = {'p_a': 'PV low output', 'p_b': 'Wind low output', 'p_j': 'Joint low output', 'p_t': 'Triple low output'}[c]
            ax.plot(med.index, med.values * 100, marker='o', ms=2.8, lw=1.1, color=col, label=lab)
            y0, y1 = ylims[k]
            ax.fill_between(med.index, np.clip(lo.values * 100, y0, y1), np.clip(hi.values * 100, y0, y1), color=col, alpha=0.18, lw=0)
        ax.set_xlim(0.25, 3.75)
        ax.set_xticks(lv)
        ax.set_xticklabels(['%.1f\n%d' % (x, n[x]) for x in lv])
        ax.set_ylim(*ylims[k])
        ax.set_yticks(yticks[k])
        ax.set_xlabel('Global warming level (°C)')
        ax.set_ylabel('Occurrence (% of days)')
        ax.set_title(title, loc='left', pad=3)
        if k == 0:
            ax.legend(loc='upper left')
        tag(ax, letter)
    save_fig(fig, 'fig2_single_joint')

def fig3_decomposition():
    p = pd.read_csv(os.path.join(DATA, 'diagnostics_v3', 'paired_changes.csv'))
    p = p[(p.region == 'CN') & (p.season == 'ALL')]
    piv = p.pivot_table(index=['gcm', 'scenario', 'level_from', 'level_to'], columns='metric', values='value', aggfunc='mean').reset_index()
    n_before = len(piv)
    piv = piv.dropna(subset=['ab_marginal_component', 'ab_excess_component'])
    print('fig3 decomposition rows: %d -> %d' % (n_before, len(piv)))
    piv['d'] = piv.level_to - piv.level_from
    adj = piv[np.isclose(piv.d, 0.5)].copy()
    tot = piv[np.isclose(piv.level_from, 0.5) & np.isclose(piv.level_to, 3.5)].copy()
    tot['d'] = 3.0
    piv = pd.concat([adj, tot], ignore_index=True)
    piv['step'] = ['%g-%g' % (a, b) for a, b in zip(piv.level_from, piv.level_to)]
    pairs = adj[['level_from', 'level_to']].drop_duplicates().sort_values(['level_from', 'level_to'])
    order = ['%g-%g' % (a, b) for a, b in pairs.values] + ['0.5-3.5']
    xlab = ['%.1f–%.1f' % (float(a), float(b)) for a, b in (s.split('-') for s in order)]
    fig = plt.figure(figsize=(W2, 2.38))
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.995, bottom=0.265, top=0.855, wspace=0.22)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_gid('a')
    x = np.arange(len(order))
    marg = [piv[piv.step == s].ab_marginal_component.median() * 10000.0 for s in order]
    exc = [piv[piv.step == s].ab_excess_component.median() * 10000.0 for s in order]
    ax.bar(x, marg, width=0.62, color=C_MARG, edgecolor='black', linewidth=0.35, label='Marginal terms')
    ax.bar(x, exc, width=0.62, bottom=marg, color=C_EXC, edgecolor='black', linewidth=0.35, label='Excess co-occurrence')
    ax.axhline(0, color='0.3', lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(xlab, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel('Warming interval (°C)')
    ax.set_ylabel('ΔP(J) (×0.0001)')
    ax.set_title('Change in joint probability', loc='left', pad=3)
    ax.legend(loc='upper left')
    tag(ax, 'a')
    ax = fig.add_subplot(gs[0, 1])
    ax.set_gid('b')
    data, pos = ([], [])
    for i, s in enumerate(order):
        v = piv[piv.step == s].log_change_ratio_ab.dropna().values * 100
        if len(v):
            data.append(v)
            pos.append(i)
    bp = ax.boxplot(data, positions=pos, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for b in bp['boxes']:
        b.set(facecolor='#D5DBDB', edgecolor='black', linewidth=0.5)
    ax.axhline(0, color='0.3', lw=0.6, ls='--')
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(xlab, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_ylim(-12, 13)
    ax.set_yticks([-10, -5, 0, 5, 10])
    ax.set_xlabel('Warming interval (°C)')
    ax.set_ylabel('Dependence term ΔlnR (%)')
    ax.set_title('Dependence change per member', loc='left', pad=3)
    tag(ax, 'b')
    save_fig(fig, 'fig3_decomposition')

def fig4_rr_structure():
    r = load_v3()
    rr = r[(r.region != 'CN') & (r.season == 'ALL') & (r.metric == 'conditional_rr')]
    reg_med = rr.groupby('region').value.median().sort_values()
    reg_med = reg_med[[x for x in reg_med.index if x in REG_NAME]]
    seas = r[(r.region == 'CN') & (r.season != 'ALL') & (r.metric == 'conditional_rr')]
    hm = seas.pivot_table(index='season', columns='gwl_level', values='value', aggfunc='median').reindex(['DJF', 'MAM', 'JJA', 'SON'])
    cn = r[(r.region == 'CN') & (r.season == 'ALL')]
    cm = cn[cn.metric.isin(['p_a_h', 'p_a_not_h', 'p_b_h', 'p_b_not_h'])]
    cp = cm.pivot_table(index=['gcm', 'scenario', 'gwl_level'], columns='metric', values='value').groupby('gwl_level').median()
    fig_h = 2.42
    fig = plt.figure(figsize=(W2, fig_h))
    left_in, right_in, gap_in = (0.56, 0.06, 0.7)
    w_in = (W2 - left_in - right_in - 2 * gap_in) / 3
    gs = fig.add_gridspec(1, 3, left=left_in / W2, right=1 - right_in / W2, bottom=0.225, top=0.855, wspace=gap_in / w_in)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_gid('a')
    y = np.arange(len(reg_med))
    ax.barh(y, reg_med.values, color='#3B78B0', edgecolor='black', linewidth=0.35, height=0.64)
    ax.axvline(1.0, color='0.3', lw=0.7, ls='--')
    ax.set_yticks(y)
    ax.set_yticklabels([REG_NAME[i] for i in reg_med.index])
    ax.set_xlim(0.4, 1.05)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel('Conditional risk ratio')
    ax.set_title('RR by region', loc='left', pad=3)
    tag(ax, 'a', x=-0.3)
    ax = fig.add_subplot(gs[0, 1])
    ax.set_gid('b')
    im = ax.imshow(hm.values, aspect='auto', cmap=HEAT_CMAP, vmin=0.6, vmax=1.0, origin='upper')
    ax.set_yticks(np.arange(len(hm.index)))
    ax.set_yticklabels(list(hm.index))
    ax.set_xticks(np.arange(len(hm.columns)))
    ax.set_xticklabels(['%.1f' % c for c in hm.columns])
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            v = hm.values[i, j]
            if np.isfinite(v):
                r_, g_, b_ = to_rgb(HEAT_CMAP((v - 0.6) / 0.4))
                lum = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
                ax.text(j, i, '%.2f' % v, ha='center', va='center', fontsize=5.2, color='white' if lum < 0.5 else 'black')
    ax.set_xlabel('Global warming level (°C)')
    ax.set_ylabel('Season')
    ax.set_title('RR by season', loc='left', pad=3)
    tag(ax, 'b', x=-0.25)
    b_right_in = left_in + 2 * w_in + gap_in
    cax = fig.add_axes([(b_right_in + 0.06) / W2, 0.225, 0.055 / W2, 0.855 - 0.225])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.6, 0.7, 0.8, 0.9, 1.0])
    cb.ax.tick_params(labelsize=5.5, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    cb.ax.set_title('RR', fontsize=5.8, pad=2)
    ax = fig.add_subplot(gs[0, 2])
    ax.set_gid('c')
    styles = [('p_a_h', 'PV, drought', C_PV, '-', 'o'), ('p_a_not_h', 'PV, no drought', C_PV, '--', 'o'), ('p_b_h', 'Wind, drought', C_WIND, '-', 's'), ('p_b_not_h', 'Wind, no drought', C_WIND, '--', 's')]
    for col, lab, c, ls, mk in styles:
        if col in cp.columns:
            ax.plot(cp.index, cp[col] * 100, marker=mk, ms=2.4, lw=1.0, ls=ls, color=c, label=lab, mfc=c if ls == '-' else 'white')
    ax.set_xlim(0.25, 3.75)
    ax.set_xticks(sorted(cp.index.unique()))
    ax.set_xticklabels(['%.1f' % x for x in sorted(cp.index.unique())])
    ax.set_ylim(7.5, 16.8)
    ax.set_yticks([8, 10, 12, 14, 16])
    ax.set_xlabel('Global warming level (°C)')
    ax.set_ylabel('Occurrence (%)')
    ax.set_title('Single-source by condition', loc='left', pad=3)
    ax.legend(loc='upper left', handlelength=1.6, labelspacing=0.22)
    tag(ax, 'c', x=-0.22)
    save_fig(fig, 'fig4_rr_structure', exclude_axes=[cax])

def fig5_water_metric():
    s = pd.read_csv(os.path.join(DATA, 'summary_5gcm', 'summary_ratios.csv'))
    srcs = ['SPEI-3', 'H08 P10', 'H08 P20']
    colr = {'SPEI-3': C_SPEI, 'H08 P10': C_P10, 'H08 P20': C_P20}
    lab = {'SPEI-3': 'SPEI-3 < −1', 'H08 P10': 'Runoff < P10', 'H08 P20': 'Runoff < P20'}
    mk = {'SPEI-3': 'o', 'H08 P10': 's', 'H08 P20': '^'}
    fig = plt.figure(figsize=(W2, 2.3))
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.995, bottom=0.205, top=0.855, wspace=0.24)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_gid('a')
    for src in srcs:
        t = s[s.source == src].sort_values('gwl')
        ax.plot(t.gwl, t.RR, marker=mk[src], ms=2.8, lw=1.1, color=colr[src], label=lab[src])
    ax.axhline(1.0, color='0.3', lw=0.7, ls='--')
    ax.set_xlim(0.25, 3.75)
    ax.set_ylim(0.65, 1.05)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel('Global warming level (°C)')
    ax.set_ylabel('Conditional risk ratio')
    ax.set_title('Conditional risk ratio', loc='left', pad=3)
    ax.legend(loc='lower right')
    tag(ax, 'a')
    ax = fig.add_subplot(gs[0, 1])
    ax.set_gid('b')
    for src in srcs:
        t = s[s.source == src].sort_values('gwl')
        ax.plot(t.gwl, t.p_h * 100, marker=mk[src], ms=2.8, lw=1.1, color=colr[src], label=lab[src])
    ax.set_xlim(0.25, 3.75)
    ax.set_ylim(10, 50)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_yticks([10, 20, 30, 40, 50])
    ax.set_xlabel('Global warming level (°C)')
    ax.set_ylabel('Frequency of water condition (%)')
    ax.set_title('Frequency of the water condition', loc='left', pad=3)
    ax.legend(loc='upper left')
    tag(ax, 'b')
    save_fig(fig, 'fig5_water_metric')

def fig6_hydropower():
    d = pd.read_csv(os.path.join(DATA, 'hydro_regions', 'hydro_regions.csv'))
    reg = d[d.level == 'region'].copy()
    prov = d[d.level == 'province'].copy()
    REG_EN = {'全国': 'National', '西南': 'Southwest', '西北': 'Northwest', '华中': 'Central', '华北': 'North', '华东': 'East', '华南': 'South', '东北': 'Northeast'}
    PROV_EN = {'四川省': 'Sichuan', '西藏自治区': 'Tibet', '云南省': 'Yunnan', '青海省': 'Qinghai', '湖北省': 'Hubei', '重庆市': 'Chongqing', '湖南省': 'Hunan', '贵州省': 'Guizhou', '甘肃省': 'Gansu', '陕西省': 'Shaanxi', '新疆维吾尔自治区': 'Xinjiang', '广西壮族自治区': 'Guangxi', '广东省': 'Guangdong', '福建省': 'Fujian', '浙江省': 'Zhejiang', '江西省': 'Jiangxi', '河南省': 'Henan', '山西省': 'Shanxi', '河北省': 'Hebei', '山东省': 'Shandong', '辽宁省': 'Liaoning', '吉林省': 'Jilin', '黑龙江省': 'Heilongjiang', '安徽省': 'Anhui', '江苏省': 'Jiangsu', '内蒙古自治区': 'Inner Mongolia', '宁夏回族自治区': 'Ningxia', '海南省': 'Hainan', '北京市': 'Beijing', '天津市': 'Tianjin', '上海市': 'Shanghai'}
    reg['label'] = reg.name.map(REG_EN).fillna(reg.name)
    prov['label'] = prov.name.map(PROV_EN).fillna(prov.name)
    levels = sorted(reg.gwl_level.unique())
    fig = plt.figure(figsize=(W2, 4.55))
    outer = gridspec.GridSpec(2, 1, figure=fig, left=0.065, right=0.995, bottom=0.135, top=0.955, hspace=0.52, height_ratios=[1.0, 0.95])
    top = outer[0].subgridspec(1, 2, wspace=0.26)
    bot = outer[1].subgridspec(1, 3, wspace=0.34)
    ax = fig.add_subplot(top[0, 0])
    ax.set_gid('a')
    order = ['National', 'Southwest', 'Northwest', 'Northeast', 'Central', 'North', 'East', 'South']
    style = {'National': (C_NAT, 1.5, 'o'), 'Southwest': (C_SW, 1.1, 'o'), 'Northwest': (C_NW, 1.1, 's'), 'Northeast': (C_NE, 1.1, '^')}
    for lab in order:
        s = reg[reg.label == lab]
        if s.empty:
            continue
        g = s.groupby('gwl_level').rel_change
        med, lo, hi = (g.median(), g.quantile(0.05), g.quantile(0.95))
        col, lw, mk = style.get(lab, (C_OTHER, 0.7, None))
        ax.plot(med.index, med.values * 100, marker=mk, ms=2.2 if lab in style else 0, lw=lw, color=col, label=lab)
        if lab == 'National':
            ax.fill_between(med.index, lo * 100, hi * 100, color=C_NAT, alpha=0.14, lw=0)
    ax.axhline(0, color='0.4', lw=0.6, ls='--')
    ax.set_xlim(0.25, 3.75)
    ax.set_ylim(-34, 34)
    ax.set_xticks(levels)
    ax.set_yticks([-30, -15, 0, 15, 30])
    ax.set_xlabel('Global warming level (°C)')
    ax.set_ylabel('Change vs 1961–1990 (%)')
    ax.set_title('Regional trajectories', loc='left', pad=3)
    ax.legend(loc='upper left', ncol=2, fontsize=5.0, handlelength=1.1, columnspacing=0.7)
    tag(ax, 'a')
    ax = fig.add_subplot(top[0, 1])
    ax.set_gid('b')
    top_lvl = max(levels)
    tp = prov[prov.gwl_level == top_lvl]
    agg = tp.groupby('label').rel_change.median().sort_values(ascending=True).tail(16)
    ax.barh(np.arange(len(agg)), agg.values * 100, color='#3B78B0', edgecolor='black', linewidth=0.3, height=0.68)
    ax.axvline(0, color='0.4', lw=0.6, ls='--')
    ax.set_yticks(np.arange(len(agg)))
    ax.set_yticklabels(list(agg.index), fontsize=5.4)
    ax.set_xlabel('Change (%)')
    ax.set_title('Province-level change at 3.5 °C', loc='left', pad=3)
    tag(ax, 'b')
    ax = fig.add_subplot(bot[0, 0])
    ax.set_gid('c')
    regs = ['Southwest', 'East', 'Central', 'Northwest', 'South', 'North', 'Northeast']
    ndam = [int(reg[reg.label == r].n_dams.iloc[0]) for r in regs]
    x = np.arange(len(regs))
    ax.bar(x, ndam, width=0.66, color='#3B78B0', edgecolor='black', linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(regs, rotation=90, ha='center', va='top')
    ax.tick_params(axis='x', pad=6.0)
    ax.set_ylabel('Number of dams')
    ax.set_ylim(0, 330)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_title('Sample composition', loc='left', pad=3)
    tag(ax, 'c')
    ax = fig.add_subplot(bot[0, 1])
    ax.set_gid('d')
    for lab, col in [('Southwest', C_SW), ('Northwest', C_NW), ('National', C_NAT)]:
        s = reg[reg.label == lab]
        if s.empty:
            continue
        for gcm, g in s.groupby('gcm'):
            ax.plot(g.gwl_level, g.rel_change.values * 100, color=col, lw=0.55, alpha=0.45)
        med = s.groupby('gwl_level').rel_change.median()
        ax.plot(med.index, med.values * 100, color=col, lw=1.4, marker='o', ms=2.2, label=lab)
    ax.axhline(0, color='0.4', lw=0.6, ls='--')
    ax.set_xlim(0.25, 3.75)
    ax.set_ylim(-35, 32)
    ax.set_xticks(levels)
    ax.set_yticks([-30, -15, 0, 15, 30])
    ax.set_xlabel('Global warming level (°C)')
    ax.set_ylabel('Change (%)')
    ax.set_title('Member spread', loc='left', pad=3)
    ax.legend(loc='upper left', handlelength=1.1)
    tag(ax, 'd')
    ax = fig.add_subplot(bot[0, 2])
    ax.set_gid('e')
    pr = pd.read_csv(os.path.join(DATA, 'hydro_bc', 'pr_change.csv'))
    nat = reg[reg.label == 'National'][['gcm', 'scenario', 'gwl_level', 'rel_change']]
    m = pr.merge(nat, on=['gcm', 'scenario', 'gwl_level'], how='inner')
    xv = m.rel_change_pr.values * 100
    yv = m.rel_change.values * 100
    ax.scatter(xv, yv, s=6.5, color='#3B78B0', edgecolor='black', linewidth=0.25, alpha=0.85, zorder=3)
    rv = float(np.corrcoef(xv, yv)[0, 1])
    ax.axhline(0, color='0.65', lw=0.5)
    ax.axvline(0, color='0.65', lw=0.5)
    ax.set_xlim(-8, 16)
    ax.set_ylim(-36, 26)
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_yticks([-30, -15, 0, 15])
    ax.set_xlabel('Precipitation change (%)')
    ax.set_ylabel('Potential change (%)')
    ax.set_title('Precipitation vs potential', loc='left', pad=3)
    ax.text(0.03, 0.96, 'n = %d\nr = %.2f' % (len(m), rv), transform=ax.transAxes, va='top', ha='left', fontsize=5.4)
    tag(ax, 'e')
    save_fig(fig, 'fig6_hydropower', row_groups=[['a', 'b'], ['c', 'd', 'e']])

if __name__ == "__main__":
    fig2_single_joint()
    fig3_decomposition()
    fig4_rr_structure()
    fig5_water_metric()
    fig6_hydropower()
