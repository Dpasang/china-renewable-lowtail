from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent/'lowtail'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
f=pd.read_csv(P/'future_sensitivity_summary.csv');h=pd.read_csv(P/'historical_matched.csv');ci=pd.read_csv(P/'historical_block_intervals.csv');c=pd.read_csv(P/'conversion_sensitivity_summary.csv');ls=pd.read_csv(P/'location_scale_summary.csv');qb=pd.read_csv(P/'quantile_bias.csv');ad=pd.read_csv(P/'additive_decomposition_pairs.csv');met=pd.read_csv(P/'all_metrics.csv')
f=f[(f.region=='CN')&(f.season=='ALL')];h=h[(h.region=='CN')&(h.season=='ALL')];c=c[(c.region=='CN')&(c.season=='ALL')];ls=ls[(ls.region=='CN')&(ls.season=='ALL')]
n=int(met[(met.source=='CMFD')&(met.metric=='p_j')&(met.region=='CN')].n_valid.unique()[0]);assert n==3784
hist=h.pivot_table(index=['source','q'],columns='metric',values='relative_change_pct')
obs=hist.loc[('CMFD',10)];model=hist.drop('CMFD',level=0).xs(10,level='q');joint=f[f.metric=='p_j'];conv=c[c.metric=='p_j'];raw=float(h[(h.source=='CMFD')&(h.q==10)&(h.metric=='p_j')].relative_change_pct.iloc[0]);convmin=min(raw,conv.relative_change_pct.min());convmax=max(raw,conv.relative_change_pct.max())
da=ad[(ad.region=='CN')&(ad.season=='ALL')];shares=da.groupby(['baseline','q']).marginal_share_pct.median();maxex=da.excess_share_pct.max()
rr=met[(met.region=='CN')&(met.season=='ALL')&(met.metric=='conditional_rr')&(met.scenario!='historical')];rrmed=rr.groupby(['baseline','q','window']).value.median();nrrplus=int((rr.value>=1).sum())
loc=ls[(ls.q==10)&(ls.metric=='p_j')].set_index('window').relative_change_pct
windbias=qb[(qb.region=='CN')&(qb.window=='baseline')&(qb.q==10)&(qb.energy=='wind')].bias_pct

# Figures with machine-readable source tables retained alongside them.
fig,axs=plt.subplots(1,2,figsize=(8.6,3.2),layout='constrained')
for ax,(base,g) in zip(axs,joint.groupby('baseline')):
 g=g.sort_values('q');ax.plot(g.q,g.paired_median_pct,'o-',label='Paired median');ax.fill_between(g.q,g.leave_one_model_out_min_pct,g.leave_one_model_out_max_pct,alpha=.25,label='Leave-one-model-out range');ax.axhline(0,c='grey',lw=.6);ax.set_xticks([5,10,20]);ax.set_xlabel('Historical percentile threshold');ax.set_title(base.replace('_','–'));ax.set_ylabel('Joint-frequency increase (%)');ax.legend(fontsize=7)
fig.savefig(P/'figureS1_thresholds.png',dpi=240);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(10.2,3.3),layout='constrained')
sources=['CMFD',*sorted(h.source.unique()[h.source.unique()!='CMFD'])]
for ax,q in zip(axs,[5,10,20]):
 x=ci[(ci.q==q)&(ci.metric=='p_j')].set_index('source').loc[sources];y=np.arange(len(x));v=x.relative_change_pct;ax.errorbar(v,y,xerr=[v-x.relative_p025,x.relative_p975-v],fmt='o',capsize=2);ax.axvline(0,c='grey',lw=.6);ax.set_yticks(y,sources,fontsize=7);ax.invert_yaxis();ax.set_title(f'P{q}');ax.set_xlabel('Joint-frequency change (%)')
fig.savefig(P/'figureS2_historical.png',dpi=240);plt.close(fig)
cvrows=[('Base conversion',raw)]+[(k,float(g.relative_change_pct.iloc[0])) for k,g in conv.groupby('conversion')]
fig,axs=plt.subplots(1,2,figsize=(9,3.2),layout='constrained');axs[0].barh([x[0] for x in cvrows],[x[1] for x in cvrows]);axs[0].invert_yaxis();axs[0].set_xlabel('Historical joint change (%)');axs[0].set_title('Conversion sensitivity, P10')
labels=['Raw','Monthly location aligned','Monthly location and scale aligned'];keys=['raw','location_aligned','location_scale_aligned'];axs[1].bar(np.arange(3),loc.loc[keys]);axs[1].set_xticks(np.arange(3),labels,rotation=15,ha='right',fontsize=7);axs[1].set_ylabel('Historical joint change (%)');axs[1].set_title('Distribution adjustment, P10');fig.savefig(P/'figureS3_conversion_location.png',dpi=240);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,3.1),layout='constrained');xx=np.arange(3);w=.25
for off,v,label,color in [(-w,obs[['p_a','p_b','p_j']].to_numpy(),'CMFD, matched historical','#4c78a8'),(0,model[['p_a','p_b','p_j']].median().to_numpy(),'Five-model historical median','#72b7b2'),(w,[24,46,68],'Future ensemble contrast, 0.5–3.5 °C','#e69531')]:ax.bar(xx+off,v,w,label=label,color=color)
ax.set_xticks(xx,['Photovoltaic','Wind','Joint']);ax.set_ylabel('Relative frequency change (%)');ax.legend(fontsize=8);fig.savefig(P/'figure7_matched.png',dpi=250);plt.close(fig)

