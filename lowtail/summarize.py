from pathlib import Path
import json,hashlib,sys,calendar
import numpy as np
import pandas as pd
P=Path(__file__).parent;OUT=P
SEED=20261217;B=2000

def read(prefix):return pd.concat([pd.read_csv(f) for f in P.glob(prefix+'*.csv')],ignore_index=True)
def pivot_pairs(d):
 x=d.pivot_table(index=['source','scenario','baseline','q','season','region','metric'],columns='window',values='value')
 x=x.dropna(subset=['0.5','3.5']);x['absolute_change']=x['3.5']-x['0.5'];x['relative_change_pct']=100*(x['3.5']/x['0.5']-1)
 return x.reset_index()

def summarize():
 m=read('metrics_');a=read('annual_');m.to_csv(P/'all_metrics.csv',index=False);a.to_csv(P/'all_annual.csv',index=False)
 pairs=pivot_pairs(m[m.scenario!='historical']);pairs.to_csv(P/'future_pairs.csv',index=False)
 future=[]
 for key,g in pairs.groupby(['baseline','q','season','region','metric']):
  modelmeans=g.groupby('source').relative_change_pct.mean();loo=[]
  for model in modelmeans.index:loo.append(modelmeans.drop(model).median())
  future.append(dict(zip(['baseline','q','season','region','metric'],key),n_pairs=len(g),n_models=len(modelmeans),paired_median_pct=g.relative_change_pct.median(),paired_min_pct=g.relative_change_pct.min(),paired_max_pct=g.relative_change_pct.max(),positive_pairs=int((g.absolute_change>0).sum()),model_balanced_median_pct=modelmeans.median(),leave_one_model_out_min_pct=min(loo) if loo else np.nan,leave_one_model_out_max_pct=max(loo) if loo else np.nan))
 fs=pd.DataFrame(future);fs.to_csv(P/'future_sensitivity_summary.csv',index=False)
 key=['source','scenario','baseline','q','season','region']
 jj=pairs[pairs.metric=='p_j'].set_index(key).absolute_change
 ee=pairs[pairs.metric=='excess'].set_index(key).absolute_change
 mm=pairs[pairs.metric=='marginal_product'].set_index(key).absolute_change
 dec=pd.DataFrame({'joint_change':jj,'marginal_change':mm,'excess_change':ee})
 assert np.allclose(dec.joint_change,dec.marginal_change+dec.excess_change,atol=1e-12)
 dec['marginal_share_pct']=100*dec.marginal_change/dec.joint_change
 dec['excess_share_pct']=100*dec.excess_change/dec.joint_change;dec.reset_index().to_csv(P/'additive_decomposition_pairs.csv',index=False)
 hist=m[m.scenario=='historical'].pivot_table(index=['source','q','season','region','metric'],columns='window',values='value').dropna()
 hist['absolute_change']=hist.recent-hist.baseline;hist['relative_change_pct']=100*(hist.recent/hist.baseline-1);hist=hist.reset_index();hist.to_csv(P/'historical_matched.csv',index=False)
 # Circular moving-block resampling of annual national frequencies, 5-year blocks.
 # Descriptive interval conditional on fixed product, thresholds and annual aggregation.
 rng=np.random.default_rng(SEED);boot=[]
 def draw(v,years):
  n=len(v);starts=rng.integers(0,n,size=(B,int(np.ceil(n/5))));idx=(starts[:,:,None]+np.arange(5))%n
  idx=idx.reshape(B,-1)[:,:n];days=np.array([366 if calendar.isleap(int(y)) else 365 for y in years]);return (v[idx]*days[idx]).sum(axis=1)/days[idx].sum(axis=1)
 ha=a[a.scenario=='historical']
 for (source,q,metric),g in ha.groupby(['source','q','metric']):
  g0=g[g.window=='baseline'].sort_values('year');g1=g[g.window=='recent'].sort_values('year');v0=g0.value.to_numpy();v1=g1.value.to_numpy()
  s0,s1=draw(v0,g0.year),draw(v1,g1.year);delta=s1-s0;rel=(s1/s0-1)*100
  boot.append(dict(source=source,q=q,metric=metric,delta=float(v1.mean()-v0.mean()),relative_change_pct=float((v1.mean()/v0.mean()-1)*100),delta_p025=float(np.quantile(delta,.025)),delta_p975=float(np.quantile(delta,.975)),relative_p025=float(np.quantile(rel,.025)),relative_p975=float(np.quantile(rel,.975)),n_baseline=len(v0),n_recent=len(v1),block_years=5,n_resamples=B,seed=SEED))
 pd.DataFrame(boot).to_csv(P/'historical_block_intervals.csv',index=False)
 if (P/'conversion_CMFD.csv').exists():
  c=pd.read_csv(P/'conversion_CMFD.csv');cc=c.pivot_table(index=['conversion','q','season','region','metric'],columns='window',values='value');cc['relative_change_pct']=100*(cc.recent/cc.baseline-1);cc.reset_index().to_csv(P/'conversion_sensitivity_summary.csv',index=False)
 if (P/'location_scale_CMFD.csv').exists():
  ls=pd.read_csv(P/'location_scale_CMFD.csv');base=m[(m.source=='CMFD')&(m.window=='baseline')][['q','season','region','metric','value']].rename(columns={'value':'baseline_value'})
  ls=ls.merge(base,on=['q','season','region','metric'],validate='many_to_one');ls['relative_change_pct']=100*(ls.value/ls.baseline_value-1);ls.to_csv(P/'location_scale_summary.csv',index=False)
 # Baseline distribution-tail bias on exactly matched spatial support and periods.
 qq=read('quantiles_');qq.to_csv(P/'all_quantiles.csv',index=False)
 obs=qq[qq.source=='CMFD'].rename(columns={'value':'cmfd_quantile'})[['window','energy','q','region','cmfd_quantile']]
 qq=qq[qq.source!='CMFD'].merge(obs,on=['window','energy','q','region'],validate='many_to_one');qq['bias']=qq.value-qq.cmfd_quantile;qq['bias_pct']=100*(qq.value/qq.cmfd_quantile-1);qq.to_csv(P/'quantile_bias.csv',index=False)
 audit={'seed':SEED,'bootstrap_resamples':B,'bootstrap_block_years':5,'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.csv')},'note':'Uncertainty is temporal sampling conditional on data product and thresholds, not future projection confidence or model independence.'}
 (P/'analysis_manifest.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print('FUTURE JOINT');print(fs[(fs.season=='ALL')&(fs.region=='CN')&(fs.metric=='p_j')].to_string(index=False))
 print('HISTORICAL JOINT');print(hist[(hist.season=='ALL')&(hist.region=='CN')&(hist.metric=='p_j')].to_string(index=False))
if __name__=='__main__':summarize()
