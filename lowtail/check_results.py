"""Scientific output consistency checks, not significance tests."""
from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
P=Path(__file__).parent
m=pd.read_csv(P/'all_metrics.csv');j=m[(m.metric=='p_j')&(m.region=='CN')&(m.season=='ALL')]
assert set(j.source)=={'CMFD','GFDL-ESM4','IPSL-CM6A-LR','MPI-ESM1-2-HR','MRI-ESM2-0','UKESM1-0-LL'}
assert set(j.n_valid)=={3784}
f=pd.read_csv(P/'future_pairs.csv');f=f[(f.region=='CN')&(f.season=='ALL')&(f.metric=='p_j')]
sets=[]
for key,g in f.groupby(['baseline','q']):
 assert len(g)==8 and g.source.nunique()==5
 sets.append(set(zip(g.source,g.scenario)))
assert len(sets)==6 and all(s==sets[0] for s in sets)
assert np.isfinite(f.relative_change_pct).all()
hist=pd.read_csv(P/'all_annual.csv');hist=hist[hist.scenario=='historical']
for key,g in hist.groupby(['source','q','metric']):
 for window,years in [('baseline',set(range(1961,1991))),('recent',set(range(1991,2015)))]:
  assert set(g[g.window==window].year)==years,(key,window)
a=pd.read_csv(P/'additive_decomposition_pairs.csv');assert np.allclose(a.joint_change,a.marginal_change+a.excess_change,atol=1e-12)
c=pd.read_csv(P/'conversion_sensitivity_summary.csv');assert c.conversion.nunique()==6
audit=json.loads((P/'reproducibility_audit.json').read_text());assert len(audit['model_threshold_comparisons'])==5
assert all(x['minimum_finite_references']==30 for x in audit['spei_reference_completeness'])
# All probability metrics remain in [0,1].
v=m[m.metric.isin(['p_a','p_b','p_j','p_t','p_h'])].value.dropna();assert v.between(0,1).all()
out={'common_cells':3784,'historical_periods':'1961–1990 and 1991–2014 for all six sources','identical_pairs_across_six_settings':True,'pairs_per_setting':8,'models_per_setting':5,'future_joint_positive_comparisons':int((f.absolute_change>0).sum()),'future_joint_comparisons':len(f),'additive_closure_tolerance':1e-12,'alternative_conversions':6,'spei_reference_samples':30,'checks':'passed'}
import sys
if '--write-report' in sys.argv:
 (P/'scientific_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
