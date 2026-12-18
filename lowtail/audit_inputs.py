
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
from pathlib import Path
import os,sys,json,hashlib,platform
import numpy as np,pandas as pd,scipy,xarray as xr
from scipy.stats import norm
B=Path(_archive_path('analysis',''));O=B/'lowtail_revision_20261217'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'processing'))
from l1_hydro import empirical_spei
from l2_risk_gwl import cal_index
assert np.array_equal(cal_index(pd.to_datetime(['2000-02-28','2000-02-29','2000-03-01','2001-03-01'])),[58,58,59,59])
r=np.arange(30,dtype=float)[:,None];x=np.array([-100,0,3,15,29,100.])[:,None];s=empirical_spei(x,r)
assert np.isfinite(s).all() and np.all(np.diff(s[:,0])>=0)
assert np.allclose(s[0],s[1]) and np.allclose(s[-1],s[-2])
missing=np.full((30,1),np.nan);missing[:9,0]=np.arange(9);assert np.isnan(empirical_spei(x,missing)).all()
meta={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'xarray':xr.__version__,'calendar_test':'February 29 maps to February 28; March 1 remains aligned across leap and non-leap years','spei_standardisation':{'plotting_position':'(rank-0.44)/(m+0.12), original m including missing entries','tail_rule':'numpy.interp clamps outside finite empirical support; final probability clipped to [1e-4,1-1e-4]','less_than_10_finite_references':'NaN','normal_bounds_for_30_finite_samples':[float(norm.ppf(.56/30.12)),float(norm.ppf(29.56/30.12))],'tests':'monotonicity, endpoint saturation, insufficient-reference missingness passed'},'model_threshold_comparisons':[]}
import importlib.metadata
meta['additional_packages']={k:importlib.metadata.version(k) for k in ['netCDF4','h5netcdf','h5py','cftime']}
meta['spei_reference_completeness']=[]
mask=np.load(B/'china_mask.npz')['mask'].astype(bool).reshape(-1)
for f in (B/'l1_out/spei').glob('spei_ref_*_1961_1990.npz'):
 with np.load(f) as z:
  counts=np.stack([np.isfinite(z[f'm{mo:02d}'][:,mask]).sum(axis=0) for mo in range(1,13)])
  meta['spei_reference_completeness'].append({'file':str(f),'minimum_finite_references':int(counts.min()),'maximum_finite_references':int(counts.max())})
for new in O.glob('thresholds_*_1961_1990.npz'):
 g=new.name[len('thresholds_'):-len('_1961_1990.npz')]
 old=B/'l2_out'/f'thr_{g}_1961_1990.npz'
 with np.load(new) as a,np.load(old) as z,np.load(B/'china_mask.npz') as m:
  result={'gcm':g}
  for e,name in enumerate(['cf_pv','cf_wind']):
   aa=a['thresholds'][1,e];bb=z[name][:,m['mask'].astype(bool)];good=np.isfinite(aa)&np.isfinite(bb);err=float(np.max(np.abs(aa[good]-bb[good])));result[name+'_max_absolute_error']=err;assert err<1e-7,(g,name,err)
  meta['model_threshold_comparisons'].append(result)
files=list((B/'l1_out/cf').glob('*.nc'))+list((B/'l1_out/spei').glob('spei3_*.nc'))+list((B/'l1_out/spei').glob('spei_ref_*.npz'))+list(Path(_archive_path('cmfd','')).glob('*_196*nc'))
# Explicit CMFD files for all analysis years.
cm=Path(_archive_path('cmfd',''))
files=[f for f in files if not str(f).startswith(str(cm))]
files += [cm/f'{v}_CMFD_V0200_B-01_01dy_010deg_{y}01-{y}12.nc' for y in range(1961,2015) for v in ['srad','temp','wind','pres','shum']]
files += [B/'china_mask.npz',B/'gwl/gwl_windows.csv']
pd.DataFrame([dict(path=str(f),bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f in sorted(set(files))]).to_csv(O/'input_file_manifest.csv',index=False)
meta['code_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [B/'l1_convert.py',B/'l1_hydro.py',B/'l2_risk_gwl.py',B/'l1_hydro_gwl.py',O/'lowtail_analysis.py']}
(O/'reproducibility_audit.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
