"""Recompute tails from daily data. CLI modes are independent process workers.
Fixed calendars, common supports, paired contrasts. No cell/day iid p-values.
"""

import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "processing"))
from archive_paths import archive_path as _archive_path
from pathlib import Path
import os,sys,json,hashlib,time,argparse
import numpy as np
import pandas as pd
import xarray as xr
BASE=Path(os.environ.get('ISIMIP_ANALYSIS_BASE',_archive_path('analysis','')));OUT=Path(os.environ.get('ISIMIP_LOWTAIL_OUT',str(BASE/'lowtail_revision_20261217')))
CMFDROOT=Path(os.environ.get('CMFD_DAILY_ROOT',_archive_path('cmfd','')))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'processing'))
import l1_convert as L1
from l2_risk_gwl import cal_index,REGIONS
M=np.load(BASE/'china_mask.npz');LAT,LON,MASK=M['lat'],M['lon'],M['mask'].astype(bool)
LA,LO=np.meshgrid(LAT,LON,indexing='ij');W=np.cos(np.deg2rad(LA[MASK]));Q=[5,10,20]
SEASONS={'ALL':np.arange(1,13),'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
REG={'CN':np.ones(MASK.sum(),bool),**{k:f(LA,LO)[MASK] for k,f in REGIONS.items()}}
OUT.mkdir(exist_ok=True)

def wmean(v,w=W):
 ok=np.isfinite(v);return float(np.sum(v[ok]*w[ok])/w[ok].sum()) if ok.any() else np.nan

def read_cf(gcm,scenario,y0,y1):
 parts=[];dates=[]
 files=sorted((BASE/'l1_out/cf').glob(gcm+'_historical_*.nc'))
 if scenario!='historical':files+=sorted((BASE/'l1_out/cf').glob(gcm+'_'+scenario+'_*.nc'))
 for f in files:
  with xr.open_dataset(f) as d:
   s=d.sel(time=slice(f'{y0}-01-01',f'{y1}-12-31'))
   if s.time.size:
    assert np.array_equal(s.lat,LAT) and np.array_equal(s.lon,LON)
    parts.append(np.stack([s[v].values[:,MASK] for v in ['cf_pv','cf_wind']]));dates.extend(pd.DatetimeIndex(s.time.values).normalize())
 if not parts:raise ValueError((gcm,scenario,y0,y1,'no fields'))
 vals=np.concatenate(parts,axis=1);dt=pd.DatetimeIndex(dates);order=np.argsort(dt);dt=dt[order];vals=vals[:,order]
 unique=~dt.duplicated();dt=dt[unique];vals=vals[:,unique]
 expected=pd.date_range(f'{y0}-01-01',f'{y1}-12-31');assert dt.equals(expected),(gcm,y0,y1,'incomplete')
 return vals,dt

def thresholds(v,dt,quantiles=Q):
 keys=cal_index(dt);out=np.full((len(quantiles),2,365,v.shape[-1]),np.nan,dtype='float32')
 good=[np.isfinite(v[e]).all(axis=0) for e in range(2)]
 for k in range(365):
  take=np.isin(keys,[(k+i)%365 for i in range(-7,8)])
  for e in range(2):out[:,e,k][:,good[e]]=np.percentile(v[e,take][:,good[e]],quantiles,axis=0)
 return out

def event_metrics(v,dt,thr,valid,identity,water=None,quantiles=Q):
 keys=cal_index(dt);rows=[];annual=[]
 for qi,q in enumerate(quantiles):
  a=v[0]<thr[qi,0,keys];b=v[1]<thr[qi,1,keys];j=a&b
  flags={'p_a':a,'p_b':b,'p_j':j}
  for season,months in SEASONS.items():
   sel=np.isin(dt.month,months);pa,pb,pj=[flags[k][sel].mean(axis=0) for k in flags]
   metrics={'p_a':pa,'p_b':pb,'p_j':pj,'marginal_product':pa*pb,'excess':pj-pa*pb}
   metrics['ratio_ab']=np.divide(pj,pa*pb,out=np.full_like(pj,np.nan),where=pa*pb>0)
   if water is not None:
    h=water[sel];hh=h.sum(axis=0);tt=(j[sel]&h).sum(axis=0);jj=j[sel].sum(axis=0);n=sel.sum()
    qh=np.divide(tt,hh,out=np.full_like(pj,np.nan),where=hh>0);qn=np.divide(jj-tt,n-hh,out=np.full_like(pj,np.nan),where=n-hh>0)
    metrics.update(p_h=hh/n,p_t=tt/n,conditional_rr=np.divide(qh,qn,out=np.full_like(pj,np.nan),where=qn>0))
   for region,rm in REG.items():
    support=valid&rm
    for metric,arr in metrics.items():
     vv=np.where(support,arr,np.nan)
     rows.append(dict(identity,q=q,season=season,region=region,metric=metric,value=wmean(vv),n_valid=int((support&np.isfinite(arr)).sum())))
  for year in np.unique(dt.year):
   take=dt.year==year
   for metric,flag in flags.items():annual.append(dict(identity,q=q,year=int(year),metric=metric,value=wmean(np.where(valid,flag[take].mean(axis=0),np.nan))))
 return rows,annual

def monthly_water(gcm,scenario,dt):
 files=sorted((BASE/'l1_out/spei').glob(f'spei3_{gcm}_{scenario}_*.nc'))
 assert files,(gcm,scenario,'no spei')
 state={}
 for f in files:
  with xr.open_dataset(f) as d:
   sel=d.sel(time=slice(str(dt[0].year),str(dt[-1].year)))
   vals=sel.spei3.values[:,MASK]
   for t,v in zip(pd.DatetimeIndex(sel.time.values),vals):state[(t.year,t.month)]=v
 out=np.stack([state[(t.year,t.month)] for t in dt]);assert np.isfinite(out).all()
 return out< -1

def model(gcm):
 print('START MODEL',gcm,flush=True);rows=[];ann=[]
 hist,ht=read_cf(gcm,'historical',1961,2014);valid=np.isfinite(hist).all(axis=(0,1))
 # Exact common observational support from regridded first-year fields if present.
 support=OUT/'cmfd_valid.npy'
 if support.exists():valid &= np.load(support)
 else:
  with np.load(BASE/'validation/cf_validation_fields.npz') as z:
   valid &= np.isfinite(z['cmfd_pv'][MASK]) & np.isfinite(z['cmfd_wind'][MASK])
 baseline=ht.year<=1990
 ths={}
 for label,select in [('1961_1990',baseline),('1995_2014',ht.year>=1995)]:
  th=thresholds(hist[:,select],ht[select]);ths[label]=th
  print('THRESHOLDS',gcm,label,flush=True)
  np.savez_compressed(OUT/f'thresholds_{gcm}_{label}.npz',thresholds=th)
 th=ths['1961_1990']
 for label,take in [('baseline',baseline),('recent',~baseline)]:
  rr,aa=event_metrics(hist[:,take],ht[take],th,valid,dict(source=gcm,scenario='historical',baseline='1961_1990',window=label));rows+=rr;ann+=aa
 # Distribution quantile maps on common historical periods.
 quant=[]
 for label,take in [('baseline',baseline),('recent',~baseline)]:
  for e,nm in enumerate(['pv','wind']):
   fields=np.nanpercentile(hist[e,take],[5,10,20,50],axis=0)
   for k,q in enumerate([5,10,20,50]):
    for region,rm in REG.items():quant.append(dict(source=gcm,window=label,energy=nm,q=q,region=region,value=wmean(np.where(valid&rm,fields[k],np.nan))))
 pd.DataFrame(quant).to_csv(OUT/f'quantiles_{gcm}.csv',index=False)
 windows=pd.read_csv(BASE/'gwl/gwl_windows.csv');windows=windows[(windows.gcm==gcm)&windows.gwl_level.isin([.5,3.5])]
 pairs=windows.groupby('scenario').filter(lambda a:len(a)==2)
 cache={}
 for r in pairs.itertuples():
  key=(int(r.window_start),int(r.window_end))
  if key not in cache:cache[key]=read_cf(gcm,r.scenario,*key)
  v,dt=cache[key];h=monthly_water(gcm,r.scenario,dt)
  for bl,th in ths.items():
   rr,aa=event_metrics(v,dt,th,valid,dict(source=gcm,scenario=r.scenario,baseline=bl,window=str(r.gwl_level)),h);rows+=rr;ann+=aa
  print('WINDOW',gcm,r.scenario,r.gwl_level,flush=True)
 pd.DataFrame(rows).to_csv(OUT/f'metrics_{gcm}.csv',index=False);pd.DataFrame(ann).to_csv(OUT/f'annual_{gcm}.csv',index=False)
 (OUT/f'DONE_{gcm}').write_text('complete');print('DONE MODEL',gcm,flush=True)

def cmfd_year(y):
 """Convert on native 0.1 degree grid, block-average, then nearest centre.
 No boolean conversion of missing fields into non-events.
 """
 c=CMFDROOT;vals={}
 for var in ['srad','temp','wind','pres','shum']:
  with xr.open_dataset(c/f'{var}_CMFD_V0200_B-01_01dy_010deg_{y}01-{y}12.nc') as ds:
   vals[var]=ds[var].values.astype('float32')
   if var=='temp':lat=ds.lat.values;lon=ds.lon.values;dates=pd.DatetimeIndex(ds.time.values).normalize()
 t=vals['temp'];t=t if np.nanmean(t)>150 else t+273.15
 pv=L1.pv_cf(vals['srad'],t);wd=L1.wind_cf(vals['wind'],vals['pres'],t,vals['shum'])
 bl_lat=lat.reshape(80,5).mean(axis=1);bl_lon=lon.reshape(140,5).mean(axis=1)
 li=np.abs(LAT[:,None]-bl_lat[None,:]).argmin(1);lj=np.abs(LON[:,None]-bl_lon[None,:]).argmin(1)
 def block(v):return v.reshape(len(dates),80,5,140,5).mean(axis=(2,4))[:,li][:,:,lj][:,MASK]
 base=np.stack([block(pv),block(wd)]);variants={}
 for label,gamma in [('pv_gamma0',0.0),('pv_gamma005',-.005)]:variants[label]=block(L1.pv_cf(vals['srad'],t,gamma=gamma))
 tv=t*(1+.608*vals['shum']);rho=vals['pres']/(287.05*tv);dens=np.clip(rho/1.225,.7,1.3)**(1/3)
 for label,k,z0 in [('wind_k15',1.5,.03),('wind_k25',2.5,.03),('wind_z001',2,.01),('wind_z01',2,.1)]:
  lam,cf=L1.build_wind_lut(k=k);veq=vals['wind']*np.log(100/z0)/np.log(10/z0)*dens
  variants[label]=block(np.interp(veq,lam,cf).astype('float32'))
 return base,dates,variants

def obs_build(y0,y1):
 for y in range(y0,y1+1):
  target=OUT/f'cmfd_{y}.npz'
  if target.exists():
   with np.load(target) as z:complete='wind_k15' in z.files
   if complete:print('CACHED',y,flush=True);continue
  v,dt,variants=cmfd_year(y);np.savez_compressed(target,values=v,time=dt.values,**variants)
  if y==1961:np.save(OUT/'cmfd_valid.npy',np.isfinite(v).all(axis=(0,1)))
  print('BUILT',y,flush=True)
 print('BUILD DONE',y0,y1,flush=True)

def obs():
 assert all((OUT/f'cmfd_{y}.npz').exists() for y in range(1961,2015))
 vals=[];dates=[]
 for y in range(1961,2015):
  with np.load(OUT/f'cmfd_{y}.npz') as z:vals.append(z['values']);dates.extend(z['time'])
 v=np.concatenate(vals,axis=1);dt=pd.DatetimeIndex(dates);valid=np.isfinite(v).all(axis=(0,1));np.save(OUT/'cmfd_valid.npy',valid)
 print('CMFD VALID',valid.sum(),flush=True)
 a=dt.year<=1990;th=thresholds(v[:,a],dt[a]);rows=[];ann=[]
 for label,take in [('baseline',a),('recent',~a)]:
  rr,aa=event_metrics(v[:,take],dt[take],th,valid,dict(source='CMFD',scenario='historical',baseline='1961_1990',window=label));rows+=rr;ann+=aa
 quant=[]
 for label,take in [('baseline',a),('recent',~a)]:
  for e,nm in enumerate(['pv','wind']):
   fields=np.nanpercentile(v[e,take],[5,10,20,50],axis=0)
   for k,q in enumerate([5,10,20,50]):
    for region,rm in REG.items():quant.append(dict(source='CMFD',window=label,energy=nm,q=q,region=region,value=wmean(np.where(valid&rm,fields[k],np.nan))))
 pd.DataFrame(quant).to_csv(OUT/'quantiles_CMFD.csv',index=False)
 pd.DataFrame(rows).to_csv(OUT/'metrics_CMFD.csv',index=False);pd.DataFrame(ann).to_csv(OUT/'annual_CMFD.csv',index=False)
 # Align recent period's monthly location, then both location and scale.
 adjusted=v.copy();standard=v.copy();locscale=[]
 for mo in range(1,13):
  ia=a&(dt.month==mo);ib=(~a)&(dt.month==mo)
  m0=np.nanmean(v[:,ia],axis=1);m1=np.nanmean(v[:,ib],axis=1)
  s0=np.nanstd(v[:,ia],axis=1);s1=np.nanstd(v[:,ib],axis=1)
  adjusted[:,ib]=v[:,ib]-m1[:,None]+m0[:,None]
  scale=np.divide(s0,s1,out=np.ones_like(s0),where=s1>0)
  standard[:,ib]=(v[:,ib]-m1[:,None])*scale[:,None]+m0[:,None]
  for e,nm in enumerate(['pv','wind']):locscale.append(dict(month=mo,energy=nm,mean_base=wmean(np.where(valid,m0[e],np.nan)),mean_recent=wmean(np.where(valid,m1[e],np.nan)),sd_base=wmean(np.where(valid,s0[e],np.nan)),sd_recent=wmean(np.where(valid,s1[e],np.nan))))
 ar=[]
 for label,vv in [('raw',v),('location_aligned',adjusted),('location_scale_aligned',standard)]:
  rr,_=event_metrics(vv[:,~a],dt[~a],th,valid,dict(source='CMFD',scenario='historical',baseline='1961_1990',window=label));ar+=rr
 pd.DataFrame(ar).to_csv(OUT/'location_scale_CMFD.csv',index=False);pd.DataFrame(locscale).to_csv(OUT/'location_scale_moments.csv',index=False)
 del adjusted,standard
 cr=[]
 for label in ['pv_gamma0','pv_gamma005','wind_k15','wind_k25','wind_z001','wind_z01']:
  energy=0 if label.startswith('pv') else 1;vv=v.copy()
  parts=[]
  for y in range(1961,2015):
   with np.load(OUT/f'cmfd_{y}.npz') as z:parts.append(z[label])
  vv[energy]=np.concatenate(parts);del parts
  tt=thresholds(vv[:,a],dt[a],quantiles=[10])
  for window,take in [('baseline',a),('recent',~a)]:
   rr,_=event_metrics(vv[:,take],dt[take],tt,valid,dict(source='CMFD',scenario='historical',baseline='1961_1990',window=window,conversion=label),quantiles=[10]);cr+=rr
  print('CONVERSION',label,flush=True)
 pd.DataFrame(cr).to_csv(OUT/'conversion_CMFD.csv',index=False)
 (OUT/'DONE_CMFD').write_text('complete');print('DONE CMFD',flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--gcm');ap.add_argument('--y0',type=int);ap.add_argument('--y1',type=int);args=ap.parse_args()
 if args.mode=='obs':obs()
 elif args.mode=='model':model(args.gcm)
 elif args.mode=='build':obs_build(args.y0,args.y1)
