"""nchain10 only: original intrinsic Q distortion integrals and defect polarity fits.
Run py -3.13 pairing_field_mechanism.py --workers 4
Unchanged historical interchain Q/FE code is pinned in pairing_field_support/.
New Gaussian sigma1.5 ring texture polarity is separately labelled, not Frank Q.
"""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,json,time,argparse,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parents[1];OUT=ROOT/'pairing_mechanism_20261115';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'pairing_field_support/src'))
import unified_surface_frank as frank
from unified_exact_kernel import field as original_geometry
import sphere_spectral_effective as reader
import sphere_collective_correlation as collective

def norm(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def basis(q):
 e=np.eye(3)[np.argmin(abs(q),axis=-1)];e-=np.sum(e*q,axis=-1)[...,None]*q;e=norm(e);return e,np.cross(q,e)
def exponential(q,v,R):
 a=np.linalg.norm(v,axis=-1,keepdims=True)/R;return np.cos(a)*q+np.sinc(a/np.pi)*v/R

def gaussian_field(pos,qs,R):
 xyz=pos.reshape(-1,3);u=norm(xyz);d=np.empty_like(pos);d[:,0]=pos[:,1]-pos[:,0];d[:,-1]=pos[:,-1]-pos[:,-2];d[:,1:-1]=(pos[:,2:]-pos[:,:-2])/2;d=d.reshape(-1,3);d=norm(d-(d*u).sum(1)[:,None]*u)
 e,f=basis(qs);a,b,S,_,valid=collective.reconstruct_q(u,d,R,qs,e,f,cKDTree(qs),1.5);angle=.5*np.arctan2(b,a);n=np.cos(angle)[:,None]*e+np.sin(angle)[:,None]*f;return n,S,valid

def ring_polarity(pos,defects,R):
 e,f=basis(defects);angles=np.arange(24)*2*np.pi/24;dist=R*np.arccos(np.clip(defects@defects.T,-1,1));np.fill_diagonal(dist,np.inf);radii=np.minimum(1.5,.4*dist.min(1));v=radii[:,None,None]*(np.cos(angles)[None,:,None]*e[:,None,:]+np.sin(angles)[None,:,None]*f[:,None,:]);qs=exponential(defects[:,None,:],v,R);n,S,valid=gaussian_field(pos,qs.reshape(-1,3),R);n=n.reshape(4,24,3);S=S.reshape(4,24);valid=valid.reshape(4,24);transported=collective.pt(n,qs,defects[:,None,:]);cx=np.sum(transported*e[:,None,:],axis=-1);sy=np.sum(transported*f[:,None,:],axis=-1);z=(cx+1j*sy)**2;fit=np.mean(z*np.exp(-1j*angles)[None,:],axis=1);wind=np.angle(np.roll(z,-1,axis=1)*np.conj(z)).sum(1)/(2*np.pi);coh=abs(fit);psi=np.angle(fit);p=np.cos(psi)[:,None]*e+np.sin(psi)[:,None]*f
 rows=[]
 for i in range(4):
  status='VALID_PHASE_FIT'
  if radii[i]<.5:status='RING_UNDER_RESOLVED_OR_OVERLAPPING'
  elif not valid[i].all() or np.any(S[i]<1e-4):status='INVALID_Q_ON_RING'
  elif abs(wind[i]-1)>.1:status='RING_NOT_ISOLATED_PLUS_HALF_TEXTURE'
  elif coh[i]<.5:status='LOW_PHASE_COHERENCE'
  rows.append(dict(defect_index=i,ring_radius=radii[i],ring_winding=wind[i],phase_coherence=coh[i],ring_mean_S=np.nanmean(S[i]),polarity_status=status,px=p[i,0],py=p[i,1],pz=p[i,2],qx=defects[i,0],qy=defects[i,1],qz=defects[i,2]))
 return rows

def process(case,limit=None):
 run=Path(case['run']);F=case['F'];R=case['R'];dest=OUT/f'F_{F:g}';dest.mkdir(exist_ok=True);stats=[];pol=[];start=time.time();counts=np.loadtxt(run/'defect_results.dat',skiprows=1);ids=np.flatnonzero((np.arange(len(counts))>=len(counts)//4)&(counts[:,1]==4)&(counts[:,2]==0))
 if limit is not None:ids=ids[:limit]
 for k in ids:
  step=int(counts[k,0]);pos,data,_,_=reader.read_xyz(run/'defect_out'/f'defect_out-{step:010d}.xyz',10);defs=norm(data[data[:,0]==2,1:]);assert len(defs)==4
  u,t,RR=original_geometry(pos.reshape(-1,3));Q,S,_,_,_=frank.local_q(u,t,RR);der=frank.derivative(u,Q,RR);ok=der['valid'];area=der['area'];valid_area=float(area[ok].sum());splay=float(np.sum(area[ok]*der['splay_squared'][ok]));bend=float(np.sum(area[ok]*der['bend_squared'][ok]));row=dict(F=F,step=step,R=RR,integral_splay2=splay,integral_bend2=bend,valid_area=valid_area,total_area=float(area.sum()),valid_area_fraction=valid_area/area.sum(),mean_splay2=splay/valid_area if valid_area else np.nan,mean_bend2=bend/valid_area if valid_area else np.nan,faces=len(ok),valid_faces=int(ok.sum()),excluded_winding_faces=int(np.sum(der['reason']==4)),excluded_low_S_faces=int(np.sum(der['reason']==2)),Q_method=frank.METHOD_ID,run=str(run));stats.append(row)
  for row in ring_polarity(pos,defs,RR):row.update(F=F,step=step,run=str(run));pol.append(row)
 pd.DataFrame(stats).to_csv(dest/'field_integrals.txt',sep='\t',index=False);pd.DataFrame(pol).to_csv(dest/'defect_polarity.txt',sep='\t',index=False)
 return dict(F=F,frames=len(stats),seconds=time.time()-start,output=str(dest))

def tests():
 # Analytic azimuthal and meridional director fields; finite-element error away from poles.
 u,e,f=collective.grid(64,128);R=5.175;t=np.arccos(u[:,2]);ep=np.column_stack((-u[:,1],u[:,0],np.zeros(len(u))));ep=norm(ep);et=np.cross(ep,u);reports={}
 for name,n in [('meridian',et),('azimuth',ep)]:
  Q=2*n[:,:,None]*n[:,None,:]-(np.eye(3)[None,:,:]-u[:,:,None]*u[:,None,:]);d=frank.derivative(u,Q,R);theta=np.arccos(d['centers'][:,2]);valid=d['valid']&(theta>.45)&(theta<np.pi-.45);expected=(1/np.tan(theta)/R)**2;active=d['splay_squared'] if name=='meridian' else d['bend_squared'];zero=d['bend_squared'] if name=='meridian' else d['splay_squared'];reports[name]=dict(max_zero_error=float(np.max(zero[valid])),median_relative_error=float(np.median(abs(active[valid]-expected[valid])/(expected[valid]+1e-6))))
  assert reports[name]['max_zero_error']<.001
  assert reports[name]['median_relative_error']<.06
 phi=np.arange(24)*2*np.pi/24;psi=.74;z=np.exp(1j*(phi+psi));fit=np.mean(z*np.exp(-1j*phi));assert abs(np.angle(fit)-psi)<1e-14;reports['ideal_plus_half_phase_error']=float(abs(np.angle(fit)-psi));(OUT/'field_selftest.json').write_text(json.dumps(reports,indent=2));return reports

def aggregate():
 fields=pd.concat([pd.read_csv(p,sep='\t') for p in OUT.glob('F_*/field_integrals.txt')],ignore_index=True);pol=pd.concat([pd.read_csv(p,sep='\t') for p in OUT.glob('F_*/defect_polarity.txt')],ignore_index=True);fields.sort_values(['F','step']).to_csv(OUT/'field_integrals.txt',sep='\t',index=False);pol.sort_values(['F','step','defect_index']).to_csv(OUT/'defect_polarity.txt',sep='\t',index=False)
 return dict(frames=len(fields),polarities=len(pol),polarity_status=pol.polarity_status.value_counts().to_dict())

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--benchmark',action='store_true');p.add_argument('--aggregate-only',action='store_true');args=p.parse_args();print(tests(),flush=True)
 cases=[c for c in json.loads((BASE/'collective_C2_all_retained_frames/all_cases.json').read_text()) if c['nchain']==10 and c['status']=='COMPLETE']
 if args.benchmark:print(process(next(c for c in cases if c['F']==5),3),flush=True)
 elif not args.aggregate_only:
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
   for f in as_completed([pool.submit(process,c) for c in cases]):print(f.result(),flush=True)
 if not args.benchmark:print(aggregate(),flush=True)
 (OUT/'field_method.json').write_text(json.dumps(dict(integrals=frank.METHOD,integral_Q='existing interchain radius3 Q; own chain excluded; >=3 beads and2 distinctchains; intrinsic spherical FE',polarity='Gaussian sigma1.5; 24 ring points; radius min(1.5,0.4 nearest defect distance); fit exp(i(2theta-phi)); valid allring Q,S>=1e-4,winding+1,coherence>=0.5,radius>=0.5',polarity_limitation='Operational ideal-texture phase-fit axis, not unique polarity for strongly distorted fields; winding/coherence flags cannot remove all fit bias; actual motion measured independently',polarity_reference='A. J. H. Vromans and L. Giomi, Orientational properties of nematic disclinations, Soft Matter12,6490-6495 (2016); DOI10.1039/C6SM01146B',scope='exactly4 original plus and0minus; all frames retained after first25%; no identification changes; distortion integrals not Frank free energy; variable valid area retained'),indent=2))

 if not args.benchmark:
  import hashlib
  ff=pd.read_csv(OUT/'field_integrals.txt',sep='\t');pp=pd.read_csv(OUT/'defect_polarity.txt',sep='\t');assert not ff.duplicated(['F','step']).any();assert len(pp)==4*len(ff);assert np.isfinite(ff[['integral_splay2','integral_bend2','valid_area']]).all().all();assert ff.valid_area_fraction.between(0,1).all()
  manifest=json.loads((ROOT/'pairing_field_support/source_manifest.json').read_text());assert all(hashlib.sha256(Path(v['local']).read_bytes()).hexdigest()==v['sha256'] for v in manifest)
  verify=dict(frames=len(ff),F_count=ff.F.nunique(),polarities=len(pp),polarity_status=pp.polarity_status.value_counts().to_dict(),valid_area_fraction_range=[ff.valid_area_fraction.min(),ff.valid_area_fraction.max()],pinned_source_hashes_verified=True,analytic_tests=json.loads((OUT/'field_selftest.json').read_text()))
  (OUT/'field_verification.json').write_text(json.dumps(verify,indent=2))
