"""Independent inter-chain 2D nematic order. Never modifies defect directions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
import numpy as np
from scipy.spatial import cKDTree
from unified_exact_kernel import field,njit

METHOD=dict(version='interchain_local_Q_v1',chain_length=30,sigma=1.,r_loc=3.,
 neighborhood='geodesic closed ball at every bead; exclude entire center chain; equal bead weights',
 Q='mean(2 vv^T-I_2) after shortest-geodesic parallel transport',
 S='positive eigenvalue sqrt(Q11^2+Q12^2); zero is valid',
 minimum_neighbors=3,minimum_distinct_chains=2,low_occupancy_neighbors=10,
 low_occupancy_chains=3,distribution_edges=np.linspace(0,1,21).tolist(),
 defect_distance_edges=[0,2,4,6,8,10,14,20,'inf'],
 interpretation='structural measurement only, not Frank energy or defect-field smoothing')
METHOD_ID=hashlib.sha256(json.dumps(METHOD,sort_keys=True).encode()).hexdigest()

@njit(cache=True,fastmath=False)
def accumulate(u,t,indices,offsets):
 n=len(u);S=np.full(n,np.nan);neighbors=np.zeros(n,np.int64);chains=np.zeros(n,np.int64);invalid=np.zeros(n,np.int64)
 for i in range(n):
  # A stable arbitrary orthonormal frame; eigenvalue is gauge invariant.
  a=np.argmin(np.abs(u[i]));e=np.zeros(3);e[a]=1.;e-=u[i]*u[i,a];e/=np.sqrt(np.sum(e*e));f=np.cross(u[i],e)
  q1=0.;q2=0.;last_chain=-1
  for k in range(offsets[i],offsets[i+1]):
   j=indices[k]
   if j//30==i//30:continue
   den=1+np.dot(u[i],u[j])
   if den<=1e-10:invalid[i]+=1;continue
   v=t[j]-np.dot(t[j],u[i])/den*(u[j]+u[i])
   x=np.dot(v,e);y=np.dot(v,f);norm=x*x+y*y
   if norm<=1e-20:invalid[i]+=1;continue
   # Normalization corrects roundoff only, not a directional average.
   q1+=(x*x-y*y)/norm;q2+=2*x*y/norm;neighbors[i]+=1
   if j//30!=last_chain:chains[i]+=1;last_chain=j//30
  if neighbors[i]>=3 and chains[i]>=2:S[i]=min(1.,np.sqrt(q1*q1+q2*q2)/neighbors[i])
 return S,neighbors,chains,invalid

def local_field(u,t,R):
 if 3/R>=np.pi:raise ValueError('Neighborhood reaches antipodal transport singularity')
 hood=cKDTree(u).query_ball_point(u,2*np.sin(3/(2*R)),workers=1,return_sorted=True)
 offsets=np.r_[0,np.cumsum([len(h) for h in hood])].astype(np.int64)
 indices=np.concatenate(hood).astype(np.int64)
 return accumulate(u,t,indices,offsets)

def measure(x,defects=None):
 u,t,R=field(x);S,n,c,bad=local_field(u,t,R);ok=np.isfinite(S)
 hist=np.histogram(S[ok],METHOD['distribution_edges'])[0]
 occ=[]
 for lo,hi in [(0,3),(3,5),(5,10),(10,20),(20,40),(40,1000000)]:
  m=(n>=lo)&(n<hi);v=m&ok
  occ.append(dict(neighbors_lo=lo,neighbors_hi=hi,centers=int(m.sum()),valid=int(v.sum()),S_sum=float(S[v].sum()),distinct_chains_sum=int(c[m].sum())))
 profile=[];conditional='missing_cached_defects'
 if defects is not None and len(defects):
  d=np.asarray([[z[k] for k in ('x','y','z')] for z in defects]);d/=np.linalg.norm(d,axis=1)[:,None]
  q=np.asarray([z['double_charge'] for z in defects]);_,idx=cKDTree(d).query(u,workers=1)
  r=R*np.arccos(np.clip(np.einsum('ij,ij->i',u,d[idx]),-1,1));edges=np.array([0,2,4,6,8,10,14,20,np.inf]);b=np.searchsorted(edges,r,side='right')-1
  for charge in np.unique(q):
   for k in range(8):
    m=(q[idx]==charge)&(b==k);v=m&ok
    profile.append(dict(double_charge=int(charge),distance_bin=k,centers=int(m.sum()),valid=int(v.sum()),S_sum=float(S[v].sum()),neighbors_sum=int(n[m].sum()),distinct_chains_sum=int(c[m].sum()),low_occupancy=int((m&((n<10)|(c<3))).sum())))
  assert sum(z['centers'] for z in profile)==len(x)
  conditional='ok'
 return dict(status='ok',R=R,centers=len(x),valid_centers=int(ok.sum()),missing_centers=int((~ok).sum()),
  insufficient_neighbors=int((n<3).sum()),insufficient_chains=int((c<2).sum()),
  S_loc=float(S[ok].mean()) if ok.any() else None,S_sum=float(S[ok].sum()),S2_sum=float(np.sum(S[ok]**2)),
  neighbors_sum=int(n.sum()),distinct_chains_sum=int(c.sum()),low_occupancy=int(((n<10)|(c<3)).sum()),
  PT_excluded=int(bad.sum()),distribution=hist.tolist(),occupancy=occ,profile=profile,conditional_status=conditional,
  definition_id=METHOD_ID)
