"""Exact unordered inter-chain PT C2; bounded blocks, no sampling, no fastmath.

Cache method identities deliberately exclude reporting/export code and task order.
Numba is optional: the same scalar kernel remains correct without it (very slow).
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_v]='1'
import math, hashlib, json
import numpy as np
from unified_structure import SETTINGS, sphere_geometry, chain_directors, bending
try:
    from numba import njit
    ACCELERATOR='numba_no_fastmath'
except ImportError:
    ACCELERATOR='python_scalar_fallback'
    def njit(**kwargs):
        return lambda f:f

METHOD=dict(version='exact_interchain_pt_v1',chain_length=30,pairs='i<j; i//30 != j//30',
            bin_width=2.,minimum_bin_max=120.,antipodal_denominator_min=1e-10,
            common_lo=4.,common_hi=10.,accumulation='float64_sum_int64_count',fastmath=False)
METHOD_ID=hashlib.sha256(json.dumps(METHOD,sort_keys=True).encode()).hexdigest()
RG_ID='raw_xyz_chain_centroid_Rg2_mean_chain_ratio_Lc_3D_v1'
BG_ID='directed_PT_adjacent_acos_0_pi_sum_angle2_over_arc_over_total_arc_v1'

@njit(cache=True,fastmath=False)
def pair_block(u,t,R,i0,i1,j0,j1,nbins):
    sums=np.zeros(nbins,np.float64);counts=np.zeros(nbins,np.int64)
    candidate=0;excluded=0
    for i in range(i0,i1):
        for j in range(max(i+1,j0),j1):
            if i//30==j//30:continue
            candidate+=1
            dot=u[i,0]*u[j,0]+u[i,1]*u[j,1]+u[i,2]*u[j,2]
            dot=min(1.,max(-1.,dot));den=1.+dot
            if den<=1e-10:
                excluded+=1;continue
            s=R*math.acos(dot)
            proj=(t[j,0]*u[i,0]+t[j,1]*u[i,1]+t[j,2]*u[i,2])/den
            d=0.
            for k in range(3):d+=t[i,k]*(t[j,k]-proj*(u[j,k]+u[i,k]))
            c=min(1.,max(-1.,2*d*d-1.))
            b=min(nbins-1,int(s/2.))
            sums[b]+=c;counts[b]+=1
    return sums,counts,candidate,excluded

def field(x):
    u,R,_=sphere_geometry(x,SETTINGS)
    return u,chain_directors(u,30,SETTINGS),float(R)

def conformation(x):
    a=np.asarray(x,dtype=np.float64).reshape(-1,30,3)
    rg2=np.mean(np.sum((a-a.mean(axis=1)[:,None,:])**2,axis=2),axis=1)
    lc=np.linalg.norm(np.diff(a,axis=1),axis=2).sum(axis=1)
    if np.any(lc<=0):raise ValueError('Nonpositive chain contour length')
    chain=np.column_stack((rg2,np.sqrt(rg2),lc,rg2/lc**2))
    return dict(Rg2=float(rg2.mean()),Lc=float(lc.mean()),Rg2_over_Lc2=float(chain[:,3].mean())),chain

def blocks(n,block_size):
    for i in range(0,n,block_size):
        for j in range(i,n,block_size):
            yield i,min(i+block_size,n),j,min(j+block_size,n)

def exact(u,t,R,block_size=256,state=None,checkpoint=None):
    nbins=max(60,int(math.ceil(math.pi*R/2.)))
    sums=np.zeros(nbins,np.float64);counts=np.zeros(nbins,np.int64)
    start=candidate=excluded=0
    if state is not None:
        if state['block_size']!=block_size or state['nbins']!=nbins:raise ValueError('checkpoint layout mismatch')
        start=state['next_block'];candidate=state['candidate'];excluded=state['excluded']
        sums[:]=state['sums'];counts[:]=state['counts']
    total=((len(u)+block_size-1)//block_size)
    total=total*(total+1)//2
    for b,args in enumerate(blocks(len(u),block_size)):
        if b<start:continue
        a,c,n,e=pair_block(u,t,R,*args,nbins)
        sums+=a;counts+=c;candidate+=int(n);excluded+=int(e)
        if checkpoint:checkpoint(dict(block_size=block_size,nbins=nbins,next_block=b+1,total_blocks=total,
            sums=sums.tolist(),counts=counts.tolist(),candidate=candidate,excluded=excluded))
    expected=len(u)*(len(u)-30)//2
    if candidate!=expected or int(counts.sum())+excluded!=candidate:raise ValueError('pair coverage failure')
    common_sum=float(sums[2:5].sum());common_count=int(counts[2:5].sum())
    return dict(sums=sums.tolist(),counts=counts.tolist(),candidate_pairs=candidate,
                valid_pairs=int(counts.sum()),excluded_pairs=excluded,nbins=nbins,
                common_sum=common_sum,common_pair_count=common_count,
                C2_common=common_sum/common_count if common_count else None,
                bin_width=2.,status='ok',method_id=METHOD_ID)
