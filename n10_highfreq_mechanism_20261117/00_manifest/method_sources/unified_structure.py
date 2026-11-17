"""Sampled inter-chain PT nematic correlation and directed geodesic bending.
No defect-field smoothing or merging; directors come from the pinned core.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reproducibility/core'))
from sphere_nematic_parallel import Settings,sphere_geometry,chain_directors,parallel_transport
SETTINGS=Settings(chain_length=30,director_source='chains',smooth_k=0)
BINS=np.arange(0.,122.,2.)
PAIR_BUDGET=50000
SEED=20261023
SUMMARY_RANGE=(4.,10.)

def pairs(n,budget,seed):
    rng=np.random.default_rng(seed);ii=[];jj=[];left=budget
    while left:
        a=rng.integers(0,n,size=left+max(100,left//10));b=rng.integers(0,n,size=len(a));ok=a//30!=b//30
        a=a[ok][:left];b=b[ok][:left];ii.extend(a);jj.extend(b);left-=len(a)
    return np.array(ii),np.array(jj)

def pair_observations(u,d,R,i,j):
    dot=np.clip(np.einsum('ij,ij->i',u[i],u[j]),-1,1);valid=(1+dot)>1e-10
    i,j=i[valid],j[valid];s=R*np.arccos(dot[valid])
    transported=parallel_transport(d[j],u[j],u[i]);v=2*np.einsum('ij,ij->i',d[i],transported)**2-1
    return s,np.clip(v,-1,1),int((~valid).sum())

def bending(u,d,R):
    a=u.reshape(-1,30,3);v=d.reshape(-1,30,3)
    x=a[:,:-1].reshape(-1,3);y=a[:,1:].reshape(-1,3)
    first=v[:,:-1].reshape(-1,3);second=v[:,1:].reshape(-1,3)
    pt=parallel_transport(second,y,x)
    # Directed tangent rotation [0,pi], never the nematic modulo-pi branch.
    angle=np.arccos(np.clip(np.einsum('ij,ij->i',first,pt),-1,1))
    ell=R*np.arccos(np.clip(np.einsum('ij,ij->i',x,y),-1,1))
    if np.any(ell<=1e-12):raise ValueError('Zero adjacent geodesic length')
    num=np.sum(angle**2/ell);den=ell.sum()
    return dict(Bg=float(num/den),bending_numerator=float(num),arc_length_total=float(den),adjacent_intervals=len(ell),max_directed_turn=float(angle.max()))

def measure_structure(x,seed=SEED,budget=PAIR_BUDGET):
    start=time.perf_counter();u,R,_=sphere_geometry(x,SETTINGS);d=chain_directors(u,30,SETTINGS)
    i,j=pairs(len(x),budget,seed);s,c,invalid=pair_observations(u,d,R,i,j)
    count=np.histogram(s,BINS)[0];total=np.histogram(s,BINS,weights=c)[0]
    curve=np.divide(total,count,out=np.full(len(count),np.nan),where=count>0)
    common=(s>=SUMMARY_RANGE[0])&(s<SUMMARY_RANGE[1])
    row=dict(R=R,C2_common=float(c[common].mean()) if common.any() else None,common_pairs=int(common.sum()),pair_budget=budget,valid_pairs=len(c),ambiguous_PT_pairs=invalid,pair_seed=seed,seconds=time.perf_counter()-start,**bending(u,d,R))
    bins=[dict(bin=k,s_lo=float(BINS[k]),s_hi=float(BINS[k+1]),s_over_R=float((BINS[k]+BINS[k+1])/2/R),C2=float(curve[k]),valid_pairs=int(count[k])) for k in range(len(count))]
    return row,bins
