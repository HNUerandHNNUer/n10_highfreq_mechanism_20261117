# -*- coding: utf-8 -*-
"""All retained XYZ frames, collective spatial nematic C2; not intrachain persistence.
Run: py -3.13 sphere_collective_correlation.py --all --workers 8
Default: process the folder containing this script. --all processes seven radii.
Original spectral reader supplies discovery, alias handling, type=1 and chain order.
1e crossing is descriptive at sigma=1.5, not a modulus. No exponential fitting.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import json,csv,hashlib,argparse,importlib.util,traceback,time,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
BASE=Path(r'E:/1/7.9.2025/3000/phi_0.7/number of defects/new')
GROUPS={10:'nchain10/again',30:'nchain30_gpu4/again',50:'nchain50',100:'nchain100_run/again',150:'nchain150_run',200:'nchain200_run',300:'nchain300'}
CONFIG=dict(pair_seed=20261114,n_pairs_requested=1000000,angular_bins=60,only_numerical_zero_S_threshold=1e-12,min_valid_pair_draws_per_bin_frame=100,min_frames_per_bin=1)
NAME='collective_C2_all_retained_frames'
def reader():
    path=BASE/'nchain10/again/sphere_spectral_effective.py'
    spec=importlib.util.spec_from_file_location('original_reader',path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def pt(v,a,b):
    return v - (np.einsum('...i,...i->...',v,b)/(1+np.einsum('...i,...i->...',a,b)))[...,None]*(a+b)


def grid(nlat,nlon):
    z,p=np.meshgrid(-1+(np.arange(nlat)+.5)*2/nlat,
                    -np.pi+(np.arange(nlon)+.5)*2*np.pi/nlon,indexing='ij')
    q=np.stack((np.sqrt(1-z*z)*np.cos(p),np.sqrt(1-z*z)*np.sin(p),z),-1).reshape(-1,3)
    e1=np.stack((-np.sin(p),np.cos(p),np.zeros_like(p)),-1).reshape(-1,3)
    return q,e1,np.cross(q,e1)


def reconstruct_q(u,d,radius,q,e1,e2,tree,sigma):
    # Formula is verbatim algebra of original field(), except retaining a/b.
    ids=tree.query_ball_point(u,2*np.sin(min(3*sigma/radius,np.pi-1e-6)/2),workers=1)
    counts=np.fromiter((len(a) for a in ids),dtype=np.intp,count=len(ids))
    j=np.repeat(np.arange(len(u)),counts); i=np.concatenate(ids).astype(np.intp,copy=False)
    uj,dj,qi=u[j],d[j],q[i]
    dot=np.einsum('ij,ij->i',uj,qi)
    w=np.exp(-.5*(radius*np.arccos(np.clip(dot,-1,1))/sigma)**2)
    factor=np.einsum('ij,ij->i',dj,qi)/(1+dot)
    x=np.einsum('ij,ij->i',dj,e1[i])-factor*np.einsum('ij,ij->i',uj,e1[i])
    y=np.einsum('ij,ij->i',dj,e2[i])-factor*np.einsum('ij,ij->i',uj,e2[i])
    den=np.bincount(i,weights=w,minlength=len(q));den2=np.bincount(i,weights=w*w,minlength=len(q))
    with np.errstate(invalid='ignore',divide='ignore'):
        a=np.bincount(i,weights=w*(x*x-y*y),minlength=len(q))/den
        b=np.bincount(i,weights=w*2*x*y,minlength=len(q))/den
        neff=den**2/den2
    order=np.clip(np.hypot(a,b),0,1)
    mask=(neff>=5)&(np.bincount(i,minlength=len(q))>=5)&np.isfinite(order)
    order[~mask]=np.nan
    return a,b,order,neff,mask


def build_pair_bank(q,e1,e2):
    rng=np.random.default_rng(CONFIG['pair_seed'])
    i=rng.integers(len(q),size=CONFIG['n_pairs_requested'],dtype=np.int32)
    j=rng.integers(len(q),size=len(i),dtype=np.int32)
    dot=np.einsum('ij,ij->i',q[i],q[j])
    valid=(i!=j)&((1+dot)>1e-10)
    i,j,dot=i[valid],j[valid],dot[valid]
    theta=np.arccos(np.clip(dot,-1,1))
    edges=np.linspace(0,np.pi,CONFIG['angular_bins']+1)
    bins=np.searchsorted(edges,theta,side='right')-1
    transported=pt(e1[i],q[i],q[j])
    c=np.einsum('ij,ij->i',transported,e1[j]);s=np.einsum('ij,ij->i',transported,e2[j])
    cos2g=c*c-s*s;sin2g=2*c*s
    return dict(i=i,j=j,theta=theta,bins=bins.astype(np.int8),cos2g=cos2g,sin2g=sin2g,edges=edges)


def geometry_checks(q,e1,e2,bank):
    t=np.linspace(.001,np.pi-.01,61)
    a=np.broadcast_to([1.,0.,0.],(len(t),3));b=np.column_stack((np.cos(t),np.sin(t),np.zeros(len(t))))
    v=np.broadcast_to([0.,1.,0.],(len(t),3));expected=np.column_stack((-np.sin(t),np.cos(t),np.zeros(len(t))))
    err=float(np.max(np.abs(pt(v,a,b)-expected)))
    assert err<1e-10
    rng=np.random.default_rng(123);ix=rng.integers(len(bank['i']),size=2000)
    i,j=bank['i'][ix],bank['j'][ix];alpha=rng.uniform(-np.pi,np.pi,len(ix));beta=rng.uniform(-np.pi,np.pi,len(ix))
    vi=np.cos(alpha)[:,None]*e1[i]+np.sin(alpha)[:,None]*e2[i]
    vj=np.cos(beta)[:,None]*e1[j]+np.sin(beta)[:,None]*e2[j]
    direct=2*np.einsum('ij,ij->i',pt(vi,q[i],q[j]),vj)**2-1
    ai,bi=np.cos(2*alpha),np.sin(2*alpha);aj,bj=np.cos(2*beta),np.sin(2*beta)
    c,s=bank['cos2g'][ix],bank['sin2g'][ix]
    fast=(ai*c-bi*s)*aj+(ai*s+bi*c)*bj
    fast_error=float(np.max(np.abs(fast-direct)))
    assert fast_error<1e-10
    reverse=pt(pt(vi,q[i],q[j]),q[j],q[i])
    reverse_error=float(np.max(np.abs(reverse-vi)));assert reverse_error<1e-10
    # A vector transported along the same minor great circle compares perfectly.
    parallel_c2=2*np.einsum('ij,ij->i',pt(v,a,b),expected)**2-1
    assert np.max(abs(parallel_c2-1))<1e-10
    return dict(equatorial_great_circle_vector_max_error=err,
                complex_Q_vs_explicit_vector_PT_max_error=fast_error,
                inverse_PT_max_error=reverse_error,
                transported_texture_C2_max_deviation=float(np.max(abs(parallel_c2-1))),
                head_tail_invariance='C2 formula uses double angles, invariant to either director sign',
                equal_area_cell_solid_angle=4*np.pi/len(q))


def correlate(a,b,mask,bank):
    order=np.hypot(a,b)
    mask=mask&np.isfinite(order)&(order>CONFIG['only_numerical_zero_S_threshold'])
    ca=np.divide(a,order,out=np.zeros_like(a),where=mask)
    sb=np.divide(b,order,out=np.zeros_like(b),where=mask)
    i,j=bank['i'],bank['j'];valid=mask[i]&mask[j]
    c,s=bank['cos2g'],bank['sin2g']
    values=(ca[i]*c-sb[i]*s)*ca[j]+(ca[i]*s+sb[i]*c)*sb[j]
    nb=CONFIG['angular_bins'];bins=bank['bins']
    count=np.bincount(bins[valid],minlength=nb)
    sums=np.bincount(bins[valid],weights=values[valid],minlength=nb)
    tsum=np.bincount(bins[valid],weights=bank['theta'][valid],minlength=nb)
    with np.errstate(invalid='ignore',divide='ignore'):
        mean=sums/count;theta=tsum/count
    mean[count<CONFIG['min_valid_pair_draws_per_bin_frame']]=np.nan
    halves=[]
    for section in (slice(None,len(i)//2),slice(len(i)//2,None)):
        ok=valid[section];bb=bins[section]
        cc=np.bincount(bb[ok],minlength=nb);ss=np.bincount(bb[ok],weights=values[section][ok],minlength=nb)
        with np.errstate(invalid='ignore',divide='ignore'): halves.append(ss/cc)
    return mean,count,theta,np.asarray(halves),float(mask.mean()),int(np.sum((order<=1e-12)&np.isfinite(order)))


def first_crossing(theta,correlation,nframes,radius):
    threshold=np.exp(-1)
    eligible=np.isfinite(correlation)&(nframes>=CONFIG['min_frames_per_bin'])
    out=dict(crossing_status='NO_RESOLVED_DOWNWARD_1E_CROSSING',theta_1e=np.nan,r_1e=np.nan,
             bracket_theta_low=np.nan,bracket_theta_high=np.nan,bracket_r_low=np.nan,bracket_r_high=np.nan)
    if not eligible[0]:out['crossing_status']='SHORTEST_BIN_UNRESOLVED';return out
    if correlation[0]<=threshold:out['crossing_status']='CROSSING_BELOW_FIRST_RESOLVED_BIN';return out
    for k in range(1,len(theta)):
        if not (eligible[k-1] and eligible[k]):continue
        if correlation[k-1]>threshold and correlation[k]<=threshold:
            w=(correlation[k-1]-threshold)/(correlation[k-1]-correlation[k])
            value=theta[k-1]+w*(theta[k]-theta[k-1])
            out.update(crossing_status='RESOLVED_FIRST_1E_CROSSING',theta_1e=float(value),r_1e=float(radius*value),
                       bracket_theta_low=float(theta[k-1]),bracket_theta_high=float(theta[k]),
                       bracket_r_low=float(radius*theta[k-1]),bracket_r_high=float(radius*theta[k]))
            return out
    return out


def write_table(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)



# Optional compiled accumulation: same fixed spatial pairs, same estimator.
try:
    from numba import njit
    @njit(cache=True)
    def accumulate(ca,sb,mask,i,j,c,s,bins,theta):
        count=np.zeros(60,np.int64);total=np.zeros(60);ts=np.zeros(60)
        for k in range(len(i)):
            x=i[k];y=j[k]
            if mask[x] and mask[y]:
                v=(ca[x]*c[k]-sb[x]*s[k])*ca[y]+(ca[x]*s[k]+sb[x]*c[k])*sb[y]
                z=bins[k];count[z]+=1;total[z]+=v;ts[z]+=theta[k]
        return count,total,ts
    @njit(cache=True)
    def accumulate_q(u,d,R,q,e1,e2,indices,counts,sigma):
        den=np.zeros(len(q));den2=np.zeros(len(q));aa=np.zeros(len(q));bb=np.zeros(len(q));nn=np.zeros(len(q),np.int64)
        offset=0
        for j in range(len(u)):
            for kk in range(counts[j]):
                i=indices[offset];offset+=1
                dot=0.;dq=0.;dx=0.;dy=0.;ux=0.;uy=0.
                for t in range(3):
                    dot+=u[j,t]*q[i,t];dq+=d[j,t]*q[i,t]
                    dx+=d[j,t]*e1[i,t];dy+=d[j,t]*e2[i,t]
                    ux+=u[j,t]*e1[i,t];uy+=u[j,t]*e2[i,t]
                distance=R*np.arccos(min(1.,max(-1.,dot)))
                w=np.exp(-.5*(distance/sigma)**2);factor=dq/(1+dot)
                x=dx-factor*ux;y=dy-factor*uy
                den[i]+=w;den2[i]+=w*w;aa[i]+=w*(x*x-y*y);bb[i]+=2*w*x*y;nn[i]+=1
        return den,den2,aa,bb,nn
    reconstruct_q_numpy=reconstruct_q
    def reconstruct_q(u,d,R,q,e1,e2,tree,sigma):
        ids=tree.query_ball_point(u,2*np.sin(min(3*sigma/R,np.pi-1e-6)/2),workers=1)
        counts=np.fromiter((len(a) for a in ids),dtype=np.int64,count=len(ids));indices=np.concatenate(ids).astype(np.int64)
        den,den2,aa,bb,nn=accumulate_q(u,d,R,q,e1,e2,indices,counts,sigma)
        with np.errstate(divide='ignore',invalid='ignore'):a=aa/den;b=bb/den;neff=den*den/den2
        S=np.clip(np.hypot(a,b),0,1);mask=(neff>=5)&(nn>=5)&np.isfinite(S);S[~mask]=np.nan
        return a,b,S,neff,mask
    correlate_numpy=correlate
    def correlate(a,b,mask,bank):
        order=np.hypot(a,b);mask=mask&np.isfinite(order)&(order>1e-12)
        ca=np.divide(a,order,out=np.zeros_like(a),where=mask);sb=np.divide(b,order,out=np.zeros_like(b),where=mask)
        co,total,ts=accumulate(ca,sb,mask,bank['i'],bank['j'],bank['cos2g'],bank['sin2g'],bank['bins'],bank['theta'])
        with np.errstate(divide='ignore',invalid='ignore'): mean=total/co;theta=ts/co
        mean[co<100]=np.nan
        return mean,co,theta,None,float(mask.mean()),0
except ImportError:
    pass

def process(job):
    n,root,run=job; root=Path(root);run=Path(run); rd=reader()
    dest=root/NAME/run.name;dest.mkdir(parents=True,exist_ok=True)
    paths=sorted((run/'defect_out').glob('defect_out-*.xyz'),key=rd.step_from_name)
    if not paths: return dict(nchain=n,F=rd.force_from_name(run.name),run=str(run),status='NO_XYZ')
    cut=int(np.floor(.25*len(paths))); kept=paths[cut:]
    fingerprint=hashlib.sha256(json.dumps([(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]).encode()).hexdigest()
    complete=dest/'summary.json'
    if complete.exists():
        previous=json.loads(complete.read_text());
        if previous.get('input_signature')==fingerprint and previous.get('nframes')==len(kept): return previous
    steps=[rd.step_from_name(p) for p in paths]
    if len(set(steps))!=len(paths): raise ValueError('Duplicate timesteps')
    write_table(dest/'frame_manifest.txt',[dict(file=str(p),step=s,keep=int(i>=cut)) for i,(p,s) in enumerate(zip(paths,steps))])
    q,e1,e2=grid(72,144); tree=cKDTree(q);bank=build_pair_bank(q,e1,e2)
    checks=geometry_checks(q,e1,e2,bank)
    curves=[];counts=[];angles=[];radii=[];coverage=[];metrics=[];digest=hashlib.sha256()
    pars=rd.read_parameters(run)
    for k,path in enumerate(kept):
        pos,data,step,payload=rd.read_xyz(path,n);digest.update(payload)
        xyz=pos.reshape(-1,3);rad=xyz-rd.CENTER; rr=np.linalg.norm(rad,axis=1);R=float(rr.mean());u=rad/rr[:,None]
        if np.max(abs(rr/R-1))>.02: raise ValueError('Non spherical frame')
        d=np.empty_like(pos);d[:,0]=pos[:,1]-pos[:,0];d[:,-1]=pos[:,-1]-pos[:,-2];d[:,1:-1]=(pos[:,2:]-pos[:,:-2])/2
        d=d.reshape(-1,3);d-=np.sum(d*u,axis=1)[:,None]*u;dn=np.linalg.norm(d,axis=1)
        if np.any(dn<1e-12): raise ValueError('Undefined tangent')
        d/=dn[:,None]
        a,b,S,neff,mask=reconstruct_q(u,d,R,q,e1,e2,tree,1.5)
        c,co,theta,halves,cov,zero=correlate(a,b,mask,bank)
        curves.append(c);counts.append(co);angles.append(theta);radii.append(R);coverage.append(cov)
        bond=float(np.linalg.norm(np.diff(pos,axis=1),axis=2).max())
        metrics.append(dict(step=step,R=R,valid_area=cov,max_bond=bond,bond_limit=pars['bond_limit']))
        if k%100==0 or k==len(kept)-1:
            (dest/'progress.json').write_text(json.dumps(dict(done=k+1,total=len(kept),step=step)))
    curves=np.array(curves);counts=np.array(counts);angles=np.array(angles);radii=np.array(radii)
    valid=np.sum(np.isfinite(curves),axis=0);mean=np.nanmean(curves,axis=0);theta=np.nanmean(angles,axis=0);R=float(radii.mean())
    mean[valid!=len(kept)]=np.nan
    cross=first_crossing(theta,mean,valid,R)
    rows=[dict(theta=theta[j],r=theta[j]*R,C2=mean[j],frame_SD=np.nanstd(curves[:,j],ddof=1),frames=int(valid[j]),min_pairs=int(counts[:,j].min())) for j in range(60)]
    write_table(dest/'C2_mean.txt',rows)
    write_table(dest/'frame_metrics.txt',metrics)
    np.savetxt(dest/'C2_each_frame.txt',np.column_stack((steps[cut:],curves)),delimiter='\t',header='step\t'+'\t'.join('C2_bin_%02d'%j for j in range(60)),comments='')
    np.savez_compressed(dest/'frame_data.npz',steps=steps[cut:],C2=curves,theta=angles,radius=radii,pair_count=counts)
    result=dict(nchain=n,F=rd.force_from_name(run.name),run=str(run),R=R,total_frames=len(paths),discarded=cut,nframes=len(kept),status='COMPLETE',**cross,rc_over_R=cross['theta_1e'],geometry_status='BOND_LIMIT_EXCEEDED' if any(m['max_bond']>=pars['bond_limit']+1e-6 for m in metrics) else 'PASS',min_valid_area=min(coverage),input_signature=fingerprint,retained_XYZ_sha256=digest.hexdigest(),output=str(dest))
    complete.write_text(json.dumps(result,indent=2));(dest/'geometry_checks.json').write_text(json.dumps(checks));return result

def aggregate(results):
    out=BASE/NAME;out.mkdir(exist_ok=True)
    (out/'all_cases.json').write_text(json.dumps(results,indent=2))
    good=[r for r in results if r.get('status')=='COMPLETE']
    if not good:return
    write_table(out/'rc_summary.txt',good)
    for r in good: write_table(Path(r['output'])/'rc_summary.txt',[r])
    for n,rel in GROUPS.items():
        subset=[r for r in good if r['nchain']==n]
        if subset: write_table(BASE/rel/NAME/'rc_summary.txt',subset)
    write_table(out/'run_audit.txt',[{k:r.get(k,'') for k in ('nchain','F','run','status','nframes','geometry_status','crossing_status','error')} for r in results])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for n in GROUPS:
        rows=sorted([r for r in good if r['nchain']==n],key=lambda x:x['F'])
        ax[0].plot([r['F'] for r in rows],[r['rc_over_R'] if r['geometry_status']=='PASS' else np.nan for r in rows],'.-',label=f'N={n}')
    for f in sorted(set(r['F'] for r in good)):
        rows=sorted([r for r in good if r['F']==f],key=lambda x:x['R'])
        ax[1].plot([r['R'] for r in rows],[r['rc_over_R'] if r['geometry_status']=='PASS' else np.nan for r in rows],'.-',label=f'F={f:g}')
    ax[0].set(xlabel='F',ylabel='rc/R');ax[1].set(xlabel='R',ylabel='rc/R')
    for a in ax:a.legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(out/'rc_over_R.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(14,8))
    for j,f in enumerate((.1,.3,5)):
        for r in sorted(good,key=lambda x:x['nchain']):
            if r['F']!=f:continue
            z=np.genfromtxt(Path(r['output'])/'C2_mean.txt',names=True,encoding='utf-8-sig')
            for k,key in enumerate(('theta','r')):ax[k,j].plot(z[key],z['C2'],label=f"R={r['R']:.2f}")
        for k in range(2):ax[k,j].axhline(np.exp(-1),color='gray',ls='--');ax[k,j].set(xlabel=('r/R','r')[k],ylabel='C2',title=f'F={f:g}')
    ax[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'C2_seven_radii.png',dpi=180);plt.close(fig)

def main():
    sys.stdout.reconfigure(encoding='utf8');p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int);a=p.parse_args()
    rd=reader();jobs=[]
    for n,rel in GROUPS.items():
        root=BASE/rel
        if not a.all and root.resolve()!=Path(__file__).resolve().parent:continue
        runs,aliases=rd.collect_runs(root);out=root/NAME;out.mkdir(exist_ok=True)
        (out/'aliases.json').write_text(json.dumps(aliases,ensure_ascii=False,indent=2))
        jobs.extend((n,str(root),str(run)) for run in runs)
    if a.limit:jobs=jobs[:a.limit]
    results=[];print('JOBS',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(process,j):j for j in jobs}
        for future in as_completed(futures):
            job=futures[future]
            try:r=future.result()
            except Exception:r=dict(nchain=job[0],run=job[2],status='ERROR',error=traceback.format_exc())
            results.append(r);print(len(results),len(jobs),r.get('nchain'),r.get('F'),r['status'],r.get('error',''),flush=True)
            dest=BASE/NAME;dest.mkdir(exist_ok=True);(dest/'run_progress.json').write_text(json.dumps(results,indent=2))
    aggregate(results)
if __name__=='__main__':main()
