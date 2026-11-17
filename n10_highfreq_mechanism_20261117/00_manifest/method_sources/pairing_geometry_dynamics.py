"""Four-defect pairing and saved-frame drift for nchain10 only.
Original detector coordinates/definitions are unchanged. Retain every frame from
floor(0.25*N) onward. A 4-defect frame means exactly four type-2 (+1/2) and zero
type-3 (-1/2) defects. All angles are geodesic angles on the measured sphere.

This module writes new TXT files only; there is no fitting, detector modification,
time blocking, lifetime or rate analysis. Run: py -3.13 pairing_geometry_dynamics.py
"""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
from pathlib import Path
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,math,sys
import numpy as np
import pandas as pd
BASE=Path(r'E:/1/7.9.2025/3000/phi_0.7/number of defects/new')
ROOT=BASE/'nchain10/again'
OUTPUT_NAME='pairing_mechanism_20261115'
MATCHINGS=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
PERMS=np.array(list(permutations(range(4))))
MATCH_GAP=.2
BIN_DEG=10.

def unit(v):
    v=np.asarray(v,float)
    return v/np.linalg.norm(v,axis=-1,keepdims=True)

def angular(a,b):return np.arccos(np.clip(np.asarray(a)@np.asarray(b).T,-1,1))

def defects(run,step,total):
    if int(total)==0:return np.empty((0,4))
    p=Path(run)/'defect_out'/f'defect_out-{int(step):010d}.xyz'
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-int(total)*150-512));lines=f.read().splitlines()[-int(total):]
    a=np.loadtxt(lines).reshape(-1,4)
    if len(a)!=int(total) or not set(a[:,0]).issubset({2,3}):raise ValueError(f'Bad detector tail: {p}')
    a[:,1:]=unit(a[:,1:]);return a

def pairing(q):
    angles=angular(q,q);theta=angles[MATCHINGS[:,:,0],MATCHINGS[:,:,1]]
    costs=theta.sum(1);order=np.argsort(costs,kind='stable');ix=order[0];pairs=MATCHINGS[ix]
    mid=q[pairs[:,0]]+q[pairs[:,1]]
    center_angle=float(angular(unit(mid[:1]),unit(mid[1:]))[0,0]) if np.all(np.linalg.norm(mid,axis=1)>1e-10) else np.nan
    return dict(pairs=pairs,theta=theta[ix],theta_pair=float(theta[ix].mean()),center_angle=center_angle,pairing_margin=float(costs[order[1]]-costs[ix]),paired=bool(np.all(theta[ix]<np.pi/2) and center_angle>3*np.pi/4))

def match(q,nextq):
    D=angular(q,nextq);cost=D[np.arange(4)[None,:],PERMS].sum(1);order=np.argsort(cost,kind='stable');p=PERMS[order[0]]
    best=float(cost[order[0]]);second=float(cost[order[1]]);relative=(second-best)/max(second,1e-12)
    displacement=D[np.arange(4),p]
    old=angular(q,q);new=angular(nextq,nextq);np.fill_diagonal(old,np.inf);np.fill_diagonal(new,np.inf)
    # Below half the nearest neighbour separation at both ends ensures that a
    # match cannot be justified just by swapping two nearby same-sign defects.
    isolated=np.all(displacement<.5*np.minimum(old.min(1),new.min(1)[p]))
    status='ACCEPTED' if relative>=MATCH_GAP and isolated else ('AMBIGUOUS_ASSIGNMENT' if relative<MATCH_GAP else 'DISPLACEMENT_EXCEEDS_HALF_SPACING')
    return p,status,relative,displacement

def tangent(q,target):
    z=target-np.dot(q,target)*q;n=np.linalg.norm(z)
    return z/n if n>1e-12 else np.full(3,np.nan)

def process(case):
    run=Path(case['run']);counts=np.loadtxt(run/'defect_results.dat',skiprows=1);start=int(len(counts)*.25);R=float(case['R'])
    sys.path.insert(0,str(ROOT));import sphere_spectral_effective as reader
    dt=float(reader.read_parameters(run)['dt']);frames=[];drifts=[];motions=[];fs={};meta={}
    for k in range(start,len(counts)):
        step,np_,nm,charge,total=counts[k];eligible=int(np_==4 and nm==0)
        row=dict(nchain=10,F=case['F'],step=int(step),frame_index=k,R=R,n_positive=int(np_),n_negative=int(nm),eligible4=eligible,time=step*dt,run=str(run))
        row.update({x:np.nan for x in ['theta_pair_deg','theta1_deg','theta2_deg','midpoint_separation_deg','pairing_margin_deg','paired_geometry']})
        if eligible:
            z=defects(run,step,total);q=z[z[:,0]==2,1:];assert len(q)==4;fs[k]=q;m=pairing(q);meta[k]=m
            row.update(theta_pair_deg=np.degrees(m['theta_pair']),theta1_deg=np.degrees(m['theta'][0]),theta2_deg=np.degrees(m['theta'][1]),midpoint_separation_deg=np.degrees(m['center_angle']),pairing_margin_deg=np.degrees(m['pairing_margin']),paired_geometry=int(m['paired']))
            for j in range(4):
                for a,v in zip('xyz',q[j]):row[f'defect{j}_{a}']=v
            row.update(pair1_i=int(m['pairs'][0,0]),pair1_j=int(m['pairs'][0,1]),pair2_i=int(m['pairs'][1,0]),pair2_j=int(m['pairs'][1,1]))
        frames.append(row)
    for k in range(start,len(counts)-1):
        if k not in fs or k+1 not in fs:continue
        q=fs[k];nq=fs[k+1];m=meta[k];p,status,gap,disp=match(q,nq);delta=(counts[k+1,0]-counts[k,0])*dt
        common=dict(nchain=10,F=case['F'],step=int(counts[k,0]),next_step=int(counts[k+1,0]),delta_time=delta,R=R,matching_status=status,matching_relative_gap=gap,max_displacement_deg=np.degrees(disp.max()),run=str(run))
        for pi,(i,j) in enumerate(m['pairs']):
            th=m['theta'][pi];tn=float(angular(nq[[p[i]]],nq[[p[j]]])[0,0]);drifts.append(dict(**common,pair_id=pi,defect_i=int(i),defect_j=int(j),matched_i=int(p[i]),matched_j=int(p[j]),theta_deg=np.degrees(th),theta_next_deg=np.degrees(tn),vtheta_rad_time=(tn-th)/delta,initial_theta_pair_deg=np.degrees(m['theta_pair']),initial_pairing_margin_deg=np.degrees(m['pairing_margin'])))
            for a,b in [(i,j),(j,i)]:
                t=tangent(q[a],nq[p[a]]);u=tangent(q[a],q[b]);r=dict(**common,defect_index=int(a),partner_index=int(b),next_defect_index=int(p[a]),pair_id=pi,theta_deg=np.degrees(th),displacement_rad=float(disp[a]),speed=R*disp[a]/delta)
                for pref,vec in [('q',q[a]),('next_q',nq[p[a]]),('t',t),('v',t*R*disp[a]/delta),('u',u)]:
                    for ax,val in zip('xyz',vec):r[pref+ax]=val
                motions.append(r)
    return frames,drifts,motions

def save(df,path):df.to_csv(path,sep='\t',index=False,float_format='%.12g')

def selftest():
    q=unit([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]);m=pairing(q)
    assert abs(np.degrees(m['theta_pair'])-109.47122063449)<1e-8 and not m['paired']
    x=.1;q=unit([[x,0,1],[-x,0,1],[x,0,-1],[-x,0,-1]]);m=pairing(q)
    assert m['paired'] and abs(m['center_angle']-np.pi)<1e-8
    nxt=unit(q+np.array([0,.001,0]));p,st,_,_=match(q,nxt[[2,0,3,1]])
    assert st=='ACCEPTED' and np.all(p==[1,3,0,2])
    # Fixed original pairs remain fixed after matching; never use a newly
    # optimized pairing at the next saved frame to manufacture a drift.
    crossed=q[[0,2,1,3]]
    fixed=np.mean([angular(crossed[[i]],crossed[[j]])[0,0] for i,j in m['pairs']])
    optimized=pairing(crossed)['theta_pair']
    assert fixed>optimized+1.0
    return {'tetrahedral_pair_angle_deg':109.47122063449,'antipodal_pair_centers':'PASS','permutation_matching':'PASS','fixed_pair_rule':'PASS'}

def frame_mean_drift(out,local):
    drift=pd.read_csv(out/'pair_drift_raw.txt',sep='\t')
    records=[]
    for (F,step),g in drift.groupby(['F','step']):
        assert len(g)==2
        r=g.iloc[0]
        records.append(dict(nchain=10,F=F,step=step,next_step=r.next_step,delta_time=r.delta_time,R=r.R,matching_status=r.matching_status,matching_relative_gap=r.matching_relative_gap,theta_pair_deg=g.theta_deg.mean(),theta_pair_next_fixed_deg=g.theta_next_deg.mean(),vtheta_pair_rad_time=g.vtheta_rad_time.mean()))
    raw=pd.DataFrame(records);good=raw[raw.matching_status=='ACCEPTED'].copy();good['theta_bin']=np.minimum((good.theta_pair_deg//BIN_DEG).astype(int),17);summary=[]
    for (F,k),g in good.groupby(['F','theta_bin']):
        summary.append(dict(nchain=10,F=F,theta_bin_deg=k*BIN_DEG+BIN_DEG/2,n_intervals=len(g),mean_theta_deg=g.theta_pair_deg.mean(),mean_vtheta_rad_time=g.vtheta_pair_rad_time.mean(),SD_vtheta_rad_time=g.vtheta_pair_rad_time.std(),status='OK' if len(g)>=5 else 'DESCRIPTIVE_LT5_INTERVALS'))
    for dest in [out,local]:
        original=dest/'pair_drift_conditional.txt'
        if original.exists() and not (dest/'pair_drift_perpair_conditional.txt').exists():
            import shutil;shutil.copy2(original,dest/'pair_drift_perpair_conditional.txt')
        save(raw,dest/'pair_drift_frame_raw.txt');save(pd.DataFrame(summary),dest/'pair_drift_conditional.txt')

def selection_audit(out,local):
    import hashlib
    frames=pd.read_csv(out/'pair_drift_frame_raw.txt',sep='\t');summary=pd.read_csv(out/'pairing_summary.txt',sep='\t');bins=pd.read_csv(out/'pair_drift_conditional.txt',sep='\t');rows=[]
    for F,d in frames.groupby('F'):
        accepted=d[d.matching_status=='ACCEPTED'];ss=summary[summary.F==F].iloc[0];bb=bins[bins.F==F];fraction=len(accepted)/len(d)
        rows.append(dict(nchain=10,F=F,retained_frames=int(ss.retained_frames),four_defect_frames=int(ss.four_defect_frames),consecutive_four_intervals=len(d),accepted_intervals=len(accepted),accepted_fraction=fraction,ambiguous_intervals=int(d.matching_status.eq('AMBIGUOUS_ASSIGNMENT').sum()),large_displacement_intervals=int(d.matching_status.eq('DISPLACEMENT_EXCEEDS_HALF_SPACING').sum()),bins_with_ge5_intervals=int(bb.n_intervals.ge(5).sum()),accepted_theta_min_deg=accepted.theta_pair_deg.min(),accepted_theta_max_deg=accepted.theta_pair_deg.max(),warning='STRONGLY_SELECTED_TRACKABLE_SUBSET' if fraction<.5 else 'TRACKABLE_SUBSET_ONLY'))
    sources=[]
    for c in json.loads((BASE/'collective_C2_all_retained_frames/all_cases.json').read_text()):
        if c['nchain']!=10 or c['status']!='COMPLETE':continue
        for name in ['bd.in','defect_results.dat']:
            p=Path(c['run'])/name
            if p.exists():sources.append(dict(F=c['F'],path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    notes='Geometry uses all four-defect frames. Dynamics additionally selects consecutive four-defect frames and unambiguous small-displacement matching. It describes the trackable subset, not all dynamics. High-activity accepted intervals are strongly selected. Compare activities only in populated overlapping initial-angle bins. Finite saved-time conditional drift is not an instantaneous force or a separate active contribution; restoring drift can also reflect relaxation and fluctuations. Do not infer force or causal active/elastic competition solely from its sign. No fitted stable zero is forced. Small bins retain explicit flags.'
    for dest in [out,local]:
        save(pd.DataFrame(rows),dest/'tracking_condition_summary.txt');save(pd.DataFrame(sources),dest/'source_provenance.txt');(dest/'selection_interpretation.txt').write_text(notes,encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    out=BASE/OUTPUT_NAME;local=ROOT/OUTPUT_NAME;out.mkdir(exist_ok=True);local.mkdir(exist_ok=True)
    checks=selftest();cases=[c for c in json.loads((BASE/'collective_C2_all_retained_frames/all_cases.json').read_text()) if c['nchain']==10 and c['status']=='COMPLETE']
    rows=[];drifts=[];motions=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(process,c):c for c in cases}
        for f in as_completed(jobs):
            a,b,c=f.result();rows.extend(a);drifts.extend(b);motions.extend(c);print('GEOMETRY',jobs[f]['F'],len(a),len(b),flush=True)
    frames=pd.DataFrame(rows).sort_values(['F','step']);drift=pd.DataFrame(drifts).sort_values(['F','step','pair_id']);motion=pd.DataFrame(motions).sort_values(['F','step','defect_index'])
    summaries=[]
    for F,g in frames.groupby('F'):
        e=g[g.eligible4==1];summaries.append(dict(nchain=10,F=F,R=g.R.iloc[0],retained_frames=len(g),four_defect_frames=len(e),four_defect_fraction=len(e)/len(g),mean_theta_pair_deg=e.theta_pair_deg.mean(),SD_theta_pair_deg=e.theta_pair_deg.std(),mean_midpoint_separation_deg=e.midpoint_separation_deg.mean(),paired_frames=int(e.paired_geometry.sum()),paired_fraction_of_retained=e.paired_geometry.sum()/len(g),paired_fraction_given_four=e.paired_geometry.mean(),status='OK' if len(e) else 'NO_FOUR_DEFECT_FRAME'))
    good=drift[drift.matching_status=='ACCEPTED'].copy();good['theta_bin']=np.minimum((good.theta_deg//BIN_DEG).astype(int),17);conditional=[]
    for (F,binid),g in good.groupby(['F','theta_bin']):
        conditional.append(dict(nchain=10,F=F,theta_bin_deg=binid*BIN_DEG+BIN_DEG/2,n_pairs=len(g),n_intervals=g.step.nunique(),mean_theta_deg=g.theta_deg.mean(),mean_vtheta_rad_time=g.vtheta_rad_time.mean(),SD_vtheta_rad_time=g.vtheta_rad_time.std(),status='OK' if g.step.nunique()>=5 else 'DESCRIPTIVE_LT5_INTERVALS'))
    audit=drift.groupby(['F','matching_status']).size().rename('n_pair_intervals').reset_index();audit['n_frame_intervals']=audit.n_pair_intervals//2
    for name,df in [('pairing_frames',frames),('pairing_summary',pd.DataFrame(summaries)),('pair_drift_raw',drift),('defect_motion',motion),('pair_drift_conditional',pd.DataFrame(conditional)),('tracking_audit',audit)]:
        save(df,out/(name+'.txt'));save(df,local/(name+'.txt'))
    methods='All 751 retained frames, first floor(0.25*N) discarded. Four-defect subset: original +1/2=4,-1/2=0. Three perfect matchings; minimum sum of two geodesic angles, theta_pair=half sum. Pair centers are normalized sums. Operational paired morphology: BOTH pair angles<90deg and center separation>135deg. Occupation given both all retained frames and four-defect subset. This geometric cutoff is descriptive, not a phase boundary.\nSaved-frame individual assignment: minimum geodesic-distance sum over24 permutations; accepted if (second-best-best)/second-best>=0.2 AND every displacement less than half nearest same-sign spacing at both ends. Reject ambiguous/large-motion intervals; identities are inferred, not observed. Same original pairs at t remain fixed after mapping to t+dt. Primary conditional drift uses the frame mean of the two initial pair angles and their fixed-pair mean change,10deg bins. Individual-pair conditional results are exported separately. Mean and SD, no independence claims. dt read from each original bd.in; saved interval1000 simulation time. No recomputation of detector. Polarity motion file includes only derived vectors and flags; downstream must use ACCEPTED.\n'
    for dest in [out,local]:
        (dest/'geometry_methods.txt').write_text(methods,encoding='utf-8');(dest/'geometry_selftest.json').write_text(json.dumps(checks,indent=2))
    frame_mean_drift(out,local)
    selection_audit(out,local)
    print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
