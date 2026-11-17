import os,sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import pathlib,json,time,itertools,concurrent.futures
import numpy as np,pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT.parent))
import pairing_geometry_dynamics as geo
import pairing_field_mechanism as polarity
from sphere_collective_correlation import pt
LAGS=[1,2,5,10,20,50,100,200,500,1000]
def save(rows,path):pd.DataFrame(rows).to_csv(path,sep='\t',index=False,float_format='%.12g')
def process(task):
 F,branch=task;t0=time.time();source=ROOT/'06_defect_detection/production'/f'F_{F}/branch_{branch:02d}';out=ROOT/'07_dynamics/branches'/f'F_{F}/branch_{branch:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'summary.json').exists():return json.loads((out/'summary.json').read_text())
 while not (source/'summary.json').exists():time.sleep(2)
 z=np.load(source/'frames.npz');q=z['q'];coords=z['coords'];loc=z['localization_radius'];faces=z['faces'];steps=z['steps'];N=len(q);R=5.175492
 counts=pd.read_csv(source/'defect_counts_by_frame.txt',sep='\t');pol=np.full_like(q,np.nan);valid=np.zeros((N,4),bool);polrows=[];segment=np.full(N,-1,int);ids=np.full((N,4),-1,int);tracks=[];events=[];partner_sets={};segment_pairs={};nextid=0;seg=-1;switch_cumulative=np.zeros(N,int);maps={}
 for i in range(N):
  base=dict(F=F,branch_id=f'{branch:02d}',timestep=int(steps[i]),physical_time=float(steps[i]*.01));four=np.isfinite(q[i]).all()
  if four:
   for row in polarity.ring_polarity(coords[i].reshape(10,30,3),q[i],np.linalg.norm(coords[i],axis=1).mean()):
    j=row['defect_index'];pol[i,j]=[row['px'],row['py'],row['pz']];valid[i,j]=row['polarity_status']=='VALID_PHASE_FIT';polrows.append(dict(**base,**row))
  status='START' if i==0 else 'NON_FOUR_STATE';gap=np.nan;disp=np.full(4,np.nan);p=None;switch=0
  if four:
   if i>0 and np.isfinite(q[i-1]).all():p,status,gap,disp=geo.match(q[i-1],q[i])
   if i>0 and status=='ACCEPTED':ids[i,p]=ids[i-1];segment[i]=segment[i-1];maps[i-1]=p
   else:seg+=1;segment[i]=seg;ids[i]=np.arange(nextid,nextid+4);nextid+=4
   g=geo.pairing(q[i]);partners=tuple(sorted(tuple(sorted(ids[i,pair])) for pair in g['pairs']));partner_sets[i]=partners
   if segment[i] not in segment_pairs:segment_pairs[segment[i]]=partners
   if i>0 and segment[i]==segment[i-1]:switch=int(partners!=partner_sets[i-1])
   for j in range(4):tracks.append(dict(**base,defect_index=j,track_id=int(ids[i,j]),segment_id=int(segment[i]),qx=q[i,j,0],qy=q[i,j,1],qz=q[i,j,2],polarity_valid=int(valid[i,j]),localization_face_extent_rad=loc[i,j]))
  if i:switch_cumulative[i]=switch_cumulative[i-1]+switch
  previous=counts.iloc[i-1] if i else counts.iloc[i];current=counts.iloc[i]
  events.append(dict(**base,matching_status=status,matching_relative_gap=gap,partner_switch=switch,positive_count_increase=max(0,int(current.N_plus-previous.N_plus)),positive_count_decrease=max(0,int(previous.N_plus-current.N_plus)),negative_count_increase=max(0,int(current.N_minus-previous.N_minus)),negative_count_decrease=max(0,int(previous.N_minus-current.N_minus)),detection_status=current.detection_status,segment_id=int(segment[i])))
  if i and i%500==0:(out/'progress.json').write_text(json.dumps(dict(polarity_frames=i,total=N)))
 save(polrows,out/'polarity_by_frame.txt');save(tracks,out/'defect_tracks_highfreq.txt');save(events,out/'tracking_events.txt')
 summaries=[];raw=[]
 for lag in LAGS:
  start=len(raw)
  for i in range(N-lag):
   j=i+lag
   if not np.isfinite(q[[i,j]]).all():continue
   p,status,gap,disp=geo.match(q[i],q[j]);continuous=segment[i]>=0 and segment[i]==segment[j];samepath=continuous and np.array_equal(ids[j,p],ids[i]);switches=int(switch_cumulative[j]-switch_cumulative[i]) if continuous else -1
   g=geo.pairing(q[i]);fixed_next=np.mean([np.arccos(np.clip(q[j,p[a]]@q[j,p[b]],-1,1)) for a,b in g['pairs']]);partner={int(a):int(b) for pair in g['pairs'] for a,b in [pair,pair[::-1]]}
   delta=q[j,p]-np.einsum('ij,ij->i',q[i],q[j,p])[:,None]*q[i];norm=np.linalg.norm(delta,axis=1);direction=np.divide(delta,norm[:,None],out=np.zeros_like(delta),where=norm[:,None]>1e-12);motion=direction*disp[:,None]*R
   endpoint_pol_valid=valid[i]&valid[j,p];transported=pt(pol[j,p],q[j,p],q[i]);pdot=np.einsum('ij,ij->i',pol[i],transported);pchange=np.arccos(np.clip(pdot,-1,1));toward=np.array([geo.tangent(q[i,k],q[i,partner[k]]) for k in range(4)]);support=loc[i]+loc[j,p]
   # Separate segment-initial fixed partners from per-interval initial partners.
   fixed_segment_theta=np.nan
   if continuous:
    idx={ident:k for k,ident in enumerate(ids[j])};fixed_segment_theta=np.mean([np.arccos(np.clip(q[j,idx[a]]@q[j,idx[b]],-1,1)) for a,b in segment_pairs[segment[i]]])
   raw.append(dict(F=F,branch_id=f'{branch:02d}',start_step=int(steps[i]),end_step=int(steps[j]),lag_steps=lag*100,lag_time=float(lag),matching_status=status,matching_relative_gap=gap,path_continuous=int(samepath),partner_switches=switches,theta_initial_deg=np.degrees(g['theta_pair']),theta_next_fixed_deg=np.degrees(fixed_next),delta_theta_fixed_rad=float(fixed_next-g['theta_pair']),segment_initial_pairs_theta_end_deg=np.degrees(fixed_segment_theta),mean_displacement_rad=float(disp.mean()),median_displacement_rad=float(np.median(disp)),median_face_extent_sum_rad=float(np.median(support)),fraction_above_face_extent=float(np.mean(disp>support)),same_face_fraction=float(np.mean(np.all(np.sort(faces[i],axis=1)==np.sort(faces[j,p],axis=1),axis=1))),all4_polarity_valid=int(endpoint_pol_valid.all()),mean_polarity_dot=float(np.mean(pdot[endpoint_pol_valid])) if endpoint_pol_valid.any() else np.nan,max_polarity_turn_rad=float(np.max(pchange[endpoint_pol_valid])) if endpoint_pol_valid.any() else np.nan,mean_displacement_along_polarity=float(np.mean(np.einsum('ij,ij->i',motion,pol[i])[valid[i]])) if valid[i].any() else np.nan,mean_displacement_toward_partner=float(np.mean(np.einsum('ij,ij->i',motion,toward))),mean_theta_rate_finite_lag=float((fixed_next-g['theta_pair'])/lag)))
  sub=pd.DataFrame(raw[start:]);acc=sub[sub.matching_status=='ACCEPTED'];path=acc[acc.path_continuous==1];stable=path[(path.partner_switches==0)&(path.all4_polarity_valid==1)&(path.max_polarity_turn_rad<np.pi/4)];resolved=stable[stable.median_displacement_rad>stable.median_face_extent_sum_rad]
  row=dict(F=F,branch_id=f'{branch:02d}',lag_steps=lag*100,lag_time=lag,total_intervals=N-lag,four_endpoint_intervals=len(sub),accepted_intervals=len(acc),matching_rate=len(acc)/max(len(sub),1),continuous_intervals=len(path),continuous_fraction_all=len(path)/(N-lag),stable_polarity_partner_intervals=len(stable),support_resolved_stable_intervals=len(resolved),median_displacement_rad=acc.median_displacement_rad.median(),median_face_extent_sum_rad=acc.median_face_extent_sum_rad.median(),mean_polarity_dot=path.mean_polarity_dot.mean(),mean_delta_theta_rad=path.delta_theta_fixed_rad.mean(),SD_delta_theta_rad=path.delta_theta_fixed_rad.std(),mean_displacement_along_polarity=path.mean_displacement_along_polarity.mean(),mean_displacement_toward_partner=path.mean_displacement_toward_partner.mean(),resolved_nonoverlapping_intervals=0)
  # Count disjoint intervals, not correlated sliding-window observations.
  last=-1
  for r in resolved.itertuples():
   if r.start_step>=last:row['resolved_nonoverlapping_intervals']+=1;last=r.end_step
  summaries.append(row)
 save(raw,out/'pair_angle_dynamics_by_lag.txt');save(summaries,out/'lag_summary.txt')
 np.savez_compressed(out/'dynamics.npz',p=pol,valid=valid,ids=ids,segment=segment)
 summary=dict(F=F,branch=branch,frames=N,polarity_valid_fraction=float(valid[np.isfinite(q).all(axis=(1,2))].mean()),segments=int(seg+1),partner_switches=int(switch_cumulative[-1]),seconds=time.time()-t0)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
 tasks=[(F,b) for b in range(1,9) for F in ['0','0.55','1','8']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
  for r in pool.map(process,tasks):print(json.dumps(r),flush=True)
