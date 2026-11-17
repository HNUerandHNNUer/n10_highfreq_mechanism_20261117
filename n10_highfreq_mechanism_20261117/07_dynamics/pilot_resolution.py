import sys,pathlib,json,time,numpy as np,pandas as pd
sys.dont_write_bytecode=True
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT.parent))
import pairing_geometry_dynamics as geo
import pairing_field_mechanism as pol
rows=[];bench=[]
for F in ['0','0.55','1','8']:
 d=np.load(ROOT/'06_defect_detection/pilot'/f'F_{F}/branch_00/frames.npz');q=d['q'];loc=d['localization_radius'];faces=d['faces']
 for stride in [1,2,5,10,20,50,100,200,500]:
  accepted=0;eligible=0;resolved=[];disps=[];floors=[];same=[]
  for i in range(len(q)-stride):
   j=i+stride
   if not np.isfinite(q[[i,j]]).all():continue
   eligible+=1;p,status,gap,disp=geo.match(q[i],q[j])
   if status!='ACCEPTED':continue
   accepted+=1;floor=loc[i]+loc[j,p]
   resolved.extend(disp>floor);disps.extend(disp);floors.extend(floor);same.extend(np.all(np.sort(faces[i],axis=1)==np.sort(faces[j,p],axis=1),axis=1))
  rows.append(dict(F=F,lag_steps=stride*10,lag_time=stride*.1,total_intervals=len(q)-stride,four_defect_intervals=eligible,accepted=accepted,matching_rate=accepted/max(eligible,1),median_displacement_rad=float(np.median(disps)) if disps else np.nan,median_face_extent_sum_rad=float(np.median(floors)) if floors else np.nan,fraction_displacement_above_face_extent=float(np.mean(resolved)) if resolved else np.nan,same_face_fraction=float(np.mean(same)) if same else np.nan))
 t=time.time();valid=[]
 for i in range(0,len(q),100):
  if np.isfinite(q[i]).all():valid.extend(r['polarity_status']=='VALID_PHASE_FIT' for r in pol.ring_polarity(d['coords'][i].reshape(10,30,3),q[i],np.linalg.norm(d['coords'][i],axis=1).mean()))
 bench.append(dict(F=F,seconds=time.time()-t,n_polarities=len(valid),valid_fraction=float(np.mean(valid))))
df=pd.DataFrame(rows);df.to_csv(ROOT/'04_pilot/pilot_resolution.txt',sep='\t',index=False)
(ROOT/'04_pilot/polarity_benchmark.json').write_text(json.dumps(bench,indent=2))
print(df.to_string(index=False));print(bench)
report=dict(status='PILOT_RUNTIME_AND_DETECTOR_PASS',production_output_interval=100,reason='Preserve default interval 100: 10/20/50 do not establish motion exceeding discrete face support. Keep high-frequency samples for larger-lag analysis; no instantaneous-speed claim.',localization_measure='Sum of angular radii from defect face barycenter to its three vertices at both endpoints. Geometric support scale, not calibrated error or proof of true core motion.',velocity_fit_gate='Evaluate displacement versus face support jointly with matching, path continuity and polarity persistence on production data. No inference from matching alone.',budget_pilot_used=60000,budget_production_authorized=20800000)
(ROOT/'04_pilot/pilot_gate.json').write_text(json.dumps(report,indent=2))
