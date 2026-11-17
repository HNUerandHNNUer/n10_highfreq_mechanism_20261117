import os,sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import pathlib,csv,numpy as np,pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT.parent))
import pairing_geometry_dynamics as geo
from sphere_collective_correlation import pt
def main():
 target=ROOT/'08_origin_data/defect_motion_highfreq.txt';fluct=[]
 columns=['F','branch_id','start_step','end_step','lag_time','defect_index','next_defect_index','track_id','matching_status','path_continuous','displacement_rad','dx','dy','dz','displacement_along_polarity','displacement_toward_initial_partner','polarity_valid_both','polarity_turn_rad','changed_face']
 with target.open('w',newline='',encoding='utf-8') as stream:
  writer=csv.writer(stream,delimiter='\t');writer.writerow(columns)
  for F in ['0','0.55','1','8']:
   for b in range(1,9):
    p=ROOT/'06_defect_detection/production'/f'F_{F}/branch_{b:02d}/frames.npz';d=ROOT/'07_dynamics/branches'/f'F_{F}/branch_{b:02d}'
    z=np.load(p);q=z['q'];faces=z['faces'];steps=z['steps'];a=np.load(d/'dynamics.npz');pol=a['p'];valid=a['valid'];ids=a['ids'];seg=a['segment']
    for i in range(len(q)-1):
     j=i+1
     if not np.isfinite(q[[i,j]]).all():continue
     p,st,_,disp=geo.match(q[i],q[j]);continuous=seg[i]>=0 and seg[i]==seg[j] and np.array_equal(ids[j,p],ids[i]);g=geo.pairing(q[i]);partners={int(x):int(y) for pair in g['pairs'] for x,y in [pair,pair[::-1]]}
     v=q[j,p]-np.einsum('ij,ij->i',q[i],q[j,p])[:,None]*q[i];length=np.linalg.norm(v,axis=1);v=np.divide(v,length[:,None],out=np.zeros_like(v),where=length[:,None]>1e-12)*disp[:,None]*5.175492;pp=pt(pol[j,p],q[j,p],q[i]);turn=np.arccos(np.clip(np.einsum('ij,ij->i',pol[i],pp),-1,1))
     for k in range(4):
      toward=geo.tangent(q[i,k],q[i,partners[k]]);ok=bool(valid[i,k] and valid[j,p[k]]);row=[F,b,int(steps[i]),int(steps[j]),1,k,int(p[k]),int(ids[i,k]),st,int(continuous),disp[k],*v[k],float(v[k]@pol[i,k]) if valid[i,k] else np.nan,float(v[k]@toward),int(ok),turn[k] if ok else np.nan,int(not np.array_equal(np.sort(faces[i,k]),np.sort(faces[j,p[k]])))];writer.writerow([format(x,'.12g') if isinstance(x,(float,np.floating)) else x for x in row])
    raw=pd.read_csv(d/'pair_angle_dynamics_by_lag.txt',sep='\t')
    for lag,g in raw.groupby('lag_time'):
     good=g[(g.matching_status=='ACCEPTED')&(g.path_continuous==1)]
     fluct.append(dict(F=F,branch_id=b,lag_time=lag,continuous_intervals=len(good),mean_frame_mean_displacement_rad=good.mean_displacement_rad.mean(),SD_frame_mean_displacement_rad=good.mean_displacement_rad.std(),mean_displacement_along_polarity=good.mean_displacement_along_polarity.mean(),SD_displacement_along_polarity=good.mean_displacement_along_polarity.std(),mean_displacement_toward_partner=good.mean_displacement_toward_partner.mean(),SD_displacement_toward_partner=good.mean_displacement_toward_partner.std(),mean_delta_theta_rad=good.delta_theta_fixed_rad.mean(),SD_delta_theta_rad=good.delta_theta_fixed_rad.std()))
 pd.DataFrame(fluct).to_csv(ROOT/'08_origin_data/displacement_fluctuations_by_lag.txt',sep='\t',index=False,float_format='%.12g')
 print('Individual high-frequency displacements and finite-lag fluctuations exported.')
if __name__=='__main__':main()
