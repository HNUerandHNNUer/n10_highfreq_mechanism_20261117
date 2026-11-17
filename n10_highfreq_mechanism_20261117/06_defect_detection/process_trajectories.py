import os,sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import pathlib,json,csv,re,time,concurrent.futures,importlib.util,hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(ROOT/'06_defect_detection'))
import sphere_nematic_parallel as detector
import pairing_geometry_dynamics as geometry
def frames(path):
 with path.open() as f:
  while True:
   line=f.readline()
   if not line:break
   assert line.strip()=='ITEM: TIMESTEP';step=int(f.readline())
   assert f.readline().strip()=='ITEM: NUMBER OF ATOMS';assert int(f.readline())==300
   assert f.readline().strip()=='ITEM: BOX BOUNDS pp pp pp';bounds=np.array([list(map(float,f.readline().split())) for _ in range(3)])
   assert f.readline().strip()=='ITEM: ATOMS id type x y z'
   a=np.array([list(map(float,f.readline().split())) for _ in range(300)])
   assert a.shape==(300,5) and np.isfinite(a).all() and np.array_equal(a[:,0],np.arange(1,301)) and (a[:,1]==1).all()
   yield step,bounds[:,1]-bounds[:,0],a[:,2:]
def process(task):
 stage,F,branch=task;t0=time.time();raw=ROOT/('04_pilot' if stage=='pilot' else '05_production')/'raw'/f'F_{F}'/f'branch_{branch:02d}'
 out=ROOT/'06_defect_detection'/stage/f'F_{F}'/f'branch_{branch:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'summary.json').exists():return json.loads((out/'summary.json').read_text())
 converted=out/'converted';defects=out/'defect_out';converted.mkdir(exist_ok=True);defects.mkdir(exist_ok=True)
 log=(raw/'stdout.log').read_text();assert 'ERROR' not in log and log.count('LAMMPS (')==1
 expected=[(5000,10000,10),(branch*100000,200000,100)][stage=='production']
 assert all(f'on 4 procs for {n} steps with 300 atoms' in log for n in expected[:2])
 settings=detector.Settings(chain_length=30,director_source='chains',smooth_k=0)
 counts=[];positions=[];geometries=[];diagnostics=[];qseq=[];locseq=[];faceseq=[];coords=[];steps=[]
 for index,(step,box,xyz) in enumerate(frames(raw/'trajectory.lammpstrj')):
  assert step==index*expected[2]
  p=converted/f'out-{step:010d}.xyz'
  with p.open('w',newline='\n') as f:
   f.write('300\nAtoms. Timestep: '+str(step)+', BoxSize: '+' '.join(format(x,'.17g') for x in box)+'\n')
   np.savetxt(f,np.column_stack((np.ones(300,int),xyz)),fmt=['%d','%.17g','%.17g','%.17g'])
  base=dict(F=F,branch_id=f'{branch:02d}',timestep=step,physical_time=step*.01)
  q=np.full((4,3),np.nan);loc=np.full(4,np.nan);faces=np.full((4,3),-1,int)
  try:
   loaded,_,_,_,_,_=detector.load_frame(p,settings);assert np.array_equal(xyz,loaded)
   r=detector.identify(loaded,settings=settings);d=r['diagnostics'];charge=r['double_charge'];plus=int((charge==1).sum());minus=int((charge==-1).sum());four=plus==4 and minus==0 and int(r['mask'].sum())==4
   detector.write_defect_xyz(defects/f'defect_out-{step:010d}.xyz',xyz,box,step,r)
   row=dict(**base,N_plus=plus,N_minus=minus,net_charge=d['net_charge'],detection_status=d['status'],four_defect_state=int(four),total_defects=int(r['mask'].sum()),max_edge_angle_rad=d['max_edge_angle_rad'],near_branch_edges=d['near_branch_edges'])
   diagnostics.append(dict(**base,**d))
   for j,ix in enumerate(np.flatnonzero(r['mask'])):
    v=r['positions'][ix];positions.append(dict(**base,defect_index=j,charge=charge[ix]/2,x=v[0],y=v[1],z=v[2]))
   if four:
    q=geometry.unit(r['positions'][charge==1]);faces=r['faces'][charge==1]
    loc=np.max(np.arccos(np.clip(np.einsum('ij,ikj->ik',q,r['u'][faces]),-1,1)),axis=1)
    g=geometry.pairing(q);gr=dict(**base,theta_pair_deg=np.degrees(g['theta_pair']),theta1_deg=np.degrees(g['theta'][0]),theta2_deg=np.degrees(g['theta'][1]),center_separation_deg=np.degrees(g['center_angle']),pairing_margin_deg=np.degrees(g['pairing_margin']))
    for k,(i,j) in enumerate(g['pairs']):gr[f'pair{k+1}_i']=int(i);gr[f'pair{k+1}_j']=int(j)
    for i in range(4):
     for j in range(i+1,4):gr[f'angle_{i}{j}_deg']=float(np.degrees(np.arccos(np.clip(q[i]@q[j],-1,1))))
    geometries.append(gr)
  except detector.ValidationError as e:
   row=dict(**base,N_plus=-1,N_minus=-1,net_charge=np.nan,detection_status='FAILED: '+str(e),four_defect_state=0,total_defects=-1,max_edge_angle_rad=np.nan,near_branch_edges=-1);diagnostics.append(row)
  counts.append(row);steps.append(step);qseq.append(q);locseq.append(loc);faceseq.append(faces);coords.append(xyz)
 assert len(counts)==expected[1]//expected[2]+1 and steps[-1]==expected[1]
 for name,rows in [('defect_counts_by_frame.txt',counts),('defect_positions_by_frame.txt',positions),('four_defect_geometry.txt',geometries)]:
  if rows:
   with (out/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
 (out/'diagnostics.jsonl').write_text('\n'.join(json.dumps(r) for r in diagnostics),encoding='utf-8')
 np.savez_compressed(out/'frames.npz',steps=steps,q=qseq,localization_radius=locseq,faces=faceseq,coords=coords)
 summary=dict(stage=stage,F=F,branch=branch,frames=len(counts),valid=sum(r['N_plus']>=0 for r in counts),four_defect=sum(r['four_defect_state'] for r in counts),seconds=time.time()-t0,detector_sha256=hashlib.sha256(pathlib.Path(detector.__file__).read_bytes()).hexdigest(),workers=4)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
 stage=sys.argv[1];branches=[0] if stage=='pilot' else list(range(1,9))
 tasks=[(stage,F,b) for b in branches for F in ['0','0.55','1','8']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(process,tasks):print(json.dumps(r),flush=True)
