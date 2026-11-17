import sys
sys.dont_write_bytecode=True
import pathlib,re,hashlib,json,shutil,importlib.util,csv
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=pathlib.Path(__file__).resolve().parent
BASE=ROOT.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(path,rows):
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def parse(p):
 lines=p.read_text().splitlines();n=int(lines[0]);assert len(lines)==n+2,(p,len(lines),n)
 step=int(re.search(r'Timestep:\s*(\d+)',lines[1])[1]);assert step==int(re.search(r'-(\d+)\.xyz',p.name)[1])
 box=np.array(list(map(float,lines[1].split('BoxSize:')[1].split())))
 a=np.array([list(map(float,l.split())) for l in lines[2:]])
 assert a.shape==(n,4) and np.isfinite(a).all()
 return lines,step,box,a
if __name__=='__main__':
 for name in ['00_manifest','01_initial_states','02_lammps_inputs','03_server_jobs','04_pilot','05_production','06_defect_detection','07_dynamics','08_origin_data','09_figures','10_reports']:(ROOT/name).mkdir(exist_ok=True)
 det=BASE/'pairing_field_support/reproducibility/core/sphere_nematic_parallel.py'
 snap=ROOT/'06_defect_detection/sphere_nematic_parallel.py';shutil.copy2(det,snap)
 spec=importlib.util.spec_from_file_location('fixed_detector',snap);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 settings=m.Settings(chain_length=30,director_source='chains',smooth_k=0)
 records=[];checks=[];sources=[dict(path=str(det),sha256=sha(det))];seeds=[]
 for fi,F in enumerate(['0','0.55','1','8']):
  src=BASE/f'F_{F}_passed';candidates=sorted((src/'defect_out').glob('defect_out-*.xyz'),key=lambda p:int(re.search(r'-(\d+)\.xyz',p.name)[1]),reverse=True)
  rejected=[]
  for p in candidates:
   try:lines,step,box,a=parse(p);break
   except Exception as e:rejected.append(dict(path=str(p),error=str(e)))
  else:raise RuntimeError('No complete frame '+F)
  bead=a[a[:,0]==1,1:];assert bead.shape==(300,3)
  dst=ROOT/'01_initial_states'/f'F_{F}';dst.mkdir(exist_ok=True)
  template=src/'polymer.data';s=template.read_text();out=s.splitlines(keepends=True);section='';atomlines=[];atoms=[];bonds=[];angles=[];bounds=[]
  for i,line in enumerate(out):
   text=line.split('#')[0].strip()
   if not text:continue
   if text in ['Masses','Atoms','Bonds','Angles','Velocities']:section=text;continue
   v=text.split()
   if len(v)==4 and v[2] in ['xlo','ylo','zlo']:bounds.append([float(v[0]),float(v[1])])
   if section=='Atoms':atomlines.append(i);atoms.append(v)
   if section=='Bonds':bonds.append(list(map(int,v)))
   if section=='Angles':angles.append(list(map(int,v)))
  assert len(atoms)==300 and len(bonds)==290 and len(angles)==280
  assert [int(v[0]) for v in atoms]==list(range(1,301))
  assert all(int(v[1])==(i//30)+1 and int(v[2])==1 for i,v in enumerate(atoms))
  expected_b=[(j,j+1) for j in range(1,301) if j%30]
  expected_a=[(j,j+1,j+2) for j in range(1,301) if j%30 not in [0,29]]
  assert [tuple(v[2:]) for v in bonds]==expected_b
  assert [tuple(v[2:]) for v in angles]==expected_a
  bounds=np.array(bounds);assert bounds.shape==(3,2) and np.allclose(bounds[:,1]-bounds[:,0],box,rtol=0,atol=1e-12)
  assert np.allclose(bounds.mean(axis=1),0,atol=1e-12)
  for i,(lin,v) in enumerate(zip(atomlines,atoms)):
   assert len(v)==6,'Unexpected image flags: requires explicit treatment'
   out[lin]=' '.join(v[:3])+' '+' '.join(format(x,'.17g') for x in bead[i])+'\n'
  data=dst/'polymer.data';data.write_text(''.join(out),encoding='ascii')
  converted=dst/f'out-{step:010d}.xyz';converted.write_text('300\n'+lines[1]+'\n'+'\n'.join(l for l in lines[2:] if l.split()[0]=='1')+'\n',encoding='ascii')
  res=m.identify(bead,settings=settings);q=res['double_charge'];position_errors={}
  for typ,charge in [(2,1),(3,-1)]:
   old=a[a[:,0]==typ,1:];new=res['positions'][q==charge];assert len(old)==len(new),(F,typ,len(old),len(new))
   if len(old):
    distance=np.linalg.norm(old[:,None,:]-new[None,:,:],axis=2);ii,jj=linear_sum_assignment(distance);err=float(distance[ii,jj].max());assert err<1e-10,(F,err)
   else:err=0.
   position_errors[str(typ)]=err
  m.write_defect_xyz(dst/f'recomputed_defect_out-{step:010d}.xyz',bead,box,step,res)
  check=dict(F=F,source=str(p),rejected_incomplete_later_frames=rejected,position_errors=position_errors,diagnostics=res['diagnostics'],status='PASS');checks.append(check)
  rec=dict(F=F,source_xyz=str(p),source_timestep=step,source_SHA256=sha(p),initial_data_SHA256=sha(data),bead_count=300,bond_count=290,angle_count=280,box_size=' '.join(map(str,box)),R=box[0]/2-2.5,radial_min=float(np.linalg.norm(bead,axis=1).min()),radial_max=float(np.linalg.norm(bead,axis=1).max()),validation_status='LOCAL_TOPOLOGY_AND_DETECTOR_PASS_LAMMPS_READBACK_PENDING');records.append(rec)
  for source in [template,src/'bd.in',p]:sources.append(dict(path=str(source),sha256=sha(source)))
  commands=[l.strip().split('#')[0].strip() for l in (src/'bd.in').read_text().splitlines()];commands=[l for l in commands if l]
  keys=['units','dimension','boundary','atom_style','neighbor','neigh_modify','special_bonds','comm_modify','group','pair_style','pair_coeff','pair_modify','bond_style','bond_coeff','angle_style','angle_coeff','timestep']
  retained={k:[l for l in commands if l.split()[0]==k] for k in keys}
  header='\n'.join(sum([retained[k] for k in ['units','dimension','boundary','atom_style']],[]))+'\natom_modify map array\nread_data polymer.data\n'
  header+='\n'.join(sum([retained[k] for k in keys if k not in ['units','dimension','boundary','atom_style']],[]))+'\nthermo_style custom step atoms bonds angles temp ke pe etotal press\nthermo 1000\n'
  (dst/'readback.in').write_text(header+'write_data readback.data\n',encoding='ascii')
  for branch in range(9):
   pilot=branch==0;seed=17110001+fi*10000+branch*101;relax=5000 if pilot else branch*100000;prod=10000 if pilot else 200000;interval=10 if pilot else 100
   folder=ROOT/'02_lammps_inputs'/('pilot' if pilot else 'production')/f'F_{F}'/f'branch_{branch:02d}';folder.mkdir(parents=True,exist_ok=True);shutil.copy2(data,folder/'polymer.data')
   deck=header+f'fix bd all bd/sphere 1000.0 1.0 {F} {seed} mchain 30\nrun {relax}\nreset_timestep 0\nwrite_data production_start.data\ndump trajectory all custom {interval} trajectory.lammpstrj id type x y z\ndump_modify trajectory sort id format float %.17g\nrun {prod}\nwrite_data final.data\nwrite_restart final.restart\n'
   (folder/'bd.in').write_text(deck,encoding='ascii')
   seeds.append(dict(F=F,branch_id=f'{branch:02d}',stage='pilot' if pilot else 'production',seed=seed,relaxation_steps=relax,production_steps=prod,output_interval=interval,status='PREPARED_NOT_SUBMITTED'))
  print(F,'step',step,'count',len(bead),'detector',res['diagnostics']['charge_counts'],'position errors',position_errors,flush=True)
 for source in (BASE.parents[1]/'fix_source').glob('fix_bd_sphere*'):
  if source.is_file():sources.append(dict(path=str(source),sha256=sha(source)))
 table(ROOT/'00_manifest/initial_state_manifest.txt',records);table(ROOT/'00_manifest/seed_manifest.txt',seeds)
 (ROOT/'00_manifest/detector_consistency.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 (ROOT/'00_manifest/source_manifest.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
 (ROOT/'00_manifest/simulation_status.json').write_text(json.dumps(dict(stage='preflight',pilot_budget=60000,production_budget=20800000,submitted_steps=0,branches=seeds),indent=2),encoding='utf-8')
 assert sum(x['relaxation_steps']+x['production_steps'] for x in seeds if x['stage']=='production')==20800000
