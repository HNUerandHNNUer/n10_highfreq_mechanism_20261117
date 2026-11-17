import sys,os
sys.dont_write_bytecode=True
import pathlib,json,hashlib,re,csv,datetime,shutil
import numpy as np,pandas as pd
ROOT=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atoms(p):
 reading=False;rows=[]
 for line in p.read_text().splitlines():
  s=line.split('#')[0].strip()
  if s=='Atoms':reading=True;continue
  if reading and s:
   if s[0].isalpha():break
   rows.append(s.split())
 return np.array(sorted(rows,key=lambda r:int(r[0])),float)
def main():
 source=json.loads((ROOT/'00_manifest/source_manifest.json').read_text());assert all(sha(pathlib.Path(r['path']))==r['sha256'] for r in source)
 jobs=json.loads((ROOT/'00_manifest/jobs.json').read_text());seeds=pd.read_csv(ROOT/'00_manifest/seed_manifest.txt',sep='\t',dtype={'branch_id':str});result=[]
 for job in jobs:
  if job['stage'] not in ['pilot','production']:continue
  assert job['status']=='COMPLETED' and job.get('downloaded')
  d=pathlib.Path(job['downloaded']);log=(d/'stdout.log').read_text();inp=(d/'bd.in').read_text();branch=int(job['branch_id']);F=job['F'];stage=job['stage'];expected=(5000,10000,10) if stage=='pilot' else (branch*100000,200000,100)
  loops=[(int(p),int(n),int(a)) for p,n,a in re.findall(r'on (\d+) procs for (\d+) steps with (\d+) atoms',log)]
  assert loops==[(4,expected[0],300),(4,expected[1],300)]
  assert 'ERROR' not in log and 'Lost atoms' not in log and log.count('LAMMPS (')==1
  assert int((d/'exit_code.txt').read_text())==0 and len(re.findall(r'^fix\s',inp,re.M))==1 and 'unfix' not in inp
  assert len(re.findall(r'^read_data\s',inp,re.M))==1 and inp.index('reset_timestep')>inp.index('run '+str(expected[0]))
  initial=atoms(d/'polymer.data');start=atoms(d/'production_start.data');end=atoms(d/'final.data');assert all(len(x)==300 for x in [initial,start,end])
  assert np.array_equal(initial[:,:3],start[:,:3]) and np.array_equal(initial[:,:3],end[:,:3])
  assert np.max(abs(start[:,3:6]-initial[:,3:6]))>1e-6
  trajectory=d/'trajectory.lammpstrj'
  with trajectory.open() as f:
   head=[next(f) for _ in range(9)];first=np.array([list(map(float,next(f).split())) for _ in range(300)])
  assert head[1].strip()=='0' and np.allclose(first[:,2:],start[:,3:6],rtol=0,atol=1e-14)
  seed=int(re.search(r'fix bd all bd/sphere 1000.0 1.0 \S+ (\d+) mchain 30',inp)[1]);match=seeds[(seeds.F==float(F))&(seeds.stage==stage)&(seeds.branch_id.astype(int)==branch)];assert len(match)==1 and seed==int(match.iloc[0].seed)
  row=dict(F=F,branch_id=job['branch_id'],stage=stage,server=job['server'],job_id=job['job_id'],job_pid=(d/'job_pid.txt').read_text().strip() if (d/'job_pid.txt').exists() else 'not_recorded_pilot',queue_pid=job.get('queue_pid',''),seed=seed,relaxation_steps=expected[0],production_steps=expected[1],output_interval=expected[2],mpi_ranks=4,cpus=','.join(map(str,job['cpus'])),executable_SHA256=job['executable_SHA256'],input_SHA256=sha(d/'bd.in'),trajectory_SHA256=sha(trajectory),status='COMPLETED_EXIT_0_VALIDATED',local_directory=str(d));result.append(row)
 pd.DataFrame(result).to_csv(ROOT/'00_manifest/job_manifest.txt',sep='\t',index=False)
 assert sum(r['relaxation_steps']+r['production_steps'] for r in result if r['stage']=='production')==20800000
 assert sum(r['relaxation_steps']+r['production_steps'] for r in result if r['stage']=='pilot')==60000
 seeds.status='COMPLETED_EXIT_0_VALIDATED';seeds.to_csv(ROOT/'00_manifest/seed_manifest.txt',sep='\t',index=False)
 review=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='PASS',validated_production_branches=32,validated_pilots=4,production_integrated_steps=20800000,pilot_integrated_steps=60000,all_original_source_hashes_unchanged=True,production_start_equals_dump0=True,production_start_differs_from_restored_input=True,one_continuous_bd_fix_per_job=True,mpi_ranks=4,readback_initial_mpi_mismatch='CPU2/CPU6 initial read-only attempts used incorrect launcher; corrected and revalidated before any integration',new_directory_only=True)
 (ROOT/'00_manifest/simulation_validation.json').write_text(json.dumps(review,indent=2))
 deps=['pairing_geometry_dynamics.py','pairing_field_mechanism.py','sphere_collective_correlation.py','sphere_spectral_effective.py','anisotropic_frank_validation_20261117/final_decision.json','anisotropic_restoring_projection_20261117/projection_summary.txt','anisotropic_restoring_projection_20261117/final_decision.json']
 snapshot=ROOT/'00_manifest/method_sources';snapshot.mkdir(exist_ok=True)
 manifests=[]
 for name in deps:
  p=ROOT.parent/name;dest=snapshot/name.replace('/','__');shutil.copy2(p,dest);manifests.append(dict(source=str(p),snapshot=str(dest),sha256=sha(p)))
 (ROOT/'00_manifest/method_source_manifest.json').write_text(json.dumps(manifests,indent=2))
 print(json.dumps(review))
if __name__=='__main__':main()
