import sys
sys.dont_write_bytecode=True
import json,pathlib,shlex,base64
import manage
ROOT=manage.ROOT
if __name__=='__main__':
 gate=json.loads((ROOT/'04_pilot/pilot_gate.json').read_text());assert gate['status']=='PILOT_RUNTIME_AND_DETECTOR_PASS'
 path=ROOT/'00_manifest/jobs.json';rows=json.loads(path.read_text());assert not any(r['stage']=='production' for r in rows),'Already staged or submitted; inspect manifest before any recovery'
 for F in manage.ALLOC:
  assert any(r['stage']=='pilot' and r['F']==F and r['status']=='COMPLETED' and r.get('downloaded') for r in rows)
  for branch in range(1,9):
   rows.append(manage.submit(F,branch,'production',launch=False));path.write_text(json.dumps(rows,indent=2))
  n,cpus=manage.ALLOC[F]
  script='''import os,pathlib,subprocess,time,json
root=pathlib.Path(__file__).resolve().parent
def sample():
 a=list(map(int,open('/proc/stat').readline().split()[1:9]));time.sleep(1);b=list(map(int,open('/proc/stat').readline().split()[1:9]));d=[y-x for x,y in zip(a,b)]
 return os.cpu_count()*(d[3]+d[4])/max(sum(d),1)
for branch in range(1,9):
 d=root/('branch_%02d'%branch)
 while sample()<3.9:
  (d/'status.txt').write_text('WAITING_FOR_CPU_CAPACITY\\n');time.sleep(20)
 rc=subprocess.call(['bash','submit.sh'],cwd=str(d))
 if rc:
  (root/'queue_failed.json').write_text(json.dumps(dict(branch=branch,exit_code=rc)))
  raise SystemExit(rc)
(root/'queue_completed.txt').write_text('All 8 branches completed\\n')
'''
  local=ROOT/'03_server_jobs/queue_scripts'/f'F_{F}';local.mkdir(parents=True,exist_ok=True);(local/'queue.py').write_bytes(script.encode())
  remote=f'{manage.REMOTE}/production/F_{F}';manage.upload(n,local,remote)
  code=f"import subprocess,pathlib;d=pathlib.Path({remote!r});f=open(d/'queue.log','ab');p=subprocess.Popen(['python3',str(d/'queue.py')],cwd=str(d),stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True);(d/'queue_pid.txt').write_text(str(p.pid));print(p.pid)"
  encoded=base64.b64encode(code.encode()).decode();res=manage.ssh(n,'python3 -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(encoded)+'))'),text=True)
  assert res.returncode==0,res.stderr
  for r in rows:
   if r['stage']=='production' and r['F']==F:r['queue_pid']=res.stdout.strip()
  path.write_text(json.dumps(rows,indent=2));print(F,n,'queue PID',res.stdout.strip(),'8 sequential MPI4 tasks',flush=True)
 status=json.loads((ROOT/'00_manifest/simulation_status.json').read_text());status.update(stage='PRODUCTION_SUBMITTED',pilot_completed_steps=60000,production_submitted_steps=20800000);(ROOT/'00_manifest/simulation_status.json').write_text(json.dumps(status,indent=2))
