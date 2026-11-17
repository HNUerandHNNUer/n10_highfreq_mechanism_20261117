import sys
sys.dont_write_bytecode=True
import json,pathlib,subprocess,shlex,tarfile,io,concurrent.futures,csv
from audit_servers import ssh_args
ROOT=pathlib.Path(__file__).resolve().parents[1]
REMOTE='/home/user/n10_highfreq_mechanism_20261117'
AUDIT=json.loads((ROOT/'00_manifest/server_resource_report.json').read_text())['servers']
NODES={r['node']['name']:r for r in AUDIT}
ALLOC={'0':('CPU2',[16,18,20,22]),'0.55':('CPU6',[16,18,26,30]),'1':('GPU3',[6,8,10,11]),'8':('GPU5',[8,9,10,11])}
def ssh(n,cmd,**kw):
 if kw.get('text'):kw.update(encoding='utf-8',errors='replace')
 return subprocess.run(ssh_args(NODES[n]['node'])+[cmd],capture_output=True,timeout=120,**kw)
def upload(n,local,remote):
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w') as t:
  for p in local.iterdir():
   if p.is_file():t.add(p,arcname=p.name)
 r=ssh(n,'mkdir -p '+shlex.quote(remote)+' && tar -xf - -C '+shlex.quote(remote),input=buf.getvalue())
 assert r.returncode==0,r.stderr
def submit(F,branch,stage,launch=True):
 n,cpus=ALLOC[F];rec=NODES[n];assert rec['has_bd_sphere'] and not any(rec['schedulers'].values())
 local=ROOT/'02_lammps_inputs'/stage/f'F_{F}'/f'branch_{branch:02d}'
 if stage.startswith('readback'):local=ROOT/'01_initial_states'/f'F_{F}'
 remote=f'{REMOTE}/{stage}/F_{F}/branch_{branch:02d}'
 exe=rec['executable_real'];infile='readback.in' if stage.startswith('readback') else 'bd.in'
 wrapper='#!/bin/bash\nset -eu\ncpus=('+ ' '.join(map(str,cpus))+')\nrank=${OMPI_COMM_WORLD_LOCAL_RANK:-${PMI_RANK:?}}\nexec taskset -c "${cpus[$rank]}" '+shlex.quote(exe)+' -nonbuf -in '+infile+'\n'
 (local/'rank.sh').write_bytes(wrapper.encode('ascii'))
 launcher='/home/user/anaconda3/bin/mpiexec -n 4' if n.startswith('CPU') else 'mpirun --nooversubscribe --bind-to none -np 4'
 runner='#!/bin/bash\nset -u\ncd '+shlex.quote(remote)+'\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C\nif ! mkdir .launch_once; then exit 99; fi\nprintf "RUNNING\\n" > status.txt\n'+launcher+' bash rank.sh > stdout.log 2> stderr.log\nrc=$?\nprintf "%s\\n" "$rc" > exit_code.txt\nif [ "$rc" -eq 0 ]; then printf "COMPLETED\\n" > status.txt; else printf "FAILED\\n" > status.txt; fi\nexit "$rc"\n'
 runner=runner.replace('printf "RUNNING', 'echo $$ > job_pid.txt\nprintf "RUNNING')
 (local/'submit.sh').write_bytes(runner.encode('ascii'))
 # Record scripts in a dedicated audit folder, and never overwrite remote results.
 audit=ROOT/'03_server_jobs'/stage/f'F_{F}'/f'branch_{branch:02d}';audit.mkdir(parents=True,exist_ok=True)
 for file in ['rank.sh','submit.sh']:(audit/file).write_bytes((local/file).read_bytes())
 check=ssh(n,'test -e '+shlex.quote(remote+'/.launch_once'),text=True)
 assert check.returncode==1,'Remote job already launched: '+remote
 upload(n,local,remote)
 if not launch:return dict(F=F,branch_id=f'{branch:02d}',stage=stage,server=n,job_id=f'{n}:{stage}:F_{F}:branch_{branch:02d}',remote=remote,cpus=cpus,mpi_ranks=4,executable_SHA256=rec['executable_sha256'].split()[0],status='QUEUED_IN_PROJECT')
 result=ssh(n,'cd '+shlex.quote(remote)+' && nohup bash submit.sh > launcher.log 2>&1 < /dev/null &',text=True)
 assert result.returncode==0,result.stderr
 # PID is an actual process identifier on nodes without a scheduler.
 state=ssh(n,'cd '+shlex.quote(remote)+'; cat status.txt 2>/dev/null; pgrep -af '+shlex.quote('bash submit.sh')+' || true',text=True)
 return dict(F=F,branch_id=f'{branch:02d}',stage=stage,server=n,job_id=f'{n}:{stage}:F_{F}:branch_{branch:02d}',remote=remote,cpus=cpus,mpi_ranks=4,executable_SHA256=rec['executable_sha256'].split()[0],status='SUBMITTED',status_query=state.stdout)
def collect(r):
 if r.get('downloaded'):return r
 n=r['server'];remote=r['remote'];q=ssh(n,'cd '+shlex.quote(remote)+'; cat status.txt; cat exit_code.txt 2>/dev/null; tail -n 3 stdout.log 2>/dev/null',text=True)
 text=q.stdout;print(r['job_id'],text.strip().replace('\n',' | '),flush=True)
 r['status']='COMPLETED' if text.startswith('COMPLETED\n0\n') else 'FAILED' if text.startswith('FAILED') else 'RUNNING'
 if r['status'] in ['COMPLETED','FAILED'] and not r.get('downloaded'):
  dest=ROOT/('01_initial_states' if r['stage'].startswith('readback') else '04_pilot' if r['stage']=='pilot' else '05_production')/(r['stage'] if r['stage'].startswith('readback') else 'raw')/f"F_{r['F']}"/f"branch_{r['branch_id']}";dest.mkdir(parents=True,exist_ok=True)
  result=ssh(n,'tar -cf - -C '+shlex.quote(remote)+' .')
  assert result.returncode==0,result.stderr
  with tarfile.open(fileobj=io.BytesIO(result.stdout)) as t:
   for member in t.getmembers():
    assert (dest/member.name).resolve().is_relative_to(dest.resolve())
   t.extractall(dest,filter='data')
  r['downloaded']=str(dest)
 return r
if __name__=='__main__':
 manifest=ROOT/'00_manifest/jobs.json';rows=json.loads(manifest.read_text()) if manifest.exists() else []
 mode=sys.argv[1]
 if mode in ['readback','pilot','production']:
  branches=[0] if mode!='production' else [int(x) for x in sys.argv[2:]]
  for branch in branches:
   for F in ALLOC:
    assert not any(r['F']==F and r['stage']==mode and r['branch_id']==f'{branch:02d}' for r in rows)
    row=submit(F,branch,mode);rows.append(row);manifest.write_text(json.dumps(rows,indent=2),encoding='utf-8');print(row['job_id'],row['status_query'],flush=True)
 elif mode=='poll':
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(collect,rows))
 manifest.write_text(json.dumps(rows,indent=2),encoding='utf-8')
 with (ROOT/'00_manifest/job_manifest.txt').open('w',newline='',encoding='utf-8') as f:
  keys=['F','branch_id','stage','server','job_id','mpi_ranks','cpus','executable_SHA256','status','remote'];w=csv.DictWriter(f,fieldnames=keys,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(rows)
