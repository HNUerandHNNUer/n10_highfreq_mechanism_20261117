import base64, concurrent.futures, datetime, json, pathlib, subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]
BASE=ROOT.parents[2]
REMOTE=r'''
import os,json,time,subprocess,shutil,socket
def run(s):
 p=subprocess.run(s,shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,timeout=25)
 return p.stdout.strip()
def cpu():
 return {a[0]:list(map(int,a[1:])) for a in (l.split() for l in open('/proc/stat')) if a and a[0].startswith('cpu')}
a=cpu();time.sleep(1);b=cpu();usage={}
for k in a:
 d=[y-x for x,y in zip(a[k],b[k])];total=sum(d[:8]);usage[k]=100*(1-(d[3]+d[4])/max(total,1))
exe=run('command -v lmp') or '/home/user/.local/bin/lmp'
helptext=run(exe+' -h')
schedulers={s:run('command -v '+s) for s in ['sinfo','squeue','qstat','bjobs']}
print(json.dumps(dict(hostname=socket.gethostname(),user=run('id'),cpu_usage=usage,idle_cpu_count=sum(v<10 for k,v in usage.items() if k!='cpu'),affinity=sorted(os.sched_getaffinity(0)),memory=run('free -m'),disk=run('df -Pk /home/user'),load=run('uptime'),processes=run('ps -eo user,pid,ppid,pcpu,psr,comm,args --sort=-pcpu | head -65'),schedulers=schedulers,queue=run('sinfo; squeue -o "%.18i %.9P %.12j %.8u %.2t %.10M %.6D %R"') if schedulers['sinfo'] else run('qstat -f') if schedulers['qstat'] else 'none detected',executable=exe,executable_real=run('readlink -f '+exe),executable_sha256=run('sha256sum '+exe),has_bd_sphere='bd/sphere' in helptext,lammps_help=helptext,mpi=run('command -v mpirun; mpirun --version | head -4'),limits=run('ulimit -a'),python=run('python3 -c "import numpy,scipy;print(numpy.__version__,scipy.__version__)"'))))
'''
def ssh_args(node):
 return ['ssh','-i',str(pathlib.Path.home()/'.ssh/id_ed25519_codex_cluster'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-p',str(node['port']),'user@'+node['host']]
def audit(n):
 try:
  code=base64.b64encode(REMOTE.encode()).decode()
  p=subprocess.run(ssh_args(n)+['python3 -c "import base64;exec(base64.b64decode(\''+code+'\'))"'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
  r=dict(node=n,returncode=p.returncode,stderr=p.stderr)
  if p.returncode==0:r.update(json.loads(p.stdout))
  else:r['stdout']=p.stdout
 except Exception as e:r=dict(node=n,error=str(e))
 print(n['name'],r.get('hostname',r.get('error',r.get('stderr'))),'idle=',r.get('idle_cpu_count'),'bd=',r.get('has_bd_sphere'),flush=True)
 return r
if __name__=='__main__':
 nodes=json.loads((BASE/'cluster_nodes.json').read_text())
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex: rows=list(ex.map(audit,nodes))
 dest=ROOT/'00_manifest';dest.mkdir(exist_ok=True)
 (dest/'server_resource_report.json').write_text(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),servers=rows),indent=2),encoding='utf-8')
 (dest/'server_resource_report.txt').write_text('\n\n'.join(r['node']['name']+'\n'+json.dumps(r,indent=2) for r in rows),encoding='utf-8')
