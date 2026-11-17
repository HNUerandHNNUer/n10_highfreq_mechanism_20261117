import os,pathlib,subprocess,time,json
root=pathlib.Path(__file__).resolve().parent
def sample():
 a=list(map(int,open('/proc/stat').readline().split()[1:9]));time.sleep(1);b=list(map(int,open('/proc/stat').readline().split()[1:9]));d=[y-x for x,y in zip(a,b)]
 return os.cpu_count()*(d[3]+d[4])/max(sum(d),1)
for branch in range(1,9):
 d=root/('branch_%02d'%branch)
 while sample()<4.5:
  (d/'status.txt').write_text('WAITING_FOR_CPU_CAPACITY\n');time.sleep(20)
 rc=subprocess.call(['bash','submit.sh'],cwd=str(d))
 if rc:
  (root/'queue_failed.json').write_text(json.dumps(dict(branch=branch,exit_code=rc)))
  raise SystemExit(rc)
(root/'queue_completed.txt').write_text('All 8 branches completed\n')
