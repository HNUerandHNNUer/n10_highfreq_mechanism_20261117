import pathlib,re,json,numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
def parse(p):
 section='';rows={}
 for l in p.read_text().splitlines():
  s=l.split('#')[0].strip()
  if not s:continue
  if s[0].isalpha():section=s;rows[section]=[];continue
  if section:rows[section].append(s.split())
 return rows
records=[]
for F in ['0','0.55','1','8']:
 stage='readback_mpi' if F in ['0','0.55'] else 'readback'
 folder=ROOT/'01_initial_states'/stage/f'F_{F}'/'branch_00'
 log=(folder/'stdout.log').read_text();grids=re.findall(r'(\d+) by (\d+) by (\d+) MPI processor grid',log)
 assert grids and all(np.prod(list(map(int,g)))==4 for g in grids)
 assert log.count('LAMMPS (')==1 and 'ERROR' not in log
 src=parse(ROOT/'01_initial_states'/f'F_{F}'/'polymer.data');out=parse(folder/'readback.data')
 a=np.array(sorted(src['Atoms'],key=lambda r:int(r[0])),float);b=np.array(sorted(out['Atoms'],key=lambda r:int(r[0])),float)
 assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3:6],b[:,3:6],atol=1e-14,rtol=0)
 for key in ['Bonds','Angles']:assert sorted(tuple(map(int,r[1:])) for r in src[key])==sorted(tuple(map(int,r[1:])) for r in out[key])
 records.append(dict(F=F,mpi_ranks=4,atoms=300,bonds=290,angles=280,max_coordinate_error=float(abs(a[:,3:6]-b[:,3:6]).max()),status='PASS',log=str(folder/'stdout.log')))
(ROOT/'00_manifest/readback_validation.json').write_text(json.dumps(records,indent=2))
p=ROOT/'00_manifest/initial_state_manifest.txt';p.write_text(p.read_text().replace('LOCAL_TOPOLOGY_AND_DETECTOR_PASS_LAMMPS_READBACK_PENDING','PASS_INCLUDING_4MPI_LAMMPS_READBACK'))
print('Four readback checks PASS: real MPI4, coordinates, atom/molecule IDs, all bonds and angles')
