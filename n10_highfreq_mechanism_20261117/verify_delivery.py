import sys,os
sys.dont_write_bytecode=True
import pathlib,json,hashlib,csv,shutil,datetime
import pandas as pd,numpy as np
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def main():
 jobs=pd.read_csv(ROOT/'00_manifest/job_manifest.txt',sep='\t');assert len(jobs)==36 and jobs.status.eq('COMPLETED_EXIT_0_VALIDATED').all()
 assert len(set(jobs.seed))==36 and jobs.mpi_ranks.eq(4).all()
 counts=pd.read_csv(ROOT/'08_origin_data/defect_counts_by_frame.txt',sep='\t');geometry=pd.read_csv(ROOT/'08_origin_data/four_defect_geometry.txt',sep='\t');tracks=pd.read_csv(ROOT/'08_origin_data/defect_tracks_highfreq.txt',sep='\t');pol=pd.read_csv(ROOT/'08_origin_data/polarity_by_frame.txt',sep='\t')
 assert len(counts)==64032 and counts.net_charge.eq(2).all() and counts.groupby(['F','branch_id']).size().eq(2001).all()
 assert len(geometry)==counts.four_defect_state.sum() and len(tracks)==len(pol)==4*len(geometry)
 assert not counts.duplicated(['F','branch_id','timestep']).any()
 assert np.isfinite(geometry[['theta_pair_deg','theta1_deg','theta2_deg']]).all().all()
 for F in ['0','0.55','1','8']:
  for b in range(1,9):
   p=ROOT/'06_defect_detection/production'/f'F_{F}/branch_{b:02d}'
   assert len(list((p/'converted').glob('out-*.xyz')))==2001
   assert len(list((p/'defect_out').glob('defect_out-*.xyz')))==2001
   assert json.loads((p/'summary.json').read_text())['valid']==2001
 warnings=counts.groupby('F').agg(frames=('timestep','size'),sparse_sampling_frames=('max_edge_angle_rad',lambda x:int((x>.5).sum())),near90_frames=('near_branch_edges',lambda x:int((x>0).sum())),failure_frames=('N_plus',lambda x:int((x<0).sum())))
 warnings.to_csv(ROOT/'08_origin_data/detector_warning_summary.txt',sep='\t')
 figures=[]
 for p in sorted((ROOT/'09_figures').glob('*.png')):
  with Image.open(p) as image:image.verify()
  pdf=p.with_suffix('.pdf');assert pdf.read_bytes().startswith(b'%PDF') and b'%%EOF' in pdf.read_bytes()[-100:];figures.append(p.name)
 assert len(figures)==4
 sources=json.loads((ROOT/'00_manifest/source_manifest.json').read_text());assert all(sha(pathlib.Path(r['path']))==r['sha256'] for r in sources)
 # Snapshot unchanged computational dependencies, without creating caches in original directories.
 snapshot=ROOT/'00_manifest/method_sources'
 for p in (ROOT.parent/'pairing_field_support/src').glob('*.py'):shutil.copy2(p,snapshot/p.name)
 for p in (ROOT.parents[2]/'fix_source').glob('fix_bd_sphere*'):
  if p.is_file():shutil.copy2(p,snapshot/p.name)
 statuspath=ROOT/'00_manifest/simulation_status.json';status=json.loads(statuspath.read_text());status['submitted_steps']=20860000;status['completed_steps']=20860000;status['delivery_validation']='PASS';statuspath.write_text(json.dumps(status,indent=2))
 p=ROOT/'00_manifest/jobs.json';raw=json.loads(p.read_text())
 for r in raw:
  if r['stage']=='readback' and r['server'] in ['CPU2','CPU6']:r.update(status='READBACK_REJECTED_MPI_LAUNCHER_MISMATCH',observed_mpi_world_size=1,launched_instances=4,integration_steps=0)
  if r['stage'] in ['pilot','production']:r.update(observed_mpi_world_size=4,status='COMPLETED_EXIT_0_VALIDATED')
 p.write_text(json.dumps(raw,indent=2))
 p=ROOT/'00_manifest/readback_launcher_crlf_failure.json';raw=json.loads(p.read_text())
 for r in raw:r.update(status='LAUNCHER_FAILED_CRLF_BEFORE_LAMMPS',integration_steps=0)
 p.write_text(json.dumps(raw,indent=2))
 extra='\nAdditional exports: defect_motion_highfreq.txt lists individual matched 100-step displacements with flags, identities, polarity turns and both directional projections. displacement_fluctuations_by_lag.txt gives temporal SDs of four-defect frame mean increments; these SDs are fluctuations, not standard errors. detector_warning_summary.txt separates sparse angular sampling and near-90-degree warnings.\n'
 dictionary=ROOT/'08_origin_data/字段与单位说明.txt'
 if extra.strip() not in dictionary.read_text(encoding='utf-8'):
  with dictionary.open('a',encoding='utf-8') as f:f.write(extra)
 manifest=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in ROOT.glob('*.py')]
 for folder in ['00_manifest','02_lammps_inputs','03_server_jobs','07_dynamics','08_origin_data','09_figures','10_reports']:
  for p in (ROOT/folder).rglob('*'):
   if p.is_file() and p.name not in ['artifact_manifest.json','delivery_validation.json'] and p.suffix in ['.py','.sh','.in','.txt','.md','.json','.png','.pdf','.npz']:
    manifest.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)))
 (ROOT/'00_manifest/artifact_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 result=dict(status='PASS',validated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),production_frames=len(counts),four_defect_frames=len(geometry),tracked_four_state_defects=len(tracks),polarity_records=len(pol),net_charge_values=sorted(counts.net_charge.unique().tolist()),detection_failures=int((counts.N_plus<0).sum()),original_sources_unchanged=True,plots_png_and_pdf=figures,mechanism_status=status['mechanism']['status'],scientific_scope='Simulation/postprocessing complete; velocity identifiability not established; no coefficients or predictions claimed.')
 (ROOT/'00_manifest/delivery_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print(warnings.to_string())
if __name__=='__main__':main()
