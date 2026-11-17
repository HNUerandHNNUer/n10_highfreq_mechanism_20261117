import os,sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import pathlib,json,time,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT.parent))
import pairing_geometry_dynamics as geo
OUT=ROOT/'08_origin_data';FIG=ROOT/'09_figures';REPORT=ROOT/'10_reports'
def write(df,name):df.to_csv(OUT/name,sep='\t',index=False,float_format='%.12g')
def md(df):
 def cell(v):return format(v,'.5g') if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(cell(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
def merge(paths,target):
 with target.open('wb') as dest:
  for i,p in enumerate(paths):
   with p.open('rb') as src:
    header=src.readline()
    if i==0:dest.write(header)
    shutil.copyfileobj(src,dest)
def picture(fig,name):
 for ext in ['png','pdf']:fig.savefig(FIG/(name+'.'+ext),dpi=200,bbox_inches='tight')
 plt.close(fig)
def main():
 expected=[(F,b) for F in ['0','0.55','1','8'] for b in range(1,9)]
 while any(not (ROOT/'07_dynamics/branches'/f'F_{F}/branch_{b:02d}/summary.json').exists() for F,b in expected):time.sleep(5)
 sources=[ROOT/'06_defect_detection/production'/f'F_{F}/branch_{b:02d}' for F,b in expected]
 dynamics=[ROOT/'07_dynamics/branches'/f'F_{F}/branch_{b:02d}' for F,b in expected]
 for name in ['defect_counts_by_frame.txt','defect_positions_by_frame.txt','four_defect_geometry.txt']:merge([d/name for d in sources],OUT/name)
 for name in ['defect_tracks_highfreq.txt','tracking_events.txt','pair_angle_dynamics_by_lag.txt','polarity_by_frame.txt']:merge([d/name for d in dynamics],OUT/name)
 counts=pd.read_csv(OUT/'defect_counts_by_frame.txt',sep='\t');geom=pd.read_csv(OUT/'four_defect_geometry.txt',sep='\t');lags=pd.concat([pd.read_csv(d/'lag_summary.txt',sep='\t') for d in dynamics],ignore_index=True);pol=pd.read_csv(OUT/'polarity_by_frame.txt',sep='\t');events=pd.read_csv(OUT/'tracking_events.txt',sep='\t')
 assert len(counts)==64032 and not counts.duplicated(['F','branch_id','timestep']).any()
 write(lags,'tracking_resolution_by_branch.txt')
 branchstats=[];mesh=[];raw_summaries=[]
 for (F,b),source,d in zip(expected,sources,dynamics):
  cc=counts[(counts.F==float(F))&(counts.branch_id==b)];gg=geom[(geom.F==float(F))&(geom.branch_id==b)];pp=pol[(pol.F==float(F))&(pol.branch_id==b)]
  branchstats.append(dict(F=float(F),branch_id=b,relaxation_steps=b*100000,production_steps=200000,seed=17110001+['0','0.55','1','8'].index(F)*10000+b*101,frames=len(cc),valid_frames=int((cc.N_plus>=0).sum()),four_defect_frames=int(cc.four_defect_state.sum()),four_defect_fraction=cc.four_defect_state.mean(),net_charge_min=cc.net_charge.min(),net_charge_max=cc.net_charge.max(),mean_pair_angle_deg=gg.theta_pair_deg.mean(),SD_pair_angle_deg=gg.theta_pair_deg.std(),valid_polarity_fraction=pp.polarity_status.eq('VALID_PHASE_FIT').mean(),warning_frames=int(cc.detection_status.ne('topology_valid').sum()),partner_switches=int(events[(events.F==float(F))&(events.branch_id==b)].partner_switch.sum())))
  z=np.load(source/'frames.npz');q=z['q'];faces=z['faces'];changed=[];same=[]
  for i in range(len(q)-1):
   if not np.isfinite(q[i:i+2]).all():continue
   p,st,_,disp=geo.match(q[i],q[i+1])
   if st!='ACCEPTED':continue
   unchanged=np.all(np.sort(faces[i],axis=1)==np.sort(faces[i+1,p],axis=1),axis=1);same.extend(disp[unchanged]);changed.extend(disp[~unchanged])
  mesh.append(dict(F=float(F),branch_id=b,lag_time=1,changed_face_defect_intervals=len(changed),same_face_defect_intervals=len(same),median_changed_face_displacement_rad=np.median(changed),median_same_face_displacement_rad=np.median(same),changed_face_Q25_rad=np.quantile(changed,.25),changed_face_Q75_rad=np.quantile(changed,.75)))
  raw=pd.read_csv(d/'pair_angle_dynamics_by_lag.txt',sep='\t');motion=raw[['F','branch_id','start_step','end_step','lag_time','matching_status','path_continuous','partner_switches','all4_polarity_valid','mean_polarity_dot','max_polarity_turn_rad','mean_displacement_along_polarity','mean_displacement_toward_partner']];motion.to_csv(d/'polarity_motion_highfreq.txt',sep='\t',index=False,float_format='%.12g')
  for lag,ss in raw.groupby('lag_time'):
   good=ss[(ss.matching_status=='ACCEPTED')&(ss.path_continuous==1)];jump=np.median(changed)
   raw_summaries.append(dict(F=float(F),branch_id=b,lag_time=lag,continuous_intervals=len(good),median_continuous_displacement_rad=good.median_displacement_rad.median(),mesh_switch_displacement_rad=jump,median_continuous_over_mesh_switch=good.median_displacement_rad.median()/jump,median_continuous_polarity_dot=good.mean_polarity_dot.median(),fraction_endpoint_matches_with_path=float(good.shape[0]/max((ss.matching_status=='ACCEPTED').sum(),1))))
 merge([d/'polarity_motion_highfreq.txt' for d in dynamics],OUT/'polarity_motion_highfreq.txt')
 branches=pd.DataFrame(branchstats);meshes=pd.DataFrame(mesh);rawstats=pd.DataFrame(raw_summaries);write(branches,'branch_statistics.txt');write(meshes,'mesh_switch_diagnostic.txt');write(rawstats,'continuous_path_resolution.txt')
 summary=branches.groupby('F').agg(frames=('frames','sum'),valid_frames=('valid_frames','sum'),four_defect_frames=('four_defect_frames','sum'),mean_pair_angle_deg=('mean_pair_angle_deg','mean'),SD_of_branch_mean_angle_deg=('mean_pair_angle_deg','std'),valid_polarity_fraction=('valid_polarity_fraction','mean'),warning_frames=('warning_frames','sum'),partner_switches=('partner_switches','sum')).reset_index();summary['four_defect_fraction']=summary.four_defect_frames/summary.frames;write(summary,'activity_summary.txt')
 pooled=lags.groupby(['F','lag_time']).agg(total_intervals=('total_intervals','sum'),four_endpoint_intervals=('four_endpoint_intervals','sum'),accepted_intervals=('accepted_intervals','sum'),continuous_intervals=('continuous_intervals','sum'),stable_polarity_partner_intervals=('stable_polarity_partner_intervals','sum'),support_resolved_stable_intervals=('support_resolved_stable_intervals','sum'),resolved_nonoverlapping_intervals=('resolved_nonoverlapping_intervals','sum'),median_displacement_rad=('median_displacement_rad','median'),median_face_extent_sum_rad=('median_face_extent_sum_rad','median'),mean_polarity_dot=('mean_polarity_dot','mean'),mean_displacement_along_polarity=('mean_displacement_along_polarity','mean'),mean_displacement_toward_partner=('mean_displacement_toward_partner','mean')).reset_index();pooled['matching_rate']=pooled.accepted_intervals/pooled.four_endpoint_intervals;pooled['continuous_fraction_all']=pooled.continuous_intervals/pooled.total_intervals;write(pooled,'tracking_resolution_summary.txt')
 # An evidence-dependent stop: inspect any passing candidates rather than emit a predetermined failure.
 if pooled.support_resolved_stable_intervals.sum()>0:raise RuntimeError('Some conservative resolution candidates exist; inspect and test before deciding model gate.')
 gate=dict(status='STOP_NO_VALIDATED_VELOCITY_WINDOW',tested_lag_time=[1,2,5,10,20,50,100,200,500,1000],tracking_match_gap=.2,tracking_displacement_rule='less than half nearest same-sign spacing at both ends',support_diagnostic='sum of face barycenter-to-vertex angular extents; geometric support, not calibrated position error',polarity_stability_diagnostic='endpoint maximum parallel-transported polarity turn below pi/4; diagnostic only, detector and identity rules unchanged',n_support_resolved_continuous_stable_intervals=int(pooled.support_resolved_stable_intervals.sum()),coefficients_fitted=False,heldout_prediction_issued=False,steady_angle_prediction_issued=False,train_branches=[1,2,3,4,5,6],test_branches=[7,8],interpretation='Insufficient resolution for requested instantaneous active/elastic separation; not a physical rejection of active pairing or of all Frank models.')
 (REPORT/'mechanism_gate.json').write_text(json.dumps(gate,indent=2))
 status=pd.DataFrame([dict(F=f,status=gate['status'],reason='No validated motion interval jointly clears spatial support, continuous identity, partner and polarity diagnostics',coefficients_fitted=False) for f in [0,.55,1,8]])
 write(status,'elastic_active_motion_fit.txt');write(pd.DataFrame([dict(F=f,train_branches='01-06',test_branches='07-08',elastic_only='NOT_FITTED_RESOLUTION_GATE',polarity_only='NOT_FITTED_RESOLUTION_GATE',combined='NOT_FITTED_RESOLUTION_GATE',steady_angle_prediction='NOT_ISSUED') for f in [0,.55,1,8]]),'heldout_dynamics_prediction.txt')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True,constrained_layout=True)
 for ax,F in zip(axes.flat,[0,.55,1,8]):
  for b in range(1,9):
   c=counts[(counts.F==F)&(counts.branch_id==b)][['timestep','physical_time']];g=geom[(geom.F==F)&(geom.branch_id==b)];s=c.merge(g[['timestep','theta_pair_deg']],on='timestep',how='left');ax.plot(s.physical_time,s.theta_pair_deg,lw=.65,alpha=.7,label=f'{b:02d}')
  ax.set(title=f'F = {F:g}',xlabel='Production time (LJ)',ylabel='Optimal pair angle (degrees)',ylim=(0,125));ax.grid(alpha=.15)
 axes[0,0].legend(title='Branch',ncol=4,fontsize=7);picture(fig,'01_pair_angle_timeseries')
 fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
 for F,g in pooled.groupby('F'):
  axes[0,0].semilogx(g.lag_time,g.matching_rate,'o-',label=f'F={F:g}');axes[0,1].semilogx(g.lag_time,g.continuous_fraction_all,'o-');axes[1,0].loglog(g.lag_time,g.median_displacement_rad/g.median_face_extent_sum_rad,'o-');axes[1,1].semilogx(g.lag_time,g.mean_polarity_dot,'o-')
 axes[0,0].set(ylabel='Accepted / four-state endpoint intervals',ylim=(0,1.04));axes[0,0].legend();axes[0,1].set(ylabel='Continuous paths / all intervals',ylim=(0,1.04));axes[1,0].axhline(1,color='k',ls='--',lw=1);axes[1,0].set(ylabel='Median displacement / face support scale');axes[1,1].set(ylabel='Mean polarity persistence on paths',ylim=(-1,1.05))
 for ax in axes.flat:ax.set_xlabel('Lag time (LJ)');ax.grid(alpha=.15)
 picture(fig,'02_tracking_resolution')
 fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
 for F,g in pooled.groupby('F'):
  axes[0].semilogx(g.lag_time,g.mean_displacement_along_polarity,'o-',label=f'F={F:g}');axes[1].semilogx(g.lag_time,g.mean_displacement_toward_partner,'o-')
 for ax,y in zip(axes,['Mean displacement along polarity\n(LJ length)','Mean displacement toward initial partner\n(LJ length)']):ax.axhline(0,color='k',lw=.7);ax.set(xlabel='Lag time (LJ)',ylabel=y);ax.grid(alpha=.15)
 axes[0].legend();fig.suptitle('Finite-lag total displacement on continuous paths\nNo active/passive separation',fontsize=11);picture(fig,'03_polarity_partner_displacement')
 fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
 for F,g in branches.groupby('F'):
  axes[0].plot(g.relaxation_steps*.01,g.mean_pair_angle_deg,'o-',label=f'F={F:g}');axes[1].plot(g.relaxation_steps*.01,g.four_defect_fraction,'o-')
 axes[0].set(xlabel='Branch relaxation time (LJ)',ylabel='Mean optimal pair angle (degrees)');axes[0].legend();axes[1].set(xlabel='Branch relaxation time (LJ)',ylabel='Four-defect frame fraction',ylim=(0,1.02));picture(fig,'04_branch_dependence')
 short=pooled[pooled.lag_time==1];long=pooled[pooled.lag_time==100]
 prior=pd.read_csv(ROOT.parent/'anisotropic_restoring_projection_20261117/projection_summary.txt',sep='\t');prior.to_csv(OUT/'previous_frozen_elastic_projection.txt',sep='\t',index=False)
 lines=['# nchain10 高频 BD 与缺陷动力学机制验证','',
 '模拟和后处理完成；机制辨识按预定原则停止。没有获得可验证的主动—弹性速度分解，也未给出稳态角度预测。本报告为计算执行与证据记录，数值经脚本核验，科学解释仍供作者审阅。','',
 '## 1. 实际执行与预算',
 'CPU2承担F=0，CPU6承担F=0.55，GPU3承担F=1，GPU5承担F=8；使用CPU上的4 MPI，不启用Kokkos/GPU加速。每台顺序运行8条分支，不同时占用同一组CPU。12节点连接、CPU、内存、磁盘、队列、可执行文件和fix检查见00_manifest/server_resource_report.*。所用4节点未检测到可用调度系统，使用独立项目队列；有Slurm入口但控制器不可达的节点未被使用。',
 '4条试跑共60,000步；32条正式分支共20,800,000步，均退出0并回收。每F弛豫100000至800000步，生产各200000步、间隔100步，种子按17110001 + 工况序号×10000 + branch×101预先固定。每条job标识、真实进程PID、queue PID、种子、步数、SHA256、CPU和目录见job_manifest.txt。任务ID为项目ID，PID为无调度器节点的实际进程ID。',
 '四组初态各自来自100000000步末帧；仅type=1进入LAMMPS。保持原有盒子、坐标、ID、分子ID和全部拓扑。4 MPI回读与原检测器一致性复算通过。弛豫后不重新read_data，不unfix；生产第0帧等于production_start.data且不同于恢复初态。原文件散列前后相同。CPU2/CPU6首次只读回读发现Open MPI与MPICH不匹配，在任何积分之前改用已有MPICH启动器复核通过；记录保留，未改变可执行文件或全局环境。另修复新提交脚本的Windows换行。',
 '证据：00_manifest/simulation_validation.json、readback_validation.json、initial_state_manifest.txt、detector_consistency.json、job_manifest.txt。','',
 '## 2. 缺陷识别与几何',
 md(summary),
 '全部64,032个生产帧均保留；four_defect_fraction分母为各工况全部16,008帧。所有缺陷数与位置保存在逐帧表；只有实际N+=4、N-=0进入四缺陷几何。净电荷由固定检测器直接计算，不修正计数。警告不等于检测失败；稀疏网格和近90度边仍按原标准保留。',
 '表中平均配对角为8个分支均值的等权平均；SD_of_branch_mean_angle_deg为分支间描述性离散度，不是独立重复的标准误。不同种子和弛豫长度不保证独立，生产段不额外丢弃前25%。每帧最优配对、每时间区间初始配对固定后的变化、每连续轨迹段起始配对的角度分别保存。配对优化改变不自动解释为物理伙伴交换。','',
 '本轮短分支平均角在F=0.55高于F=0，存在明确的非单调描述性结果，不能声称四工况严格随F单调减小。F=1各分支四缺陷覆盖和平均角的差异保留；不据此推翻既有长期稳态检验，也不将这8条共初态分支自动视为独立稳态重复。','',
 '## 3. 多lag追踪、极性与空间分辨率',
 '匹配规则原样复用：24排列最小总测地距离；次优与最优的相对间隙至少0.2；每个位移小于两端同号最近间距的一半。四缺陷状态中断、匹配失败、身份歧义均断开轨迹，不跨越分支、不补插缺陷。计数增加/减少只记作观察到的变化，不能直接判定真实成对生成/湮灭。',
 md(short[['F','matching_rate','continuous_fraction_all','median_displacement_rad','median_face_extent_sum_rad','mean_polarity_dot']]),
 '上表为lag=1（100步）。位移列为8个分支各自中位数的中位数，不能与全体缺陷位移的合并中位数混同。空间支撑尺度是两端三角面心到顶点最大角距离之和，属于保守网格尺度，未经校准为真实核心位置误差。mesh_switch_diagnostic.txt另给出相邻帧换面与同面位移，continuous_path_resolution.txt比较连续轨迹位移与实际换面跳动，以免仅凭保守上界作判断。',
 '换面缺陷位移的分支中位数约0.117—0.125 rad，同面位移约0.0052 rad。连续轨迹在lag≤100时的典型位移仍小于实际换面尺度；F=8在lag=200可出现超过该经验尺度的短小样本子集，但连续路径覆盖仅约3.46%，不能据其建立全体缺陷的可靠瞬时速度模型。经验换面位移也包含真实运动，不能直接作为纯测量噪声扣除。',
 'lag=100时连续轨迹覆盖：',md(long[['F','matching_rate','continuous_fraction_all','mean_polarity_dot']]),
 '1—1000时间单位的所有测试lag中，未发现同时通过连续身份、无最优配对切换、有效极性且端点最大极性转角小于π/4、以及中位位移超过空间支撑尺度的区间。π/4只是新增的极性持续性诊断，未改变缺陷检测或身份阈值；端点极性相近也不保证区间内从未转向。此保守筛查不足以证明任意方法都无法提取动力学，但本轮未建立用户要求的可靠速度时间窗。',
 '极性原样使用既有Gaussian σ=1.5、24点环、环半径min(1.5,0.4×最近缺陷距离)、绕数/相干度/半径有效性条件。它只表征原缺陷位置，不改变绕数识别。沿极性或伙伴方向的量是有限lag总位移，不是独立主动贡献；长lag端点结果不能当作瞬时自推进速度。','',
 '## 4. 机制检验的停止位置',
 '速度时间窗未通过，因此不对B=-a(F)∇Uη+b(F)p做参数标定。仅弹性、仅极性和组合模型的分支留出预测均未执行，保留01—06为训练、07—08为测试的分组计划。elastic_active_motion_fit.txt和heldout_dynamics_prediction.txt仅记录NOT_FITTED/NOT_ISSUED状态，没有虚构系数或预测。未从稳态角度倒推a、b或A=b/a。',
 '冻结η=1.8、core_angle=0.1及已有求解规则。复用的旧标量恢复投影提示F=1、8紧密配对在候选模型中主要有打开方向，但不是本轮测得的力或速度；F=0、0.55包含收缩方向，不能概括为各F、各帧一律排斥。旧模型较好描述平均角，却未通过角度宽度检验，这一限制保留。由于运动分辨率前置条件未满足，本轮没有计算新的四缺陷完整向量能量梯度，也没有用旧标量投影冒充向量分解。',
 '逐项回答：被动弹性阻止进一步收缩——仅有候选模型的条件方向证据，缺少运动验证；独立主动收缩——未辨识；主动/被动可分且可预测运动——未验证；稳态配对角随F的变化——本轮没有完成因果解释或独立预测。停止并不等价于证明机制不存在。','',
 '## 5. 与Zhang等湿活性向列工作的关系',
 '对应收缩型配对的文献是Rui Zhang等《Dynamic structure of active nematic shells》，Nature Communications 7,13483 (2016)，而非仅凭姓氏混同为Yi-Heng Zhang等2020年的文章。原文Contractile system及Fig.6讨论活动诱导靠近受到弹性限制、活动增强时对内角减小；Methods明确联立向列场与动量方程。见[原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5121334/)及[DOI](https://doi.org/10.1038/ncomms13483)。',
 '本项目是逐珠局部摩擦、热噪声、链切向驱动力的BD模型，没有求解对应的溶剂动量/流场方程。因此微观动力学有实质区别；形态相似至多提出有效竞争假说。当前数据没有通过独立动力学分解，不能认定与该湿体系共享已验证的收缩机制。','',
 '## 6. 交付与限制',
 '08_origin_data内为制表符TXT，字段及单位见字段说明；09_figures提供4组PNG和PDF。全部输入、提交脚本、退出状态、原始dump、逐帧转换、缺陷XYZ、诊断、轨迹段与代码保存在本独立目录。没有增加F、nchain、积分步数，没有修改fix或绕数检测器，没有改原始生产数据或Origin项目。',
 '本轮能够确认运行完整性、拓扑识别结果和有限时间间隔描述性统计，尚不能确认主动—弹性因果分解、有效竞争参数或稳态角度理论。进一步计算或改变固定检测标准均不在本轮自动追加范围。']
 (REPORT/'mechanism_validation_report.md').write_text('\n\n'.join(lines),encoding='utf-8')
 (ROOT/'07_dynamics/tracking_resolution_report.txt').write_text('Resolution status: '+gate['status']+'\n\n'+pooled.to_string(index=False)+'\n\nSee 08_origin_data/mesh_switch_diagnostic.txt and continuous_path_resolution.txt. Face support is not a calibrated measurement-error estimate. No velocity fit.\n',encoding='utf-8')
 dictionary='''All TXT files are UTF-8, tab-delimited, first row column names. Missing/undefined numeric values are blank/NaN, not zero. F uses original LJ force units; timestep and lag_steps are integration steps; physical_time and lag_time use LJ time, dt=0.01. Production time resets independently per branch; branch elapsed time equals relaxation_steps*0.01 + physical_time. Angles ending _deg use degrees, _rad use radians. Positions and displacement projections use LJ length; q and p are unit vectors; net_charge is dimensionless. Rates labeled finite_lag are interval increments divided by lag, NOT validated instantaneous velocities. N_plus/N_minus count +/-1/2 defects. four_defect_state requires exactly four positive and zero negative half defects and no additional charges. Detection failures remain marked. No branch concatenation and no interpolation. Tracking events report observed count changes, not certified physical creation/annihilation. Branch means/SD are descriptive; no independent-frame standard errors. lag_summary and activity_summary use equal branch weighting for means; detailed raw records retain all eligibility flags. mesh_switch_diagnostic is an empirical face-change displacement scale, not a noise calibration. Median face extents are geometric diagnostics, not physical confidence intervals. polarity_motion_highfreq contains total interval displacements, not separate active velocities. elastic_active_motion_fit and heldout_dynamics_prediction contain status only because fitting was not justified. Train/test branch grouping is recorded without issuing a fit. Plots show all branches and preserve missing four-defect frames as gaps. Full per-branch diagnostics and coordinate arrays are under 06_defect_detection and 07_dynamics.
'''
 (OUT/'字段与单位说明.txt').write_text(dictionary,encoding='utf-8')
 (REPORT/'external_reference_record.json').write_text(json.dumps(dict(title='Dynamic structure of active nematic shells',authors=['Rui Zhang','Ye Zhou','Mohammad Rahimi','Juan J. de Pablo'],year=2016,journal='Nature Communications',volume=7,article=13483,doi='10.1038/ncomms13483',url='https://pmc.ncbi.nlm.nih.gov/articles/PMC5121334/',locators=['Contractile system, paragraphs 1-3, Figure 6','Methods: Governing equations'],access_date='2026-11-17',verification='Machine inspected primary full text; accountable author verification not claimed'),indent=2))
 status=json.loads((ROOT/'00_manifest/simulation_status.json').read_text());status.update(stage='SIMULATION_AND_POSTPROCESSING_COMPLETE_MECHANISM_GATE_STOP',production_completed_steps=20800000,pilot_completed_steps=60000,production_frames=64032,mechanism=gate)
 for branch in status['branches']:branch['status']='COMPLETED_EXIT_0_VALIDATED'
 (ROOT/'00_manifest/simulation_status.json').write_text(json.dumps(status,indent=2))
 print(summary.to_string(index=False));print(json.dumps(gate));print('REPORT',REPORT/'mechanism_validation_report.md',flush=True)
if __name__=='__main__':main()
