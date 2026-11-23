#!/usr/bin/env python3
"""Frozen-weight32val feedback experiment with4 separate familiar previews."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,encode_control
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts
from feedback_probe_analysis_20261105 import load_data,finish,aggregate
from itm.models.inertial_sampling_feedback_20261105 import InertialPredictionFeedback,FEEDBACK_STEPS,sample_feedback_ddpm

PROTOCOL=ROOT/'docs/itm_rework/protocol/inertial_feedback_probe_20261105_v1'
RUN=ROOT/'outputs/itm_rework/method/inertial_feedback_probe_authorized_20261105_v1'
OUT=ROOT/'outputs/itm_rework/analysis/inertial-feedback-probe-20261105-v1'
BASE=ROOT/'docs/itm_rework/protocol/transpose_sites_experiments_20261104_v2/plan.json'
PROBE=ROOT/'docs/itm_rework/protocol/controlnet_research_probe_20261103_v2/plan.json'
REFS=dict(mdm_text=ROOT/'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1/MDM-0-20261112/artifacts/pass.json',
 paired=ROOT/'outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/controlnet-20261012-20261112/artifacts/pass.json',
 conditional_text_cfg=ROOT/'outputs/itm_rework/analysis/overnight-control-20261104-v3/passes/conditional_text_cfg-20261012-20261112.json')
NEW=('feedback_translation','feedback_local')
PREVIEWS=('001539','012696','002137','014437')


def prepare():
    assert not any(p.exists() for p in (PROTOCOL,RUN,OUT))
    base,probe=read(BASE),read(PROBE);main_ids=[e['motion_id'] for e in probe['examples']]
    assert len(main_ids)==32 and not set(main_ids)&set(PREVIEWS)
    ids=list(PREVIEWS)+main_ids;examples=[next(e for e in base['examples'] if e['motion_id']==mid) for mid in ids]
    old={e['motion_id']:e for e in probe['examples']}
    for ex in examples:
        if ex['motion_id'] in old:
            with np.load(verify(old[ex['motion_id']]['input'])) as a,np.load(verify(ex['input'])) as b:
                for k in ('motion','gt','timestamps'):np.testing.assert_array_equal(a[k],b[k])
                for k in ('imu','acceleration','orientation'):np.testing.assert_array_equal(a[k][:,4],b[k][:,4])
    references={};deps=[artifact(BASE),artifact(PROBE),probe['model']['checkpoint'],base['dataset'],base['calibration'],probe['text_cache']]
    ds=read(verify(base['dataset']));deps += [ds['motion_mean'],ds['motion_std']]+list(base['semantic_assets'].values())+[e['input'] for e in examples]
    for arm,path in REFS.items():
        pp=read(path);rows=[]
        for mid in ids:
            r=next(r for r in pp['rows'] if r['motion_id']==mid)
            row={k:r[k] for k in ['motion_id','source','metrics','training_seed','sampling_seed']}
            row.update(arm=arm,checkpoint=probe['model']['checkpoint'] if arm!='mdm_text' else None,reused=True)
            row['random_plan_id']=r.get('random_plan_id') or r['random_plans'][0]['random_plan_id']
            rows.append(row)
        references[arm]=dict(pass_artifact=artifact(path),rows=rows)
        deps += [artifact(path)]+[r['source'] for r in rows]
    sources=[Path(__file__),ROOT/'scripts/feedback_probe_analysis_20261105.py',
        ROOT/'src/itm/models/inertial_sampling_feedback_20261105.py',ROOT/'src/itm/models/inertial_observation_control.py',
        ROOT/'tests/test_inertial_sampling_feedback_20261105.py',ROOT/'scripts/mdm_ric_only_runtime.py',
        ROOT/'src/itm/models/mdm_sampling.py',ROOT/'src/itm/models/mdm_imu_control.py',
        ROOT/'scripts/transpose_sites_metrics_20261104.py',ROOT/'scripts/imu_observation_metrics_20261103_v3.py',
        ROOT/'src/itm/demo/static/inertial-feedback-20261105.html',ROOT/'src/itm/demo/static/inertial-feedback-20261105.js',
        ROOT/'scripts/check_inertial_feedback_20261105.cjs']
    deps += [artifact(p) for p in sources];deps=unique_artifacts(deps)
    for a in deps:verify(a)
    notes=[
      'User authorized model experiments while devices are being prepared. No device collection, new training, paper edit or512test tuning.',
      'Fixed prior32sourcehash-selected development sources reused without output selection. Four familiar001539/012696/002137/014437 previews are separate and excluded from every main statistic.',
      'One frozenControlNet training seed20261012 and draw20261112. Strong known conditional-textCFG I+2.5(TI-I) is the feedback base. MDM/currentCFG also retained; no novelty claim forCFG.',
      'Feedback sees only supplied headacceleration/orientation/times, train normalization, fixed mean lever and train-calibrated tolerance; no GT positions,root,initialvelocity or per-source shape.',
      'Correction strength0.25,relative damping0.001,max global displacement0.05m per operation; seven predefined clean-prediction steps400/300/200/100/50/10/0. No parameter sweep.',
      'Translation moves all joints together and updates root and joint velocity increments using correct yaw conventions. It preserves existing pose/velocity residual rather than certifying all263rotation/contact channels.',
      'Head-local uses the same immediate head displacement but changes only headRIC and its velocity increments, exposing possible skeletal distortion. All quality failures retained.',
      'Posthoc translation uses the same seven operator attempts on reused conditionalCFG output. It has matching operator-call budget, but no fresh denoiser calls; costs and reuse reported separately.',
      'DDPM1000 steps, posterior variance and addressed noise unchanged. Corrected clean prediction recomputes original posterior mean; disabled/no-op sampler must replay historical outputs.',
      'Three known baseline groups reused108 outputs; two sampling candidates72new,posthoc36newCPUoutputs,4historicalparity samples. No32FID orDiversity claims; fullbody evaluatorMatching/Rprecision on fixed32 only.',
      'All36 get per-source control/quality/Matching. Four previews have no32candidate ranks. Sourcebootstrap does not cover training/sampling uncertainty; no best-of/adoption from preview.',
      'Given-input-orientation acceleration only, not independent sensor orientation/fullIMU. Frozen measurement-chain smoothing may hide highfrequency errors, so jerk and skeleton diagnostics are retained.',
      'Each candidate first checks two familiar previews numerically and in browser as implementation gates only; no score-based cancellation. All36 completion gets independent decoder/scalar/semantic replay and browser validation. First failure stops.']
    plan=dict(version='inertial-feedback-probe-20261105-v1',dataset=base['dataset'],calibration=base['calibration'],
        common=base['common'],semantic_assets=base['semantic_assets'],mdm_root=base['mdm_root'],model=probe['model'],
        text_cache=probe['text_cache'],examples=examples,main_ids=main_ids,preview_ids=list(PREVIEWS),references=references,
        training_seed=20261012,sampling_seed=20261112,preferred_gpu_uuid=base['preferred_gpu_uuid'],
        settings=dict(strength=.25,max_displacement_m=.05,relative_damping=.001,feedback_steps=list(FEEDBACK_STEPS)),
        budget=dict(absolute_seconds=7200,maximum_memory_bytes=8*1024**3,minimum_free_bytes=15*1024**3,
            maximum_output_bytes=2*1024**3,new_GPU_predictions=72,new_CPU_posthoc_predictions=36,
            parity_samples=4,training_updates=0,maximum_denoiser_calls=76000,first_failure_stop=True,automatic_failure_retry=False),
        expected_artifacts=deps,protected_material={p:h for p,h in base['protected_hashes'].items() if not p.startswith('paper/')},notes=notes)
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True);write(PROTOCOL/'plan.json',plan)
    for ex in examples:
        source=ROOT/'outputs/itm_rework/analysis/transpose-sites-paper-edit-20261104-v3/inputs'/(ex['motion_id']+'.json')
        target=OUT/'inputs'/source.name;target.parent.mkdir(exist_ok=True);os.link(source,target)
    write(OUT/'live.json',dict(status='prepared',phase='prepared',examples=examples,main_ids=main_ids,preview_ids=list(PREVIEWS),
        arms=list(REFS)+['posthoc_translation']+list(NEW),completed_arms=[],summary=[],effects={},progress=None,notes=notes))
    print(json.dumps(dict(status='prepared',main=32,previews=4,newGPU=72,newCPU=36)),flush=True)


def controller(plan,item,mean,std,mode,device):
    cal=read(verify(plan['calibration']));settings={k:v for k,v in plan['settings'].items() if k!='feedback_steps'}
    return InertialPredictionFeedback(timestamps=item['timestamps'],orientation=item['orientation'][:,4],
        acceleration=item['acceleration'][:,4],lever=cal['lever_m'][4],mean=mean,std=std,
        mode=mode,device=device,tolerance_m_s2=cal['thresholds_m_s2'][4],**settings)


def initial_analysis():
    plan=read(PROTOCOL/'plan.json');torch.set_num_threads(2)
    for arm,ref in plan['references'].items():finish(plan,RUN,OUT,arm,ref['rows'])
    data,mean,std,_=load_data(plan);rows=[]
    for r in plan['references']['conditional_text_cfg']['rows']:
        mid=r['motion_id']
        with np.load(verify(r['source'])) as z:f=torch.from_numpy(z['normalized_humanml263'].copy())
        c=controller(plan,data[mid],mean,std,'translation','cpu')
        with torch.no_grad():
            for step in plan['settings']['feedback_steps']:f=c(f,step)
            from itm.data.humanml_torch import recover_from_ric_torch
            m=recover_from_ric_torch(f[0,:,0].T*torch.from_numpy(std)+torch.from_numpy(mean)).numpy()
        path=RUN/'predictions/posthoc_translation'/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,normalized_humanml263=f.numpy(),motion=m[None],frame_mask=np.ones((1,len(m)),bool))
        rows.append(dict(arm='posthoc_translation',motion_id=mid,source=artifact(path),metrics={},training_seed=20261012,
            sampling_seed=20261112,checkpoint=plan['model']['checkpoint'],random_plan_id=r['random_plan_id'],
            feedback_trace=c.trace,derived_from=r['source'],fresh_denoiser_calls=0))
    finish(plan,RUN,OUT,'posthoc_translation',rows)


def analyze(arm,partial=False):
    plan=read(PROTOCOL/'plan.json');torch.set_num_threads(2)
    return finish(plan,RUN,OUT,arm,read(OUT/'records'/(arm+'.json'))['rows'],partial)


def worker():
    from types import SimpleNamespace
    from mdm_ric_only_runtime import load_ric_model
    from itm.models.mdm_controlnet_baseline import convert_loaded_model
    from itm.models.mdm_imu_control import make_text_imu_guidance_model
    from itm.data.transpose_placement import configured
    from run_mdm_correction_worker import batch_inputs
    plan=read(PROTOCOL/'plan.json');context=read(RUN/'execution.json');data,mean,std,_=load_data(plan)
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    for a in plan['expected_artifacts']:verify(a)
    state=torch.load(verify(plan['model']['checkpoint']),map_location='cpu',weights_only=True)
    model,diffusion,control,encoder,original,handles,backbone=convert_loaded_model(load_ric_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0'),state)
    assert diffusion.num_timesteps==1000 and list(getattr(diffusion,'timestep_map',range(1000)))==list(range(1000))
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
    for p in model.parameters():p.requires_grad_(False)
    with np.load(verify(plan['text_cache'])) as z:cache=dict(zip(z['ids'].tolist(),z['text']))
    progress=dict(status='running',phase='parity',samples=0,parity_samples=0,mdm_calls=0,active_arm=None)
    def publish():
        progress['peak_allocated_bytes']=torch.cuda.max_memory_allocated();write(RUN/'worker_status.json',progress)
        live=read(OUT/'live.json');live.update(status='running',phase=progress['phase'],progress=progress);write(OUT/'live.json',live)
    class Guard:
        def check(self):
            if time.monotonic()>context['deadline_monotonic']:raise TimeoutError('Feedback probe deadline')
            if torch.cuda.max_memory_allocated()>plan['budget']['maximum_memory_bytes']:raise MemoryError('Feedback memory cap')
        def before_denoise(self,case,step,examples):
            self.check();progress['mdm_calls']+=1
            assert progress['mdm_calls']<=plan['budget']['maximum_denoiser_calls']
    guard=Guard()
    def inputs(mid,arm):
        _,y=batch_inputs([configured(data[mid],'head',inference=True)],[dict(text_present=True,imu_present=arm!='mdm_text')],'cuda:0')
        y['text_embed']=torch.from_numpy(cache[mid])[None,None].cuda()
        with torch.no_grad():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
        y.pop('imu');y.pop('imu_reference');y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,
            joint_scale=1. if arm=='paired' else 2.5,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
        return y
    def sample(mid,arm,feedback):
        y=inputs(mid,arm)
        return sample_feedback_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
            sample_seed=20261112,backbone_id=plan['common']['backbone']['sha256'],feedback=feedback,
            feedback_steps=plan['settings']['feedback_steps'],run_guard=guard)
    try:
        parities=[];publish()
        for arm in ('paired','conditional_text_cfg'):
            for mid in PREVIEWS[:2]:
                f,noise=sample(mid,arm,lambda x,t:x);r=next(r for r in plan['references'][arm]['rows'] if r['motion_id']==mid)
                with np.load(verify(r['source'])) as z:np.testing.assert_allclose(f.cpu().numpy(),z['normalized_humanml263'],atol=2e-5,rtol=0)
                assert noise[0]['random_plan_id']==r['random_plan_id']
                parities.append(dict(arm=arm,motion_id=mid,status='passed'));progress['parity_samples']+=1;publish()
        write(RUN/'checks/historical_parity.json',dict(status='passed',rows=parities))
        for arm in NEW:
            rows=[];progress.update(phase='sampling',active_arm=arm);publish()
            for ex in plan['examples']:
                mid=ex['motion_id'];c=controller(plan,data[mid],mean,std,'translation' if arm=='feedback_translation' else 'head_local','cuda:0')
                f,noise=sample(mid,arm,c)
                with torch.no_grad():m=backbone.decode_motion(f)[0].cpu().numpy()
                expected=next(r for r in plan['references']['conditional_text_cfg']['rows'] if r['motion_id']==mid)
                assert noise[0]['random_plan_id']==expected['random_plan_id'] and len(c.trace)==7
                path=RUN/'predictions'/arm/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,normalized_humanml263=f.cpu().numpy(),motion=m[None],frame_mask=np.ones((1,len(m)),bool))
                compact(RUN/'random_plans'/(noise[0]['random_plan_id']+'.json'),noise[0])
                rows.append(dict(arm=arm,motion_id=mid,source=artifact(path),metrics={},training_seed=20261012,sampling_seed=20261112,
                    checkpoint=plan['model']['checkpoint'],random_plan_id=noise[0]['random_plan_id'],feedback_trace=c.trace,fresh_denoiser_calls=1000))
                compact(OUT/'records'/(arm+'.json'),dict(rows=rows));progress['samples']+=1;publish()
                if len(rows)==2:
                    child(['analyze','--arm',arm,'--partial'],RUN/(arm+'-prefix-numeric.log'),600)
                    browser(arm,True,RUN/'checks'/('browser-prefix-'+arm))
            child(['analyze','--arm',arm],RUN/(arm+'-numeric.log'),600)
            browser(arm,False,RUN/'checks'/('browser-'+arm))
        assert progress['samples']==72 and progress['parity_samples']==4 and progress['mdm_calls']==76000
        progress.update(status='completed',phase='completed');publish()
    except BaseException as e:
        progress.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));publish();raise


def child(args,log_path,limit):
    context=read(RUN/'execution.json')
    limit=min(limit,max(1,context['deadline_monotonic']-time.monotonic()))
    own_group=os.getpid()==context['pid']
    with log_path.open('x') as log:
        proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve())]+args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=own_group)
        try:
            if proc.wait(timeout=limit):raise RuntimeError(str(log_path)+' failed')
        except BaseException:
            if own_group:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            elif proc.poll() is None:proc.kill()
            proc.wait();raise


def browser(arm,partial,path):
    context=read(RUN/'execution.json');own_group=os.getpid()==context['pid']
    proc=subprocess.Popen(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_inertial_feedback_20261105.cjs'),str(path),
        '--arm',arm]+(['--prefix'] if partial else []),cwd=ROOT,start_new_session=own_group)
    try:
        if proc.wait(timeout=min(600,max(1,context['deadline_monotonic']-time.monotonic()))):raise RuntimeError('Browser failed: '+str(path))
    except BaseException:
        if own_group:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        elif proc.poll() is None:proc.kill()
        proc.wait();raise


def execute():
    from itm_contended_gpu_preflight import preflight_gpu
    assert not RUN.exists();RUN.mkdir(parents=True);plan=read(PROTOCOL/'plan.json');start=time.monotonic()
    os.environ.update(CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def protect():
        for a in plan['expected_artifacts']:verify(a)
        for p,h in plan['protected_material'].items():assert artifact(ROOT/p)['sha256']==h,p
        assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
        assert sum(p.stat().st_size for d in (RUN,OUT) for p in d.rglob('*') if p.is_file())<=plan['budget']['maximum_output_bytes']
    try:
        protect()
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline_monotonic=start+plan['budget']['absolute_seconds'],
                started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
            write(RUN/'queue_status.json',dict(status='running',phase='initial_analysis'))
            child(['initial_analysis'],RUN/'initial-analysis.log',600)
            browser('posthoc_translation',False,RUN/'checks/browser-posthoc')
            write(RUN/'queue_status.json',dict(status='running',phase='GPU_feedback'))
            child(['worker'],RUN/'worker.log',max(1,start+plan['budget']['absolute_seconds']-time.monotonic()))
            protect();live=read(OUT/'live.json');live.update(status='completed',phase='completed');write(OUT/'live.json',live);aggregate(plan,OUT)
            result=dict(status='completed',new_GPU_predictions=72,new_CPU_posthoc_predictions=36,main_sources=32,extra_previews=4,
                historical_parity_samples=4,training_updates=0,elapsed_seconds=time.monotonic()-start)
            write(RUN/'queue_status.json',result);write(OUT/'completion_delivery.json',result)
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(RUN/'queue_status.json',dict(status='failed',failure=failure))
        live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','initial_analysis','worker','analyze'])
    p.add_argument('--arm');p.add_argument('--partial',action='store_true');a=p.parse_args()
    if a.action=='analyze':analyze(a.arm,a.partial)
    else:globals()[a.action]()
