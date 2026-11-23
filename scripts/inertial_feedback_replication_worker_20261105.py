#!/usr/bin/env python3
"""Same feedback algorithm, bound to one predeclared training/sampling cell."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,encode_control
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from feedback_probe_analysis_20261105 import load_data,finish,aggregate
from itm.models.inertial_sampling_feedback_20261105 import sample_feedback_ddpm
from run_inertial_feedback_probe_20261105 import controller,PREVIEWS,NEW
PROTOCOL_ROOT=ROOT/'docs/itm_rework/protocol/inertial_feedback_replication_20261105_v1'
RUN_ROOT=ROOT/'outputs/itm_rework/method/inertial_feedback_replication_authorized_20261105_v1'
OUT_ROOT=ROOT/'outputs/itm_rework/analysis/inertial-feedback-replication-20261105-v1'
JOB=os.environ.get('ITM_FEEDBACK_REPLICATION_JOB')
if JOB:
    PROTOCOL,RUN,OUT=PROTOCOL_ROOT/JOB,RUN_ROOT/JOB,OUT_ROOT/JOB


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
        rows.append(dict(arm='posthoc_translation',motion_id=mid,source=artifact(path),metrics={},training_seed=plan['training_seed'],
            sampling_seed=plan['sampling_seed'],checkpoint=plan['model']['checkpoint'],random_plan_id=r['random_plan_id'],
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
            sample_seed=plan['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],feedback=feedback,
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
                rows.append(dict(arm=arm,motion_id=mid,source=artifact(path),metrics={},training_seed=plan['training_seed'],sampling_seed=plan['sampling_seed'],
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
    proc=subprocess.Popen(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_inertial_feedback_replication_20261105.cjs'),str(path),
        '--arm',arm,'--job',JOB]+(['--prefix'] if partial else []),cwd=ROOT,start_new_session=own_group)
    try:
        if proc.wait(timeout=min(600,max(1,context['deadline_monotonic']-time.monotonic()))):raise RuntimeError('Browser failed: '+str(path))
    except BaseException:
        if own_group:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        elif proc.poll() is None:proc.kill()
        proc.wait();raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['initial_analysis','worker','analyze']);parser.add_argument('--arm');parser.add_argument('--partial',action='store_true');a=parser.parse_args()
    if not JOB:raise ValueError('Explicit replication job environment required')
    if a.action=='analyze':analyze(a.arm,a.partial)
    else:globals()[a.action]()
