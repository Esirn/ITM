#!/usr/bin/env python3
"""One frozen job; compatible reuse is addressed by exact condition identity."""
import argparse,json,os,subprocess,sys,time,signal
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,encode_control,array_sha
from itm.data.transpose_placement import configured
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.inertial_sampling_feedback_20261105 import InertialPredictionFeedback,sample_feedback_ddpm
from itm.models.observable_text_feedback_20261106 import ObservableTextFeedback
from observable_text_night_common_20261106 import PROTOCOL,RUN,OUT,load_data,signature,finish_job
from run_expanded_canonical_training import write
from run_publication_test_main import compact


def run(job_id):
    from mdm_ric_only_runtime import load_ric_model
    from itm.models.mdm_controlnet_baseline import convert_loaded_model
    from run_mdm_correction_worker import batch_inputs
    plan=read(PROTOCOL/'plan.json');job=next(j for j in plan['jobs'] if j['id']==job_id)
    context=read(RUN/job_id/'context.json');registry=read(verify(context['registry_snapshot']))
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    for a in plan['expected_artifacts']:verify(a)
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    data,mean,std,cal=load_data(plan);model_info=plan['model_by_seed'][str(job['training_seed'])]
    state=torch.load(verify(model_info['checkpoint']),map_location='cpu',weights_only=True)
    model,diffusion,controlled,encoder,original,handles,backbone=convert_loaded_model(load_ric_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0'),state)
    assert diffusion.num_timesteps==1000 and list(getattr(diffusion,'timestep_map',range(1000)))==list(range(1000))
    for p in model.parameters():p.requires_grad_(False)
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
    with np.load(verify(plan['text_cache'])) as z:cache=dict(zip(z['ids'].tolist(),z['text'].copy()))
    extra={}
    for task in job['tasks']:
        if task['text_cache_key'] is None and task['caption'] not in extra:
            with torch.no_grad():extra[task['caption']]=model.encode_text([task['caption']]).detach()
    controls={}
    progress=dict(status='running',phase='parity',samples=0,reused=0,parity_samples=0,mdm_calls=0,active_arm=None)
    started=time.monotonic()
    def check():
        if time.monotonic()>context['deadline_monotonic']:raise TimeoutError('Night job absolute stop')
        if torch.cuda.max_memory_allocated()>plan['budget']['memory_bytes']:raise MemoryError('Night GPU cap')
    def publish():
        check();progress.update(elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(RUN/job_id/'worker_status.json',progress);live=read(OUT/job_id/'live.json');live.update(status='running',phase=progress['phase'],progress=progress);write(OUT/job_id/'live.json',live)
    class Guard:
        def check(self):check()
        def before_denoise(self,case,step,examples):
            check();progress['mdm_calls']+=1
            assert progress['mdm_calls']<=context['maximum_denoiser_calls']
    guard=Guard()
    def inputs(task):
        mid=task['motion_id'];_,y=batch_inputs([configured(data[mid],'head',inference=True)],[dict(text_present=True,imu_present=True)],'cuda:0')
        if task['text_cache_key'] is None:y['text_embed']=extra[task['caption']]
        else:y['text_embed']=torch.from_numpy(cache[task['text_cache_key']])[None,None].cuda()
        if mid not in controls:
            with torch.no_grad():controls[mid]=encode_control(encoder,y,mode='none')
        y['imu_control'],y['imu_condition_present']=controls[mid]
        y.pop('imu');y.pop('imu_reference');y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=2.5,
            backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
        return y
    def sample(task,mode):
        mid=task['motion_id'];y=inputs(task);c=None;old=None
        kwargs=dict(timestamps=data[mid]['timestamps'],orientation=data[mid]['orientation'][:,4],
            acceleration=data[mid]['acceleration'][:,4],lever=cal['lever_m'][4],mean=mean,std=std,
            device='cuda:0',tolerance_m_s2=cal['thresholds_m_s2'][4],**{k:v for k,v in plan['settings'].items() if k!='feedback_steps'})
        if mode=='m1':c=InertialPredictionFeedback(mode='translation',**kwargs)
        elif mode!='strong':
            c=ObservableTextFeedback(mode=mode,enabled=bool(y['imu_condition_present'][0]),**kwargs);old=c.bind(guided)
        try:
            f,noise=sample_feedback_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],
                feedback=c,feedback_steps=plan['settings']['feedback_steps'],run_guard=guard)
        finally:
            if old is not None:guided._run_branches=old
        expected=plan['noise_ids'][f"{job['training_seed']}-{job['sampling_seed']}"][mid]
        assert noise[0]['random_plan_id']==expected
        return f,noise,[] if c is None else c.trace,array_sha(y['text_embed'])
    try:
        parity=[];publish()
        for wanted in job.get('parity',[]):
            task=plan['native_by_id'][wanted['motion_id']];f,noise,trace,embedding_sha=sample(task,wanted['mode'])
            with np.load(verify(wanted['source'])) as z:np.testing.assert_allclose(f.cpu().numpy(),z['normalized_humanml263'],atol=2e-5,rtol=0)
            parity.append(dict(mode=wanted['mode'],motion_id=wanted['motion_id'],status='passed'))
            progress['parity_samples']+=1;publish()
        write(RUN/job_id/'checks/parity.json',dict(status='passed',rows=parity,inherited_if_empty=not bool(parity)))
        emitted=[]
        for arm in job['arms']:
            rows=[];fresh_ids=[];progress.update(phase='sampling',active_arm=arm);publish()
            for task in job['tasks']:
                key=signature(plan,job['training_seed'],job['sampling_seed'],task,arm)
                if key in registry:
                    saved=registry[key];verify(saved['source'])
                    row=dict(saved,task_id=task['task_id'],motion_id=task['motion_id'],arm=arm,metrics={},reused=True,
                        reused_prediction_source=saved['source'],sampling_elapsed_seconds=0.)
                    progress['reused']+=1
                else:
                    start=time.monotonic();f,noise,trace,embedding_sha=sample(task,arm)
                    with torch.no_grad():m=backbone.decode_motion(f)[0].cpu().numpy()
                    path=RUN/job_id/'predictions'/arm/(task['task_id']+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(path,normalized_humanml263=f.cpu().numpy(),motion=m[None],frame_mask=np.ones((1,len(m)),bool))
                    row=dict(task_id=task['task_id'],motion_id=task['motion_id'],arm=arm,metrics={},source=artifact(path),
                        checkpoint=model_info['checkpoint'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],
                        random_plan_id=noise[0]['random_plan_id'],feedback_trace=trace,text_embedding_sha256=embedding_sha,
                        registry_key=key,reused=False,sampling_elapsed_seconds=time.monotonic()-start)
                    compact(RUN/job_id/'random_plans'/(noise[0]['random_plan_id']+'.json'),noise[0])
                    registry[key]=row;emitted.append(dict(key=key,row=row));progress['samples']+=1;fresh_ids.append(task['task_id'])
                row['registry_key']=key;rows.append(row);compact(OUT/job_id/'records'/(arm+'.json'),dict(rows=rows));publish()
                if len(fresh_ids)==2:
                    partial_path=RUN/job_id/'checks'/f'{arm}-prefix-once.json'
                    if not partial_path.exists():
                        finish_job(plan,job,arm,rows,partial=True)
                        live=read(OUT/job_id/'live.json');live.setdefault('prefix_ids',{})[arm]=fresh_ids[:2];write(OUT/job_id/'live.json',live)
                        browser(job_id,arm,True,context['deadline_monotonic']);write(partial_path,dict(status='passed'))
            finish_job(plan,job,arm,rows)
            browser(job_id,arm,False,context['deadline_monotonic'])
        write(RUN/job_id/'registry_emitted.json',dict(entries=emitted))
        progress.update(status='completed',phase='completed');publish()
        write(OUT/job_id/'completion_delivery.json',dict(status='completed',fresh_predictions=progress['samples'],
            reused_predictions=progress['reused'],parity_samples=progress['parity_samples'],elapsed_seconds=time.monotonic()-started))
    except BaseException as e:
        progress.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)))
        write(RUN/job_id/'worker_status.json',progress);raise


def browser(job_id,arm,partial,deadline):
    target=RUN/job_id/'checks'/('browser-'+arm+('-prefix' if partial else '-full'))
    cmd=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_observable_text_night_20261106.cjs'),str(target),'--job',job_id,'--arm',arm]+(['--prefix'] if partial else [])
    subprocess.run(cmd,cwd=ROOT,check=True,timeout=min(600,max(1,deadline-time.monotonic())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();run(a.job)
