#!/usr/bin/env python3
"""Fixed-head caption intervention, three native captions, no new training."""
import argparse
import csv
import fcntl
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
import torch
from itm.models.mdm_correction import ROOT, read, verify, artifact, array_sha, encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from run_expanded_canonical_training import write
from run_mdm_correction_worker import batch_inputs
from run_publication_multimodality import HISTORY, load_architecture
from run_publication_injection_full_v2 import FullGuard, co_embeddings
from evaluate_head_semantics import load_evaluator
from itm_contended_gpu_preflight import preflight_gpu
from publication_multimodality_metrics import bootstrap_means
from publication_text_edit_metrics import edit_metrics, text_preference, edit_displacement

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_text_edits_20261020_v1'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-text-edits-20261020-v1'
RUN=ROOT/'outputs/itm_rework/method/publication_text_edits_authorized_20261020_v1'
SEEDS=[20261012,20261013,20261014]; SAMPLES=[20261112,20261113,20261114]
VARIANTS=['clap','wave','tpose']; ARMS=['MDM','absolute','controlnet','frozen_copy']
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'


def prepare():
    if PROTOCOL.exists() or ANALYSIS.exists() or RUN.exists(): raise FileExistsError('Fresh identity required')
    mm=read(MM); original=read(ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json')
    completion=ROOT/'outputs/itm_rework/analysis/publication-multimodality-20261019-v1/completion_delivery.json'
    assert read(completion)['status']=='passed'
    eligible=[]
    for r in original['examples']:
        if r['acceleration_RMS_m_s2']>.35 or r['orientation_RMS_from_initial_deg']>12:continue
        if not re.search(r'\b(arms?|hands?|t-pose|biceps|shoulders)\b',r['caption']):continue
        with np.load(verify(r['input'])) as z:root=z['gt'][:,0]
        diagnostics=dict(root_XZ_excursion_from_start_m=float(np.linalg.norm(root[:,[0,2]]-root[:1,[0,2]],axis=-1).max()),
                         root_height_range_m=float(np.ptp(root[:,1])),minimum_root_height_m=float(root[:,1].min()))
        if diagnostics['root_XZ_excursion_from_start_m']>.2 or diagnostics['root_height_range_m']>.15 or diagnostics['minimum_root_height_m']<.65:continue
        eligible.append(dict(r,input_compatibility=diagnostics))
    examples=sorted(sorted(eligible,key=lambda r:(r['acceleration_RMS_m_s2'],r['motion_id']))[:8],key=lambda r:r['motion_id'])
    assert len(examples)==len({r['source_group_id'] for r in examples})==8
    prompts=[]
    for name,mid in zip(VARIANTS,['005212','004731','007645']):
        r=next(r for r in original['examples'] if r['motion_id']==mid)
        prompts.append(dict(variant=name,caption=r['caption'],tokens=r['tokens'],caption_length=r['caption_length'],
            original_token_count=r['original_token_count'],annotation=r['caption_source'],original_motion_id=mid))
    models=mm['models']; references={}
    for history in HISTORY.values():
        old=read(ROOT/'docs/itm_rework/protocol'/history[0]/'plan.json')
        for job in old['jobs']:
            if job['arm'] not in ARMS:continue
            passed_path=ROOT/'outputs/itm_rework/method'/history[1]/job['id']/'artifacts/pass.json'
            passed=read(passed_path)
            references[job['id']]=dict(result=artifact(passed_path),rows=[r for r in passed['rows'] if r['motion_id'] in {a['motion_id'] for a in examples}])
    assert len(references)==30 and all(len(r['rows'])==8 for r in references.values())
    jobs=[]
    # First complete IMU comparison uses the first predeclared seed, never best result.
    for sample in SAMPLES:
        for model in sorted(models,key=lambda m:(['absolute','MDM','controlnet','frozen_copy'].index(m['arm']),m['training_seed'] or 0)):
            jid=f"{model['arm']}-{model['training_seed'] or 0}-{sample}"
            jobs.append(dict(**model,id=jid,sampling_seed=sample,parity_check=sample==SAMPLES[0] and model['training_seed'] in (None,SEEDS[0])))
    dependencies=mm['expected_artifacts']+[artifact(MM),artifact(completion)]
    dependencies += [artifact(ROOT/'scripts'/name) for name in ['run_publication_text_edits.py','publication_text_edit_metrics.py','check_publication_text_edits_frontend.cjs']]
    dependencies += [artifact(ROOT/name) for name in ['tests/test_publication_text_edit.py','src/itm/demo/static/text-edit-review.html','src/itm/demo/static/text-edit-review.js']]
    for a in dependencies:verify(a)
    for p in prompts:verify(p['annotation'])
    PROTOCOL.mkdir(parents=True); ANALYSIS.mkdir(parents=True)
    torch.set_num_threads(2); evaluator,vectorizer=load_evaluator(original,torch.device('cpu'))
    c=np.argsort([p['caption_length'] for p in prompts])[::-1].copy()
    words=np.stack([np.stack([vectorizer[t][0] for t in p['tokens']]).astype(np.float32) for p in prompts])
    pos=np.stack([np.stack([vectorizer[t][1] for t in p['tokens']]).astype(np.float32) for p in prompts])
    lengths=np.array([p['caption_length'] for p in prompts])
    with torch.inference_mode():text=evaluator.text_encoder(torch.from_numpy(words[c]),torch.from_numpy(pos[c]),torch.from_numpy(lengths[c])).numpy()[np.argsort(c)].copy()
    assert text.shape==(3,512) and np.isfinite(text).all()
    np.savez_compressed(PROTOCOL/'text_embeddings.npz',text=text)
    for r in examples:write(ANALYSIS/'GT'/(r['motion_id']+'.json'),read(Path(original['analysis_directory'])/'GT'/(r['motion_id']+'.json')))
    plan=dict(version='publication-text-edits-20261020-v1',dataset=original['dataset'],common=original['common'],mdm_root=original['mdm_root'],
        semantic_assets=original['semantic_assets'],sampling=original['sampling'],examples=examples,prompts=prompts,models=models,jobs=jobs,
        references=references,text_embeddings=artifact(PROTOCOL/'text_embeddings.npz'),training_seeds=SEEDS,sampling_seeds=SAMPLES,
        analysis_directory=str(ANALYSIS),preferred_gpu_uuid=mm['preferred_gpu_uuid'],expected_artifacts=dependencies,
        selection=dict(pool=157,eligible=len(eligible),criteria='head accelerationRMS<=.35m/s2, orientationRMS<=12deg, original caption arm/hand/t-pose/biceps/shoulders; GT rootXZ excursion<=.2m,height range<=.15m,minheight>=.65m; lowest8 accelerationRMS then ID',
            prediction_metrics_used=False,compatibility='plausible low-head-motion candidates, not certified edited motion ground truth'),
        budget=dict(samples=660,reused_edited_samples=60,edited_samples=720,reused_original_samples=240,comparison_samples=960,
            jobs=30,samples_per_job=24,new_samples_per_job=22,parity_replays=4,mdm_calls=664000,encoder_calls=216,
            absolute_seconds=10800,per_job_seconds=900,memory_bytes=8*1024**3,training_updates=0,first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['Eight deliberately low-head-motion development val sources, not a random population or formaltest.',
            'Same complete headIMU, validity, timestamps and addressed noise across edits. Only native caption changes; MDM receives no IMU.',
            'Original whole-body GT is not an edited motion target; no fullbodyMPJPE, root-error, GT-contact scores, FID or standard R-precision for edited captions.',
            'Head joint controls remain paired proxies, not sensor-mount closure. Acceleration close to zero does not identify static position or velocity.',
            'Three-caption preference/margin is a fixed closed-set text diagnostic, not standard R-precision or human semantic success.',
            'Wrist distances/heights/speeds and cross-caption arm/head displacement are continuous descriptors, not tuned action-success thresholds.',
            'Three trained seeds per IMU method, three sample repeats, all retained. No best-of selection or forced wave/clap count.',
            'Identical original captions at005212/clap and007645/tpose reuse60 existing outputs, with transparent provenance and fresh metric calculation.',
            'Four first-seed historical parity replays validate the shared generation path; no training, tuning or automatic candidate adoption.',
            'Human review of edited behavior, order, hold phases and compatibility remains pending; render checks do not certify meaning.'])
    assert sum(r['caption']==p['caption'] for r in examples for p in prompts)==2
    write(PROTOCOL/'plan.json',plan)
    write(ANALYSIS/'live.json',dict(title='步骤18 · 固定头部IMU的相容文本编辑',status='prepared',plan=artifact(PROTOCOL/'plan.json'),
        examples=examples,prompts=prompts,models=models,training_seeds=SEEDS,sampling_seeds=SAMPLES,completed_samples=0,total_samples=660,
        completed_rows=0,total_rows=720,reused_original=240,summary={},notes=plan['scientific_limits'],progress=None))
    for jid,reference in references.items():
        for row in reference['rows']:
            with np.load(verify(row['source'])) as z:motion=z['motion'][0]
            write(ANALYSIS/'original'/jid/(row['motion_id']+'.json'),dict(motion=motion.tolist(),**row))
    print(dict(status='prepared',sources=8,new=660,reused_edited=60,reused_original=240,jobs=30),flush=True)


class Guard(FullGuard):
    def forward(self,module,args):
        self.state['mdm_calls']+=1
        if self.state['mdm_calls']>self.context['sample_cap']*1000:raise RuntimeError('Denoiser cap')
    def publish(self):
        self.persist();live=read(ANALYSIS/'live.json')
        live.update(progress=self.state,completed_samples=self.context['previous_samples']+self.state['samples'])
        write(ANALYSIS/'live.json',live)


def worker(planpath,contextpath,output):
    plan,context=read(planpath),read(contextpath);guard=Guard(context,plan)
    try:
        assert artifact(planpath)==context['plan'] and os.environ.get('CUDA_VISIBLE_DEVICES')==context['gpu_uuid']
        for a in plan['expected_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        job=context['job'];torch.manual_seed(job['training_seed'] or SEEDS[0]);np.random.seed(job['sampling_seed'])
        dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        model,diffusion,controlled,encoder,original,handles,backbone=load_architecture(plan,job,mean,std)
        model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward)
        output.mkdir(parents=True,exist_ok=False);prompts=plan['prompts'];data={};oldcache={}
        for r in plan['examples']:
            with np.load(verify(r['input'])) as z:data[r['motion_id']]={k:z[k].copy() for k in ('gt','imu','reference','timestamps')}
        import clip
        tokens=clip.tokenize([p['caption'] for p in prompts],context_length=22,truncate=False)
        assert all(int(n)<=22 for n in (tokens!=0).sum(dim=1))
        wanted={p['original_motion_id'] for p in prompts}|{plan['examples'][0]['motion_id']}
        ordered=sorted(dataset['records'],key=lambda r:r['motion_id'])
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                records=ordered[start:start+64];values=model.encode_text([r['text'] for r in records])
                guard.state['caption_batches']+=1
                for i,r in enumerate(records):
                    if r['motion_id'] in wanted:oldcache[r['motion_id']]=values[:,i:i+1].clone()
        edited=torch.cat([oldcache[p['original_motion_id']] for p in prompts],dim=1)
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        rows=[];features=[];eval_examples=[];parity=[];guard.state['phase']='sampling';guard.publish()
        reference={r['motion_id']:r for r in plan['references'][job['id']]['rows']}
        for ri,r in enumerate(plan['examples']):
            mid=r['motion_id'];item=dict(data[mid],motion=np.zeros((r['frames'],263),np.float32),text=r['caption'],
                sensor_mask=np.array([False,False,False,False,True,False]))
            _,base_y=batch_inputs([item],[dict(text_present=True,imu_present=job['arm']!='MDM')],'cuda:0')
            if job['arm']=='MDM':control=torch.zeros((1,r['frames'],512),device='cuda:0');present=base_y['imu_condition_present']
            else:
                with torch.inference_mode():control,present=encode_control(encoder,base_y,mode='none')
            control_sha=array_sha(control)
            def generate(text_embedding,caption):
                _,y=batch_inputs([item],[dict(text_present=True,imu_present=job['arm']!='MDM')],'cuda:0')
                y.update(text_embed=text_embedding,imu_control=control,imu_condition_present=present,imu_control_mode='none',
                    text=[caption],text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'));y.pop('imu_reference')
                return sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                    sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
            if ri==0 and job['parity_check']:
                value,random=generate(oldcache[mid],r['caption']);decoded=backbone.decode_motion(value)
                with np.load(verify(reference[mid]['source'])) as z:
                    ef=float(np.max(np.abs(value.cpu().numpy().astype(np.float64)-z['normalized_humanml263'])));em=float(np.max(np.abs(decoded.cpu().numpy().astype(np.float64)-z['motion'])))
                assert ef<=2e-5 and em<=2e-5 and random[0]['random_plan_id']==reference[mid]['random_plans'][0]['random_plan_id']
                parity.append(dict(motion_id=mid,feature_max_abs=ef,joint_max_abs_m=em,reference=reference[mid]['source']))
            for pi,prompt in enumerate(prompts):
                started=time.monotonic();variant=prompt['variant'];reuse=r['caption']==prompt['caption']
                if reuse:
                    ref=reference[mid]
                    assert array_sha(edited[:,pi:pi+1])==ref['text_embedding_sha256']
                    with np.load(verify(ref['source'])) as z:motion=z['motion'][0].copy();feature=z['normalized_humanml263'][0,:,0].T.copy()
                    source=ref['source'];random=ref['random_plans']
                else:
                    value,random=generate(edited[:,pi:pi+1].clone(),prompt['caption']);decoded=backbone.decode_motion(value);guard.ensure_finite(decoded,'decoded motion')
                    motion=decoded[0].cpu().numpy();feature=value[0,:,0].T.cpu().numpy()
                    path=output/(mid+'-'+variant+'.npz');np.savez_compressed(path,normalized_humanml263=value.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool));source=artifact(path)
                    guard.state['samples']+=1;guard.state['decodes']+=1
                row=dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,variant=variant,
                    caption=prompt['caption'],checkpoint=job['checkpoint'],input=r['input'],source=source,random_plans=random,
                    control_sha256=control_sha,text_embedding_sha256=array_sha(edited[:,pi:pi+1]),reused=reuse,metrics=edit_metrics(motion,data[mid]['gt']),
                    sampling_elapsed_seconds=time.monotonic()-started)
                features.append(feature);eval_examples.append(dict(r,**{k:prompt[k] for k in ['caption','tokens','caption_length']}));rows.append(row)
                write(ANALYSIS/'cases'/job['id']/variant/(mid+'.json'),dict(motion=motion.tolist(),**row))
                guard.state['active_case']=mid+'-'+variant;guard.publish()
        guard.state['phase']='semantic_evaluation';guard.publish();evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        text,embedding=co_embeddings(evaluator,vectorizer,eval_examples,features,means,guard)
        with np.load(verify(plan['text_embeddings'])) as z:targets=z['text'].copy()
        for i,row in enumerate(rows):
            pi=VARIANTS.index(row['variant']);np.testing.assert_allclose(text[i],targets[pi],atol=2e-5,rtol=2e-5)
            preference=text_preference(embedding[i],targets,pi);row['text_distances']=preference.pop('distances');row['metrics'].update(preference);row['embedding']=embedding[i].tolist()
            page=ANALYSIS/'cases'/job['id']/row['variant']/(row['motion_id']+'.json');value=read(page);value.update(row);write(page,value)
        assert len(rows)==24 and sum(r['reused'] for r in rows)==2 and guard.state['samples']==22
        assert guard.state['mdm_calls']==(22+job['parity_check'])*1000 and guard.state['encoder_calls']==(0 if job['arm']=='MDM' else 8)
        assert guard.state['semantic_batches']==1 and model.rot2xyz.calls==0
        result=dict(**job,rows=rows,parity=parity,SMPL_calls=0)
        write(output/'pass.json',result);write(ANALYSIS/'passes'/(job['id']+'.json'),result)
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.publish();raise


def summarize(plan,final=False):
    passes=[read(p) for p in sorted((ANALYSIS/'passes').glob('*.json'))];rows=[r for p in passes for r in p['rows']];summary={}
    for arm in ARMS:
        summary[arm]={}
        for variant in VARIANTS:
            selected=[r for r in rows if r['arm']==arm and r['variant']==variant]
            if not selected:continue
            values={}
            for k in sorted(selected[0]['metrics']):
                seed_means=[np.mean([r['metrics'][k] for r in selected if r['training_seed']==s]) for s in sorted({r['training_seed'] for r in selected},key=lambda x:x or 0)]
                source_means=[np.mean([r['metrics'][k] for r in selected if r['motion_id']==mid]) for mid in sorted({r['motion_id'] for r in selected})]
                values[k]=dict(mean=float(np.mean(seed_means)),training_seed_std=float(np.std(seed_means,ddof=1)) if len(seed_means)>1 else None,
                    source_bootstrap95CI=bootstrap_means(source_means,seed=20261020) if final else None)
            summary[arm][variant]=dict(metrics=values,samples=len(selected),sources=len({r['motion_id'] for r in selected}),
                training_seeds=len({r['training_seed'] for r in selected}))
    write(ANALYSIS/'summary.json',dict(status='completed' if final else 'partial',summary=summary,samples=len(rows),sources=8,scientific_limits=plan['scientific_limits']))
    live=read(ANALYSIS/'live.json');live.update(summary=summary,completed_rows=len(rows));write(ANALYSIS/'live.json',live)
    if rows:
        with (ANALYSIS/'per_sample.csv').open('w') as f:
            keys=sorted(rows[0]['metrics']);writer=csv.DictWriter(f,fieldnames=['arm','training_seed','sampling_seed','motion_id','variant','reused']+keys);writer.writeheader()
            for r in rows:writer.writerow({**{k:r[k] for k in ['arm','training_seed','sampling_seed','motion_id','variant','reused']},**r['metrics']})


def audit(planpath):
    plan=read(planpath);passes=[read(ANALYSIS/'passes'/(j['id']+'.json')) for j in plan['jobs']];noise={};controls={};scalars=0;reused=0;displacements=[]
    with np.load(verify(plan['text_embeddings'])) as z:targets=z['text'].copy()
    for p in passes:
        grouped={}
        for r in p['rows']:
            with np.load(verify(r['source'])) as z:motion=z['motion'][0];assert z['frame_mask'].all() and np.isfinite(motion).all()
            with np.load(verify(r['input'])) as z:gt=z['gt'].copy()
            values=edit_metrics(motion,gt);pref=text_preference(r['embedding'],targets,VARIANTS.index(r['variant']));pref.pop('distances');values.update(pref)
            assert set(values)==set(r['metrics'])
            for k,v in values.items():assert np.isclose(v,r['metrics'][k],atol=1e-10,rtol=1e-10);scalars+=1
            page=read(ANALYSIS/'cases'/p['id']/r['variant']/(r['motion_id']+'.json'));np.testing.assert_array_equal(page['motion'],motion.astype(np.float64));assert page['metrics']==r['metrics']
            key=(r['sampling_seed'],r['motion_id']);value=r['random_plans'][0]['random_plan_id']
            if key in noise:assert noise[key]==value
            noise[key]=value;key=(r['arm'],r['training_seed'],r['motion_id'])
            if key in controls:assert controls[key]==r['control_sha256']
            controls[key]=r['control_sha256'];grouped.setdefault(r['motion_id'],{})[r['variant']]=motion;reused+=r['reused']
        for mid,motions in grouped.items():
            for a,b in itertools.combinations(VARIANTS,2):displacements.append(dict(arm=p['arm'],training_seed=p['training_seed'],sampling_seed=p['sampling_seed'],motion_id=mid,pair=a+'--'+b,**edit_displacement(motions[a],motions[b])))
    assert len(noise)==24 and len(controls)==80 and reused==60 and len(displacements)==720
    states=[read(RUN/j['id']/'worker_status.json') for j in plan['jobs']]
    assert sum(s['samples'] for s in states)==660 and sum(s['mdm_calls'] for s in states)==664000 and sum(s['encoder_calls'] for s in states)==216
    parity=[r for p in passes for r in p['parity']];assert len(parity)==4
    summarize(plan,final=True);write(ANALYSIS/'edit_displacements.json',dict(status='passed',rows=displacements,notes='Equal IMU/noise, different captions; no automatic semantic-success interpretation'))
    write(ANALYSIS/'audit.json',dict(status='passed',plan=artifact(planpath),new_samples=660,reused_edited=60,reused_original=240,edited_samples=720,
        scalar_replays=scalars,paired_noise_groups=24,control_fingerprint_groups=80,cross_edit_motion_pairs=720,historical_parity=parity,
        training_updates=0,formal_test=False,active_method_changed=False))


def execute(planpath):
    if RUN.exists():raise FileExistsError(RUN)
    plan=read(planpath);RUN.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];completed=[]
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    live=read(ANALYSIS/'live.json');live['status']='running';write(ANALYSIS/'live.json',live)
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for job in plan['jobs']:
                target=RUN/job['id'];target.mkdir();context=dict(plan=artifact(planpath),job=job,gpu_uuid=plan['preferred_gpu_uuid'],sample_cap=22+int(job['parity_check']),
                    previous_samples=len(completed)*22,status_path=str(target/'worker_status.json'),deadline_monotonic=min(deadline,time.monotonic()+900))
                write(target/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Queue deadline')
                preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(planpath),'--context',str(target/'execution.json'),'--output',str(target/'artifacts')]
                with (target/'worker.log').open('x') as stream:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0 and read(target/'worker_status.json')['status']=='completed',f'Worker failed:{job["id"]}'
                completed.append(job['id']);summarize(plan)
                if len(completed)==1:
                    out=ROOT/'outputs/itm_rework/protocol/publication_text_edits_first_20261020_v1';out.mkdir(parents=True)
                    with (out/'browser.log').open('x') as f:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_text_edits_frontend.cjs'),str(out/'browser')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
                    write(ANALYSIS/'first_delivery.json',dict(status='passed',job=completed[0],browser=artifact(out/'browser/browser_check.json')))
                write(RUN/'queue_status.json',dict(status='running',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
            audit(planpath)
            out=ROOT/'outputs/itm_rework/protocol/publication_text_edits_delivery_20261020_v1';out.mkdir(parents=True)
            with (out/'browser.log').open('x') as f:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_text_edits_frontend.cjs'),str(out/'browser'),'--completed'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
            write(ANALYSIS/'completion_delivery.json',dict(status='passed',audit=artifact(ANALYSIS/'audit.json'),browser=artifact(out/'browser/browser_check.json')))
            live=read(ANALYSIS/'live.json');live.update(status='completed',progress=None);write(ANALYSIS/'live.json',live)
            write(RUN/'queue_status.json',dict(status='completed',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(RUN/'queue_status.json',dict(status='failed',failure=failure,completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
        live=read(ANALYSIS/'live.json');live.update(status='failed',failure=failure);write(ANALYSIS/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker','audit']);p.add_argument('--plan',type=Path,default=PROTOCOL/'plan.json');p.add_argument('--context',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='execute':execute(a.plan.resolve())
    elif a.action=='audit':audit(a.plan.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
