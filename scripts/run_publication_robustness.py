#!/usr/bin/env python3
"""Frozen32, paired synthetic sensor stress, absolute vs same-MDM ControlNet."""
import argparse,csv,fcntl,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,artifact,verify,array_sha,encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from run_expanded_canonical_training import write
from run_mdm_correction_worker import batch_inputs
from run_publication_multimodality import HISTORY,load_architecture
from run_publication_injection_full_v2 import FullGuard,co_embeddings
from publication_head_full_metrics import retrieval_groups,retrieval_scores
from evaluate_head_semantics import load_evaluator
from itm_contended_gpu_preflight import preflight_gpu
from publication_multimodality_metrics import bootstrap_means
from publication_robustness import VARIANTS,perturb,motion_metrics

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_robustness_20261020_v1'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-robustness-20261020-v1'
RUN=ROOT/'outputs/itm_rework/method/publication_robustness_authorized_20261020_v1'
SEEDS=[20261012,20261013,20261014];SAMPLES=[20261112,20261113,20261114];ARMS=['MDM','absolute','controlnet']
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'


def base_id(arm,seed,sample):return f'{arm}-{seed or 0}-{sample}'


def load_item(r):
    with np.load(verify(r['input'])) as z:item={k:z[k].copy() for k in ['motion','gt','imu','reference','timestamps','acceleration','orientation']}
    return dict(item,text=r['caption'])


def augment_retrieval(rows,text,embedding,groups):
    matching,ranks=retrieval_scores(text,embedding,groups)
    for i,r in enumerate(rows):
        r['metrics'].update(matching_score=float(matching[i]),retrieval_rank_32candidate=int(ranks[i]),
            R_precision_top1_32candidate=float(ranks[i]<=1),R_precision_top2_32candidate=float(ranks[i]<=2),R_precision_top3_32candidate=float(ranks[i]<=3))
        r['text_embedding']=text[i].tolist();r['motion_embedding']=embedding[i].tolist()


def prepare():
    if PROTOCOL.exists() or ANALYSIS.exists() or RUN.exists():raise FileExistsError('Fresh identity required')
    mm=read(MM);examples=mm['examples'];assert len(examples)==len({r['source_group_id'] for r in examples})==32
    dataset=read(verify(mm['dataset']));models=[m for m in mm['models'] if m['arm'] in ['absolute','controlnet']];assert len(models)==6
    mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    dependencies=[artifact(MM),mm['dataset']]+list(mm['semantic_assets'].values())
    dependencies += [artifact(ROOT/'scripts'/f) for f in ['run_publication_robustness.py','publication_robustness.py','run_publication_multimodality.py',
        'mdm_ric_only_runtime.py','run_publication_injection_full_v2.py','run_mdm_correction_worker.py','check_publication_robustness_frontend.cjs']]
    dependencies += [artifact(ROOT/f) for f in ['tests/test_publication_robustness.py','src/itm/models/mdm_sampling.py','src/itm/models/mdm_imu_control.py',
        'src/itm/models/mdm_controlnet_baseline.py','src/itm/demo/static/robustness-review.html','src/itm/demo/static/robustness-review.js',
        'src/itm/demo/static/review-geometry.js','docs/itm_rework/protocol/ACTIVE_HEAD_METHOD_20261015.json']]
    references={};historical={}
    for arm in ARMS:
        history=HISTORY[arm if arm!='MDM' else 'absolute'];oldplan=ROOT/'docs/itm_rework/protocol'/history[0]/'plan.json';old=read(oldplan)
        delivery=ROOT/'outputs/itm_rework/analysis'/history[2]/'completion_delivery.json';assert read(delivery)['status']=='passed'
        dependencies += [artifact(oldplan),artifact(delivery)]
        for job in old['jobs']:
            if job['arm']!=arm:continue
            path=ROOT/'outputs/itm_rework/method'/history[1]/job['id']/'artifacts/pass.json';p=read(path)
            references[job['id']]=dict(result=artifact(path),rows=[r for r in p['rows'] if r['motion_id'] in {e['motion_id'] for e in examples}])
            historical[job['id']]=p
    assert len(references)==21 and all(len(v['rows'])==32 for v in references.values())
    for a in dependencies:verify(a)
    PROTOCOL.mkdir(parents=True);ANALYSIS.mkdir(parents=True);signal_audit=[]
    for r in examples:
        item=load_item(r);gt=read(Path(mm['analysis_directory'])/'GT'/(r['motion_id']+'.json'));write(ANALYSIS/'GT'/(r['motion_id']+'.json'),gt)
        for v in VARIANTS:
            changed,info=perturb(item,v,r['source_group_id'],dataset['normalization'])
            info.update(motion_id=r['motion_id'],head_IMU_sha256=array_sha(changed['imu'][:,4]),IMU_valid_sha256=array_sha(changed['imu_valid']),
                timestamps_sha256=array_sha(changed['timestamps']),complete_frames=r['frames'])
            write(ANALYSIS/'signals'/v/(r['motion_id']+'.json'),info)
            signal_audit.append({k:info[k] for k in ['motion_id','variant','head_IMU_sha256','IMU_valid_sha256','timestamps_sha256','complete_frames']})
    write(PROTOCOL/'signal_audit.json',dict(status='passed',rows=signal_audit,normalization=dataset['normalization'],source='Frozen train-only statistics, no fit or cache rebuild'))
    models.sort(key=lambda m:(['absolute','controlnet'].index(m['arm']),m['training_seed']))
    jobs=[]
    for sample in SAMPLES:
        for seed in SEEDS:
            for v in VARIANTS[1:]:
                for arm in ['absolute','controlnet']:
                    m=next(m for m in models if m['arm']==arm and m['training_seed']==seed)
                    jobs.append(dict(m,sampling_seed=sample,variant=v,id=base_id(arm,seed,sample)+'--'+v,
                        clean_parity=seed==SEEDS[0] and sample==SAMPLES[0] and v==VARIANTS[1]))
    plan=dict(version='publication-robustness-20261020-v1',dataset=mm['dataset'],common=mm['common'],mdm_root=mm['mdm_root'],semantic_assets=mm['semantic_assets'],
        examples=examples,models=models,jobs=jobs,references=references,sampling=mm['sampling'],training_seeds=SEEDS,sampling_seeds=SAMPLES,retrieval_groups=retrieval_groups(32),
        analysis_directory=str(ANALYSIS),preferred_gpu_uuid=mm['preferred_gpu_uuid'],expected_artifacts=dependencies+[artifact(PROTOCOL/'signal_audit.json')],
        budget=dict(samples=1728,jobs=54,samples_per_job=32,parity_replays=2,total_generated=1730,mdm_calls=1730000,context_rows=2688,
            unique_historical_outputs=672,reused_context_rows=960,training_updates=0,absolute_seconds=21600,per_job_seconds=900,memory_bytes=8*1024**3,first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['Same predeclared32 hash-selected val sources as completed conditionalMM; no selection using performance or hand-picked demonstration cases.',
            'Three single-factor stress conditions, no sweep: world linear acceleration Gaussian noise sigma0.1m/s2 per axis; right-multiplicative localY mounting rotation10deg at same sensor origin; central[floor(.4T),floor(.6T)) IMU frames invalid.',
            'Stress amplitudes are synthetic choices, not measured device distributions. One fixed source-addressed noise realization per clip, shared by models, training seeds and sample repeats; no sensor-noise Monte Carlo claim.',
            'Mounting perturbation changes R_world_from_sensor @ Q_localY, not the sensor origin or world linear acceleration; compensation deliberately absent. This is not full extrinsic recalibration or translated sensor placement.',
            'Missing frames are marked invalid, not treated as zero readings. Physical timestamps, motion mask, complete generation length and original text are preserved. Control is gated at invalid frames; body prior may attend across them.',
            'Only inference inputs change. Original complete GT remains paired target under measurement corruption. No noise augmentation/retraining, coefficient or checkpoint tuning.',
            'Absolute main method and same-MDM ControlNet-style baseline, each3 training seeds and3 sampling repeats. Clean outputs and MDM reused; two first-seed clean replays verify exact historical path.',
            'All methods report same head-relative/world joint proxies, fullbody/root diagnostics, common fullbody Matching and one fixed32-candidate retrieval group. Recompute clean retrieval for this32 pool, never copy157-candidate ranks.',
            'No small32 FID, new formal conditionalMM or cropped evaluator. Quality proxies retain GT-contact coverage and missing values when no contact; joints are not recovered IMU installation signals.',
            'Per-source degradation is perturbed minus clean with the same trained model and sampling noise; average repeats/seeds within source before source bootstrap. Multiple outputs are not independent sources.',
            'Fixed frozen MDM/CLIP,1000DDPM,CFG2.5/1/1,strictFP32 and source-addressed diffusion noise. No candidate adoption or paper modification.',
            'Development robustness evidence only, not formaltest or real-device/subject/pretraining-unseen certification; human semantic review remains pending.'])
    write(PROTOCOL/'plan.json',plan)
    for jid,reference in references.items():
        old=historical[jid];by_id={r['motion_id']:r for r in reference['rows']}
        with np.load(verify(old['embeddings'])) as z:
            ids=z['ids'].tolist();indices=[ids.index(r['motion_id']) for r in examples];text=z['text'][indices].copy();embedding=z['generated'][indices].copy()
        for v in VARIANTS if old['arm']=='MDM' else ['clean']:
            rows=[]
            for r in examples:
                ref=by_id[r['motion_id']];rows.append(dict(ref,variant=v,metrics=dict(ref['metrics']),reused=True,historical_pass=reference['result']))
            augment_retrieval(rows,text,embedding,plan['retrieval_groups'])
            for row in rows:
                with np.load(verify(row['source'])) as z:motion=z['motion'][0]
                write(ANALYSIS/'cases'/jid/v/(row['motion_id']+'.json'),dict(row,motion=motion.tolist()))
            write(ANALYSIS/'passes'/(jid+'--'+v+'.json'),dict(arm=old['arm'],training_seed=old['training_seed'],sampling_seed=old['sampling_seed'],variant=v,rows=rows,reused=True))
    write(ANALYSIS/'live.json',dict(title='步骤21 · 单头IMU扰动稳定性',status='prepared',plan=artifact(PROTOCOL/'plan.json'),examples=examples,
        training_seeds=SEEDS,sampling_seeds=SAMPLES,summary={},completed_samples=0,total_samples=1728,progress=None,notes=plan['scientific_limits']))
    summarize(plan)
    print(dict(status='prepared',sources=32,jobs=54,new_samples=1728,parity_replays=2,reused_context_rows=960,plan=artifact(PROTOCOL/'plan.json')),flush=True)


class Guard(FullGuard):
    def forward(self,module,args):
        self.state['mdm_calls']+=1
        if self.state['mdm_calls']>self.context['sample_cap']*1000:raise RuntimeError('Denoiser cap')


def worker(planpath,contextpath,output):
    plan,context=read(planpath),read(contextpath);guard=Guard(context,plan)
    try:
        assert artifact(planpath)==context['plan'] and os.environ.get('CUDA_VISIBLE_DEVICES')==context['gpu_uuid']
        for a in plan['expected_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        job=context['job'];torch.manual_seed(job['training_seed']);np.random.seed(job['sampling_seed'])
        dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        model,diffusion,controlled,encoder,original,handles,backbone=load_architecture(plan,job,mean,std)
        model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward)
        output.mkdir(parents=True,exist_ok=False);examples=plan['examples'];wanted={r['motion_id'] for r in examples};cache={}
        ordered=sorted(dataset['records'],key=lambda r:r['motion_id'])
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                records=ordered[start:start+64];embedding=model.encode_text([r['text'] for r in records]);guard.ensure_finite(embedding,'CLIP')
                guard.state['caption_batches']+=1;guard.state['caption_examples']+=len(records)
                for i,r in enumerate(records):
                    if r['motion_id'] in wanted:cache[r['motion_id']]=embedding[:,i:i+1].clone()
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        rows=[];features=[];parity=[];jid=base_id(job['arm'],job['training_seed'],job['sampling_seed'])
        refs={r['motion_id']:r for r in plan['references'][jid]['rows']}
        for ri,r in enumerate(examples):
            mid=r['motion_id'];item=load_item(r)
            def generate(variant):
                changed,info=perturb(item,variant,r['source_group_id'],dataset['normalization'])
                condition=dict(changed,motion=np.zeros((r['frames'],263),np.float32))
                _,y=batch_inputs([condition],[dict(text_present=True,imu_present=True)],'cuda:0')
                y['imu_frame_mask']=torch.from_numpy(changed['imu_valid'][None]).to('cuda:0')
                assert y['lengths'].item()==r['frames'] and y['mask'].all() and torch.equal(y['imu_timestamps'].cpu(),torch.from_numpy(item['timestamps'][None]))
                with torch.inference_mode():control,present=encode_control(encoder,y,mode='none')
                if variant=='middle_gap':assert torch.count_nonzero(control[:,~y['imu_frame_mask'][0]]).item()==0
                y.update(text_embed=cache[mid],imu_control=control,imu_condition_present=present,imu_control_mode='none',
                    text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'));y.pop('imu_reference')
                signal_page=read(ANALYSIS/'signals'/variant/(mid+'.json'))
                assert array_sha(changed['imu'][:,4])==signal_page['head_IMU_sha256'] and array_sha(changed['imu_valid'])==signal_page['IMU_valid_sha256']
                generated,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                    sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
                return generated,backbone.decode_motion(generated),random,control,signal_page
            if ri==0 and job['clean_parity']:
                value,joints,random,_,_=generate('clean');ref=refs[mid]
                with np.load(verify(ref['source'])) as z:
                    ef=float(np.max(np.abs(value.cpu().numpy().astype(float)-z['normalized_humanml263'])));em=float(np.max(np.abs(joints.cpu().numpy().astype(float)-z['motion'])))
                assert ef<=2e-5 and em<=2e-5 and random[0]['random_plan_id']==ref['random_plans'][0]['random_plan_id']
                parity.append(dict(motion_id=mid,feature_max_abs=ef,joint_max_abs_m=em,source=ref['source']))
            value,joints,random,control,signal_page=generate(job['variant']);guard.ensure_finite(joints,'Decoded motion')
            motion=joints[0].cpu().numpy();path=output/(mid+'.npz')
            np.savez_compressed(path,normalized_humanml263=value.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool))
            row=dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],variant=job['variant'],motion_id=mid,
                source=artifact(path),input=r['input'],checkpoint=job['checkpoint'],random_plans=random,control_sha256=array_sha(control),
                head_IMU_sha256=signal_page['head_IMU_sha256'],IMU_valid_sha256=signal_page['IMU_valid_sha256'],
                text_embedding_sha256=array_sha(cache[mid]),metrics=motion_metrics(motion,item,mean,std),reused=False)
            write(ANALYSIS/'cases'/jid/job['variant']/(mid+'.json'),dict(row,motion=motion.tolist()))
            rows.append(row);features.append(value[0,:,0].T.cpu().numpy());guard.state['samples']+=1;guard.state['decodes']+=1
            guard.state['phase']='sampling';guard.state['active_case']=mid;guard.publish()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'));means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
        text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard);augment_retrieval(rows,text,embedding,plan['retrieval_groups'])
        for row in rows:
            path=ANALYSIS/'cases'/jid/job['variant']/(row['motion_id']+'.json');page=read(path);page.update(row);write(path,page)
        assert guard.state['samples']==guard.state['decodes']==32 and guard.state['mdm_calls']==context['sample_cap']*1000
        assert guard.state['encoder_calls']==context['sample_cap'] and guard.state['caption_batches']==23 and guard.state['caption_examples']==1437
        assert guard.state['semantic_batches']==1 and model.rot2xyz.calls==0
        result=dict(**job,rows=rows,parity=parity,SMPL_calls=0);write(output/'pass.json',result);write(ANALYSIS/'passes'/(job['id']+'.json'),result)
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as e:guard.state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));guard.publish();raise


def summarize(plan,final=False):
    rows=[r for f in sorted((ANALYSIS/'passes').glob('*.json')) for r in read(f)['rows']];summary={}
    for arm in ARMS:
        summary[arm]={}
        for v in VARIANTS:
            selected=[r for r in rows if r['arm']==arm and r['variant']==v]
            if not selected:continue
            values={}
            for key in sorted(selected[0]['metrics']):
                finite=[r for r in selected if isinstance(r['metrics'][key],(float,int)) and not isinstance(r['metrics'][key],bool)]
                seeds=[np.mean([r['metrics'][key] for r in finite if r['training_seed']==s]) for s in sorted({r['training_seed'] for r in finite},key=lambda x:x or 0)]
                source=[np.mean([r['metrics'][key] for r in finite if r['motion_id']==mid]) for mid in sorted({r['motion_id'] for r in finite})]
                values[key]=dict(mean=float(np.mean(seeds)) if seeds else None,training_seed_std=float(np.std(seeds,ddof=1)) if len(seeds)>1 else None,
                    source_bootstrap95CI=bootstrap_means(source,seed=20261020) if final and source else None,valid_sources=len(source),total_sources=32)
            summary[arm][v]=dict(metrics=values,samples=len(selected),sources=len({r['motion_id'] for r in selected}),training_seeds=len({r['training_seed'] for r in selected}))
    write(ANALYSIS/'summary.json',dict(status='completed' if final else 'partial',summary=summary,context_rows=len(rows),scientific_limits=plan['scientific_limits']))
    live=read(ANALYSIS/'live.json');live.update(summary=summary,completed_rows=len(rows));write(ANALYSIS/'live.json',live)
    with (ANALYSIS/'per_sample.csv').open('w') as f:
        keys=sorted(rows[0]['metrics']);writer=csv.DictWriter(f,fieldnames=['arm','training_seed','sampling_seed','motion_id','variant','reused']+keys);writer.writeheader()
        for r in rows:writer.writerow({**{k:r[k] for k in ['arm','training_seed','sampling_seed','motion_id','variant','reused']},**r['metrics']})


def audit_rows(plan,rows):
    dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    inputs={r['motion_id']:load_item(r) for r in plan['examples']};scalars=0;noise={};signals={}
    for r in rows:
        with np.load(verify(r['source'])) as z:motion=z['motion'][0];assert z['frame_mask'].all()
        values=motion_metrics(motion,inputs[r['motion_id']],mean,std)
        for k,v in values.items():
            if v is None:assert r['metrics'][k] is None
            else:assert np.isclose(v,r['metrics'][k],atol=1e-10,rtol=1e-10);scalars+=1
        matching=float(np.linalg.norm(np.array(r['text_embedding'])-r['motion_embedding']));assert np.isclose(matching,r['metrics']['matching_score'],atol=1e-10,rtol=1e-10)
        jid=base_id(r['arm'],r['training_seed'],r['sampling_seed']);page=read(ANALYSIS/'cases'/jid/r['variant']/(r['motion_id']+'.json'))
        np.testing.assert_array_equal(page['motion'],motion.astype(float));assert page['metrics']==r['metrics']
        key=(r['sampling_seed'],r['motion_id']);address=r['random_plans'][0]['random_plan_id']
        if key in noise:assert noise[key]==address
        noise[key]=address
        if not r['reused']:
            key=(r['variant'],r['motion_id']);fingerprint=(r['head_IMU_sha256'],r['IMU_valid_sha256'])
            if key in signals:assert signals[key]==fingerprint
            signals[key]=fingerprint
    return dict(scalar_replays=scalars,source_noise_groups=len(noise),corruption_fingerprint_groups=len(signals))


def final_audit(planpath):
    plan=read(planpath);passes=[read(f) for f in sorted((ANALYSIS/'passes').glob('*.json'))];rows=[r for p in passes for r in p['rows']]
    assert len(passes)==84 and len(rows)==2688
    checks=audit_rows(plan,rows)
    for p in passes:
        text=np.array([r['text_embedding'] for r in p['rows']]);emb=np.array([r['motion_embedding'] for r in p['rows']]);_,rank=retrieval_scores(text,emb,plan['retrieval_groups'])
        np.testing.assert_array_equal(rank,[r['metrics']['retrieval_rank_32candidate'] for r in p['rows']])
    index={(r['arm'],r['training_seed'],r['sampling_seed'],r['variant'],r['motion_id']):r for r in rows};effects={};keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','head_or_wrists_position_joint_proxy_m','matching_score','R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']
    source_effects={}
    for arm in ['absolute','controlnet']:
        for v in VARIANTS[1:]:
            name=arm+'/'+v;effects[name]={};source_effects[name]={}
            for k in keys:
                values=[]
                for ex in plan['examples']:
                    mid=ex['motion_id'];delta=[index[arm,s,n,v,mid]['metrics'][k]-index[arm,s,n,'clean',mid]['metrics'][k] for s in SEEDS for n in SAMPLES]
                    values.append(float(np.mean(delta)))
                effects[name][k]=dict(mean_difference=float(np.mean(values)),source_bootstrap95CI=bootstrap_means(values,seed=20261020),sources=32)
                source_effects[name][k]=values
    interactions={v:{k:dict(mean_difference=float(np.mean(np.array(source_effects['controlnet/'+v][k])-source_effects['absolute/'+v][k])),
        source_bootstrap95CI=bootstrap_means(np.array(source_effects['controlnet/'+v][k])-source_effects['absolute/'+v][k],seed=20261020)) for k in keys} for v in VARIANTS[1:]}
    states=[read(RUN/j['id']/'worker_status.json') for j in plan['jobs']]
    assert sum(s['samples'] for s in states)==1728 and sum(s['mdm_calls'] for s in states)==1730000
    parity=[r for j in plan['jobs'] for r in read(RUN/j['id']/'artifacts/pass.json')['parity']];assert len(parity)==2
    assert checks['source_noise_groups']==96 and checks['corruption_fingerprint_groups']==96
    summarize(plan,True);write(ANALYSIS/'paired_degradation.json',dict(status='passed',effects=effects,controlnet_minus_absolute_degradation=interactions,source_effects=source_effects,source_resamples=2000))
    write(ANALYSIS/'audit.json',dict(status='passed',plan=artifact(planpath),new_samples=1728,context_rows=2688,**checks,historical_parity=parity,training_updates=0,formal_test=False))


def execute(planpath):
    if RUN.exists():raise FileExistsError(RUN)
    plan=read(planpath);RUN.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];completed=[]
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in plan['expected_artifacts']:verify(a)
    live=read(ANALYSIS/'live.json');live['status']='running';write(ANALYSIS/'live.json',live)
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for job in plan['jobs']:
                target=RUN/job['id'];target.mkdir();context=dict(plan=artifact(planpath),job=job,gpu_uuid=plan['preferred_gpu_uuid'],sample_cap=32+int(job['clean_parity']),
                    previous_samples=len(completed)*32,status_path=str(target/'worker_status.json'),deadline_monotonic=min(deadline,time.monotonic()+900))
                write(target/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Queue deadline')
                preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(planpath),'--context',str(target/'execution.json'),'--output',str(target/'artifacts')]
                with (target/'worker.log').open('x') as f:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT);write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0 and read(target/'worker_status.json')['status']=='completed',f'Worker failed:{job["id"]}'
                completed.append(job['id']);summarize(plan)
                if len(completed)==1:
                    out=ROOT/'outputs/itm_rework/protocol/publication_robustness_first_20261020_v1';out.mkdir(parents=True)
                    checks=audit_rows(plan,read(target/'artifacts/pass.json')['rows'])
                    with (out/'browser.log').open('x') as f:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_robustness_frontend.cjs'),str(out/'browser')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
                    write(ANALYSIS/'first_delivery.json',dict(status='passed',job=job['id'],new_samples=32,**checks,browser=artifact(out/'browser/browser_check.json')))
                write(RUN/'queue_status.json',dict(status='running',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
            final_audit(planpath);out=ROOT/'outputs/itm_rework/protocol/publication_robustness_delivery_20261020_v1';out.mkdir(parents=True)
            with (out/'browser.log').open('x') as f:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_robustness_frontend.cjs'),str(out/'browser'),'--completed'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)
            write(ANALYSIS/'completion_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'audit.json'),browser=artifact(out/'browser/browser_check.json')))
            live=read(ANALYSIS/'live.json');live.update(status='completed',progress=None);write(ANALYSIS/'live.json',live)
            write(RUN/'queue_status.json',dict(status='completed',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(RUN/'queue_status.json',dict(status='failed',failure=failure,completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
        live=read(ANALYSIS/'live.json');live.update(status='failed',failure=failure);write(ANALYSIS/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker']);p.add_argument('--plan',type=Path,default=PROTOCOL/'plan.json');p.add_argument('--context',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='execute':execute(a.plan.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
