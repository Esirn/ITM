#!/usr/bin/env python3
"""Bounded existing-weight val probe: branch presence, IMU information and CFG."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time,shutil
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,encode_control,array_sha
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import summarize,source_effects,unique_artifacts

PROTOCOL=ROOT/'docs/itm_rework/protocol/controlnet_research_probe_20261103_v2'
RUN=ROOT/'outputs/itm_rework/method/controlnet_research_probe_authorized_20261103_v2'
OUT=ROOT/'outputs/itm_rework/analysis/controlnet-research-probe-20261103-v2'
DELIVERY=ROOT/'outputs/itm_rework/protocol/controlnet_research_probe_20261103_v2'
CONDITIONS=ROOT/'docs/itm_rework/protocol/publication_conditions_20261015_v1/plan.json'
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json'
DIRECT=ROOT/'docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json'
SEED=20261012;SAMPLE=20261112
BASE=['mdm_text','paired'];NEW=['branch_only','mismatched','conditional_text_cfg']

def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT,DELIVERY])
    cp,mm,full,direct=[read(p) for p in [CONDITIONS,MM,FULL,DIRECT]]
    eligible=[r for r in cp['examples'] if r['motion_id'] in cp['common_ids']]
    examples=sorted([dict(r) for r in sorted(eligible,key=lambda r:hashlib.sha256(('controlnet-insight-probe-20261103:'+r['source_group_id']).encode()).hexdigest())[:32]],key=lambda r:r['motion_id'])
    ids={r['motion_id'] for r in examples};assert len(ids)==32
    model=next(m for m in mm['models'] if m['arm']=='controlnet' and m['training_seed']==SEED)
    refs={};deps=mm['expected_artifacts']+[artifact(p) for p in [Path(__file__),CONDITIONS,MM,FULL,DIRECT,
        ROOT/'scripts/controlnet_research_guidance_20261103.py',ROOT/'tests/test_controlnet_research_guidance_20261103.py',
        ROOT/'src/itm/demo/static/controlnet-probe-20261103-v2.html',ROOT/'src/itm/demo/static/controlnet-probe-20261103-v2.js',ROOT/'scripts/check_controlnet_research_probe_20261103_v2.cjs']]
    for arm,path in [('mdm_text',ROOT/f'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1/MDM-0-{SAMPLE}/artifacts/pass.json'),
                     ('paired',ROOT/f'outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/controlnet-{SEED}-{SAMPLE}/artifacts/pass.json')]:
        passed=read(path);refs[arm]=dict(pass_artifact=artifact(path),rows=[r for r in passed['rows'] if r['motion_id'] in ids],all_rows=passed['rows'],embeddings=passed['embeddings'])
        assert len(refs[arm]['rows'])==32;deps += [artifact(path),passed['embeddings']]+[r['source'] for r in refs[arm]['rows']]
    dataset=read(verify(full['dataset']));records={r['motion_id']:r for r in dataset['records']}
    for e in examples:
        donor=next(r for r in cp['examples'] if r['motion_id']==cp['donors'][e['motion_id']]);e['donor']=donor
        assert donor['frames']==e['frames'] and donor['source_group_id']!=e['source_group_id']
        with np.load(verify(e['input'])) as a,np.load(verify(donor['input'])) as b:np.testing.assert_array_equal(a['timestamps'],b['timestamps'])
        deps += [e['input'],donor['input']]
    parity=[]
    for mid in ['001539','002137','014437','012696']:
        for arm in BASE:
            row=next(r for r in refs[arm]['all_rows'] if r['motion_id']==mid)
            parity.append(dict(arm=arm,motion_id=mid,input=records[mid]['input'],source=row['source']));deps += [row['source'],records[mid]['input']]
    for v in refs.values():v.pop('all_rows')
    deps += [model['checkpoint'],direct['text_cache']];deps=unique_artifacts(deps)
    for a in deps:verify(a)
    notes=[
        'Exploratory development probe, not a new final method or formaltest.32 sources chosen by fixed sourcehash from the103 exact-duration donor pool; no output-based selection.',
        'One predeclared training seed20261012 and sampling seed20261112. Final8000 ControlNet weights frozen. No retraining, no parameter sweep, no best-of.',
        'Branch-only: keep trainable-copy path active with valid presence, replace encodedIMU by exact zero and remove rawIMU from denoiser conditions. This is an internal feature intervention, NOT zero physical acceleration or a real static measurement.',
        'Paired vs branch-only separates observation information from the presence of a motion/text/time-conditioned learned branch. Effects do not by themselves prove a mechanism or causal generalization.',
        'Mismatch uses the old fixed same-duration independent donor, with identical timestamps and no stretching. Errors against originalGT are negative-control diagnostics, not unique counterfactual motion correctness.',
        'CurrentCFG with(2.5,1,1) simplifies toTI+1.5*(T-U). Conditional-textCFG uses(2.5,1,2.5), algebraicallyI+2.5*(TI-I). Both are known guidance compositions; neither is claimed novel.',
        'Selected-step branchRMS/cosines describe normalized263D model space, not physical measurement consistency or proof of semantic conflict.',
        'Use32 fixed candidates for complete-arm retrieval. No32-sourceFID. All control, Matching, retrieval and quality proxies retained; no GT trajectory or pose enters inference.',
        'Sourcebootstrap2000 estimates variation across these32 sources after this single model/draw; it does not include training/sampling uncertainty. Any promising result needs further validation.',
        'OfficialOmniControl also uses analytic position guidance and jointly fine-tunesMDM/control. This experiment remains the existing frozen-base rawIMU task adaptation, not an officialOmniControl reproduction.']
    for p in [PROTOCOL,OUT,DELIVERY]:p.mkdir(parents=True)
    plan=dict(version='controlnet-research-probe-20261103-v2',model=model,examples=examples,mdm_plan=artifact(MM),condition_plan=artifact(CONDITIONS),dataset=full['dataset'],
        common=full['common'],semantic_assets=full['semantic_assets'],mdm_root=full['mdm_root'],text_cache=direct['text_cache'],references=refs,parity=parity,
        predecessor_failure=artifact(ROOT/'outputs/itm_rework/method/controlnet_research_probe_authorized_20261103_v1/queue_status.json'),
        expected_artifacts=deps,preferred_gpu_uuid=full['preferred_gpu_uuid'],training_seed=SEED,sampling_seed=SAMPLE,arms=BASE+NEW,
        retrieval_groups=[dict(candidates=list(range(32)),query_count=32)],trace_steps=[999,800,600,400,200,100,50,10,0],
        budget=dict(samples=96,reused=64,parity_samples=8,absolute_seconds=7200,memory_bytes=8*1024**3,minimum_free_bytes=8*1024**3,training_updates=0,first_failure_stop=True,automatic_failure_retry=False),notes=notes)
    write(PROTOCOL/'plan.json',plan)
    for ex in examples:
        mid=ex['motion_id'];compact(OUT/'GT'/(mid+'.json'),read(Path(full['analysis_directory'])/'GT'/(mid+'.json')))
        for arm in BASE:
            row=next(r for r in refs[arm]['rows'] if r['motion_id']==mid)
            with np.load(verify(row['source'])) as z:motion=z['motion'][0]
            compact(OUT/'cases'/arm/(mid+'.json'),dict(motion=motion.tolist(),metrics=row['metrics'],provenance=row))
    write(OUT/'live.json',dict(status='prepared',plan=artifact(PROTOCOL/'plan.json'),examples=examples,arms=BASE+NEW,completed_arms=BASE.copy(),completed_samples=0,total_samples=96,
        summary=[],effects={},notes=notes,progress=None,training_seed=SEED,sampling_seed=SAMPLE))
    print(json.dumps(dict(status='prepared',sources=32,new_samples=96,reused=64)),flush=True)

def analyze():
    from evaluate_head_semantics import load_evaluator
    from run_publication_injection_full_v2 import co_embeddings
    from publication_robustness import motion_metrics
    from run_publication_robustness import load_item,augment_retrieval
    from train_mdm_imu_control import _legacy_compatibility
    plan=read(PROTOCOL/'plan.json');torch.set_num_threads(2);_legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'));counter=type('Counter',(),{'state':dict(semantic_batches=0),'check':lambda self:None})()
    rows=[];audits=[]
    for arm in plan['arms']:
        pp=OUT/'passes'/(arm+'.json')
        if arm in BASE:source_rows=plan['references'][arm]['rows']
        elif pp.exists():source_rows=read(pp)['rows']
        else:continue
        assert len(source_rows)==32;features=[];group=[];scalar=0
        for ex in plan['examples']:
            mid=ex['motion_id'];row=next(r for r in source_rows if r['motion_id']==mid)
            with np.load(verify(row['source'])) as z:f=z['normalized_humanml263'][0,:,0].T.copy();m=z['motion'][0].copy()
            decoded=recover_from_ric(torch.from_numpy((f*std+mean)[None,None]),22).view(-1,22,3).numpy();np.testing.assert_allclose(decoded,m,atol=2e-5,rtol=0)
            metrics=motion_metrics(m,load_item(ex),mean,std)
            for k,v in metrics.items():
                if v is None:assert row['metrics'][k] is None
                else:np.testing.assert_allclose(row['metrics'][k],v,atol=1e-10,rtol=1e-10);scalar+=1
            features.append(f);group.append(dict(arm=arm,training_seed=SEED if arm!='mdm_text' else None,sampling_seed=SAMPLE,motion_id=mid,metrics=metrics))
        text,movement=co_embeddings(evaluator,vectorizer,plan['examples'],features,means,counter)
        with np.load(verify(plan['references']['paired']['embeddings'])) as z:
            indices=[z['ids'].tolist().index(ex['motion_id']) for ex in plan['examples']];np.testing.assert_allclose(text,z['text'][indices],atol=2e-5,rtol=0)
        augment_retrieval(group,text,movement,plan['retrieval_groups'])
        for row in group:
            row.pop('text_embedding');row.pop('motion_embedding');mid=row['motion_id'];page=read(OUT/'cases'/arm/(mid+'.json'));page['metrics']=row['metrics'];compact(OUT/'cases'/arm/(mid+'.json'),page)
        rows+=group;audits.append(dict(arm=arm,scalar_replays=scalar,decoder_atol_m=2e-5))
    effects=source_effects(rows,[(a,'paired') for a in ['mdm_text']+NEW],['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','matching_score','R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m','GT_contact_horizontal_speed_proxy_m_s'])
    result=dict(status='exploratory_single_seed_draw',sources=32,rows=rows,summary=summarize(rows),effects=effects,audits=audits,FID_computed=False,training_updates=0)
    write(OUT/'results.json',result);live=read(OUT/'live.json');live.update(summary=result['summary'],effects=effects);write(OUT/'live.json',live)
    write(DELIVERY/f'numeric-{len(audits)}-arms.json',dict(status='passed',sources=32,arms=len(audits),samples=len(rows),audits=audits,FID_computed=False,model_calls=0))
    print(json.dumps(dict(status='passed',arms=len(audits),samples=len(rows))),flush=True)

def worker():
    from run_publication_multimodality import load_architecture
    from run_publication_robustness import load_item
    from run_mdm_correction_worker import batch_inputs
    from itm.models.mdm_imu_control import make_text_imu_guidance_model
    from itm.models.mdm_sampling import sample_addressed_ddpm
    from publication_robustness import motion_metrics
    plan=read(PROTOCOL/'plan.json');ctx=read(RUN/'execution.json');assert ctx['plan']==artifact(PROTOCOL/'plan.json') and os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    for a in plan['expected_artifacts']:verify(a)
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    state=dict(status='running',phase='loading',samples=0,parity_samples=0,denoiser_calls=0,training_updates=0);started=time.monotonic()
    def check():
        if time.monotonic()>ctx['deadline']:raise TimeoutError('ControlNet research probe deadline')
        if torch.cuda.max_memory_allocated()>plan['budget']['memory_bytes']:raise MemoryError('ControlNet probe allocation cap')
    def publish():
        check();state.update(elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated());write(RUN/'worker_status.json',state)
        live=read(OUT/'live.json');live.update(status='running',progress=state,completed_samples=state['samples']);write(OUT/'live.json',live)
    try:
        mm=read(verify(plan['mdm_plan']));dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        model,diffusion,controlled,encoder,original,handles,backbone=load_architecture(mm,plan['model'],mean,std)
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        with np.load(verify(plan['text_cache'])) as z:text=dict(zip(z['ids'].tolist(),z['text'].copy()))
        def inputs(item,mid,arm):
            altered=dict(item,imu=item['imu'].copy(),motion=np.zeros((len(item['imu']),263),np.float32),sensor_mask=np.array([False]*4+[True,False]),text=next(r['text'] for r in dataset['records'] if r['motion_id']==mid))
            if arm=='mismatched':
                donor=next(e['donor'] for e in plan['examples'] if e['motion_id']==mid)
                with np.load(verify(donor['input'])) as z:altered['imu'][:,4]=z['imu'][:,4]
            _,y=batch_inputs([altered],[dict(text_present=True,imu_present=arm!='mdm_text')],'cuda:0');y['text_embed']=torch.from_numpy(text[mid])[None,None].cuda()
            with torch.no_grad():
                if arm=='branch_only':y['imu_control']=torch.zeros((1,len(item['imu']),512),device='cuda:0')
                else:y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
            y.pop('imu_reference');y.pop('imu');y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=2.5 if arm=='conditional_text_cfg' else 1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
            if arm=='branch_only':assert y['imu_condition_present'].item() and not torch.count_nonzero(y['imu_control'])
            return y
        def hook(*args):state['denoiser_calls']+=1
        model.register_forward_pre_hook(hook)
        state['phase']='historical_parity';publish();parities=[]
        for r in plan['parity']:
            with np.load(verify(r['input'])) as z:item={k:z[k].copy() for k in ['imu','reference','timestamps']}
            y=inputs(item,r['motion_id'],r['arm'])
            with torch.no_grad():f,_=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+r['motion_id']],sample_seed=SAMPLE,backbone_id=plan['common']['backbone']['sha256']);motion=backbone.decode_motion(f)
            with np.load(verify(r['source'])) as z:
                df=float(np.abs(f.cpu().numpy()-z['normalized_humanml263']).max());dm=float(np.abs(motion.cpu().numpy()-z['motion']).max())
                np.testing.assert_allclose(f.cpu().numpy(),z['normalized_humanml263'],atol=2e-5,rtol=0);np.testing.assert_allclose(motion.cpu().numpy(),z['motion'],atol=2e-5,rtol=0)
            parities.append(dict(arm=r['arm'],motion_id=r['motion_id'],feature_max_abs=df,motion_max_abs_m=dm));state['parity_samples']+=1;publish()
        write(DELIVERY/'parity.json',dict(status='passed',rows=parities))
        traces=[];run_branches=guided._run_branches
        def trace_run(x,t,branches):
            values=run_branches(x,t,branches)
            if int(t[0]) in plan['trace_steps']:
                u,txt,imu,ti=[v.detach().float() for v in values];a=txt-u;b=ti-txt;interaction=ti-txt-imu+u
                def rms(v):return float(v.square().mean().sqrt())
                cos=float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-12))
                traces.append(dict(timestep=int(t[0]),native_text_RMS=rms(a),conditional_IMU_RMS=rms(b),interaction_RMS=rms(interaction),text_IMU_cosine=cos))
            return values
        guided._run_branches=trace_run
        for arm in NEW:
            rows=[];state.update(phase='sampling',active_arm=arm);publish()
            for ex in plan['examples']:
                check();mid=ex['motion_id'];item=load_item(ex);y=inputs(item,mid,arm);traces.clear()
                with torch.no_grad():f,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],sample_seed=SAMPLE,backbone_id=plan['common']['backbone']['sha256']);m=backbone.decode_motion(f)[0].cpu().numpy()
                path=RUN/'predictions'/arm/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,normalized_humanml263=f.cpu().numpy(),motion=m[None],frame_mask=np.ones((1,len(m)),bool))
                metrics=motion_metrics(m,item,mean,std);row=dict(arm=arm,motion_id=mid,source=artifact(path),metrics=metrics,checkpoint=plan['model']['checkpoint'],training_seed=SEED,sampling_seed=SAMPLE,donor_id=ex['donor']['motion_id'] if arm=='mismatched' else None,control_feature_sha256=array_sha(y['imu_control']),joint_scale=y['joint_scale'],random_plan=random,branch_trace=list(traces))
                rows.append(row);compact(OUT/'cases'/arm/(mid+'.json'),dict(motion=m.tolist(),metrics=metrics,provenance=row));state['samples']+=1;publish()
            compact(OUT/'passes'/(arm+'.json'),dict(arm=arm,rows=rows));live=read(OUT/'live.json');live['completed_arms'].append(arm);write(OUT/'live.json',live)
            with (RUN/(arm+'-numeric.log')).open('x') as log:subprocess.run([sys.executable,str(Path(__file__).resolve()),'analyze'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
            with (RUN/(arm+'-browser.log')).open('x') as log:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_controlnet_research_probe_20261103_v2.cjs'),str(DELIVERY/('browser-'+arm)),'--arms',str(len(read(OUT/'live.json')['completed_arms']))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
        assert state['samples']==96 and state['parity_samples']==8 and state['denoiser_calls']==104000
        state.update(status='completed',phase='completed');publish()
    except BaseException as e:
        state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));write(RUN/'worker_status.json',state);raise

def execute():
    assert not RUN.exists();plan=read(PROTOCOL/'plan.json');RUN.mkdir();start=time.monotonic()
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized'] and shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
    def publish(status,**extra):write(RUN/'queue_status.json',dict(status=status,elapsed_seconds=time.monotonic()-start,**extra))
    publish('running')
    try:
        from itm_contended_gpu_preflight import preflight_gpu
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline=start+plan['budget']['absolute_seconds']))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            for name,action in [('initial-numeric','analyze'),('worker','worker')]:
                with (RUN/(name+'.log')).open('x') as log:
                    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),action],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(RUN/(name+'-process.json'),dict(pid=child.pid))
                    try:code=child.wait(timeout=max(1,start+plan['budget']['absolute_seconds']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0,name+' failed'
            write(OUT/'completion_delivery.json',dict(status='passed',results=artifact(OUT/'results.json'),numeric=artifact(DELIVERY/'numeric-5-arms.json'),browser=artifact(DELIVERY/'browser-conditional_text_cfg/browser_check.json'),exploratory_single_seed_draw=True,formal_test_admitted=False))
            live=read(OUT/'live.json');live.update(status='completed',progress=None);write(OUT/'live.json',live);publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure);live=read(OUT/'live.json');live.update(status='failed',failure=failure);write(OUT/'live.json',live);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker','analyze']);a=p.parse_args();globals()[a.action]()
