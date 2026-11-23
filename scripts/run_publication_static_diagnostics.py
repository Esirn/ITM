#!/usr/bin/env python3
"""Bounded static-valid / missing / orientation / velocity-ambiguity diagnostics."""
import argparse,csv,fcntl,itertools,os,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha,encode_control
from itm.models.mdm_imu_control import MDMIMUControlConfig,make_imu_control_encoder,make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from run_expanded_canonical_training import write
from run_mdm_correction_worker import batch_inputs
from mdm_ric_only_runtime import load_ric_model
from run_publication_injection_full_v2 import FullGuard,co_embeddings
from evaluate_head_semantics import load_evaluator
from itm_contended_gpu_preflight import preflight_gpu
from publication_multimodality_metrics import bootstrap_means
from publication_static_diagnostic_metrics import VARIANTS,signal,motion_metrics,uniform_translation,displacement

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_static_diagnostics_20261020_v1'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-static-diagnostics-20261020-v1'
RUN=ROOT/'outputs/itm_rework/method/publication_static_diagnostics_authorized_20261020_v1'
SEEDS=[20261012,20261013,20261014];SAMPLES=[20261112,20261113,20261114];ARMS=['MDM','absolute','delta']
ORIGINAL=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json'


def load_item(r):
    with np.load(verify(r['input'])) as z:result={k:z[k].copy() for k in ['imu','reference','gt','timestamps','acceleration','orientation']}
    result['text']=r['caption'];return result


def control_probe(encoder,weights,item,variant,mode,device):
    _,y=batch_inputs([signal(item,variant)],[dict(text_present=True,imu_present=variant!='missing')],device)
    if mode=='none':y.pop('imu_reference')
    with torch.inference_mode():
        control,present=encode_control(encoder,y,mode=mode)
        residual=torch.stack([torch.nn.functional.linear(control,w,None) for w in weights])
    stats=dict(condition_present=float(present.item()),encoded_control_RMS=float(control.double().square().mean().sqrt()),
        projected_control_RMS=float(residual.double().square().mean().sqrt()),projected_control_max_abs=float(residual.abs().max()))
    if variant=='missing' or (mode=='static_delta' and variant=='physical_static'):assert stats['projected_control_max_abs']==0
    if variant=='physical_static' and mode=='none':assert stats['projected_control_RMS']>0 and stats['condition_present']==1
    return y,control,present,stats


def prepare():
    if PROTOCOL.exists() or ANALYSIS.exists() or RUN.exists():raise FileExistsError('Fresh identity required')
    old=read(ORIGINAL);edit=read(ROOT/'docs/itm_rework/protocol/publication_text_edits_20261020_v1/plan.json')
    low={r['motion_id'] for r in edit['examples']}
    orient=sorted([r for r in old['examples'] if r['motion_id'] not in low],key=lambda r:(-r['orientation_RMS_from_initial_deg'],r['motion_id']))[:4]
    examples=[dict(r,diagnostic_group='low_head_standing' if r['motion_id'] in low else 'orientation_excursion') for r in old['examples'] if r['motion_id'] in low|{r['motion_id'] for r in orient}]
    assert len(examples)==len({r['source_group_id'] for r in examples})==12
    dependencies=[artifact(ORIGINAL),artifact(ROOT/'docs/itm_rework/protocol/publication_text_edits_20261020_v1/plan.json')]
    dependencies += list(old['semantic_assets'].values())+[old['dataset']]
    dependencies += [artifact(ROOT/'scripts'/f) for f in ['run_publication_static_diagnostics.py','publication_static_diagnostic_metrics.py','mdm_ric_only_runtime.py',
        'run_publication_injection_full_v2.py','run_mdm_correction_worker.py','check_publication_static_diagnostics_frontend.cjs']]
    dependencies += [artifact(ROOT/f) for f in ['tests/test_publication_static_diagnostic.py','src/itm/models/mdm_imu_control.py','src/itm/models/mdm_sampling.py',
        'src/itm/demo/static/static-diagnostic-review.html','src/itm/demo/static/static-diagnostic-review.js','src/itm/demo/static/review-geometry.js']]
    dependencies += [artifact(ROOT/'docs/itm_rework/protocol/ACTIVE_HEAD_METHOD_20261015.json')]
    for a in dependencies:verify(a)
    models=[];references={}
    for job in old['jobs']:
        path=ROOT/'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1'/job['id']/'artifacts/pass.json'
        p=read(path);selected=[r for r in p['rows'] if r['motion_id'] in {r['motion_id'] for r in examples}];assert len(selected)==12
        references[job['id']]=dict(result=artifact(path),rows=selected)
        if job['arm']!='MDM' and job['sampling_seed']==SAMPLES[0]:models.append({k:job[k] for k in ['arm','training_seed','checkpoint']})
    models.sort(key=lambda m:(ARMS.index(m['arm']),m['training_seed']))
    jobs=[dict(m,sampling_seed=s,id=f'{m["arm"]}-{m["training_seed"]}-{s}',
        observed_parity=m['training_seed']==SEEDS[0] and s==SAMPLES[0]) for s in SAMPLES for m in models]
    PROTOCOL.mkdir(parents=True);ANALYSIS.mkdir(parents=True)
    # Audited signal interventions and analytic velocity ambiguity, not data rebuilding.
    input_audit=[]
    for r in examples:
        item=load_item(r);mid=r['motion_id'];gt=read(Path(old['analysis_directory'])/'GT'/(mid+'.json'))
        moved,proof=uniform_translation(item['gt'],item['timestamps'])
        write(ANALYSIS/'GT'/(mid+'.json'),dict(gt,translated_reference=moved.tolist(),velocity_ambiguity=proof,diagnostic_group=r['diagnostic_group']))
        for v in VARIANTS:
            s=signal(item,v);R=s['imu'][:,4,3:].reshape(-1,3,3).astype(np.float64)
            assert np.max(np.abs(R@R.transpose(0,2,1)-np.eye(3)))<1e-5
            assert np.max(np.abs(np.linalg.det(R)-1))<1e-5
            a=np.zeros_like(item['acceleration'][:,4]) if v in ['physical_static','zero_acc_orientation'] else item['acceleration'][:,4]
            relative=R@R[0].T
            sine=np.linalg.norm(np.stack([relative[:,2,1]-relative[:,1,2],relative[:,0,2]-relative[:,2,0],relative[:,1,0]-relative[:,0,1]],axis=-1),axis=-1)/2
            theta=np.rad2deg(np.arctan2(sine,np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1)))
            write(ANALYSIS/'signals'/v/(mid+'.json'),dict(head_acceleration=a.tolist(),orientation_angle_deg=theta.tolist(),valid=v!='missing',
                normalized_head_IMU_sha256=array_sha(s['imu'][:,4]),sensor_mask=s['sensor_mask'].tolist(),timestamps=item['timestamps'].tolist()))
        np.testing.assert_array_equal(signal(item,'physical_static')['imu'],item['reference'])
        np.testing.assert_array_equal(signal(item,'zero_acc_orientation')['imu'][:,:,3:],item['imu'][:,:,3:])
        input_audit.append(dict(motion_id=mid,input=r['input'],zero_acceleration_uses_train_normalized_reference=True,velocity_ambiguity=proof))
    write(PROTOCOL/'signal_audit.json',dict(status='passed',sources=input_audit,new_dataset_cache=False))
    # CPU-only neural diagnostics establish what is gated; they do not certify motion accuracy.
    torch.set_num_threads(2);probes=[]
    for m in models:
        state=torch.load(verify(m['checkpoint']),map_location='cpu',weights_only=True);mode='none' if m['arm']=='absolute' else 'static_delta'
        assert state['updates']==8000 and state['checkpoint_schema']=='publication-head-control-v1' and state['control_config']['reference_mode']==mode
        encoder=make_imu_control_encoder(MDMIMUControlConfig(**state['control_config']));encoder.load_state_dict(state['imu_encoder']);encoder.eval()
        weights=[state['adapters'][f'{i}.weight'] for i in range(8)]
        assert all(torch.count_nonzero(state['adapters'][f'{i}.bias']).item()==0 for i in range(8))
        for r in examples:
            for v in VARIANTS:
                _,_,_,stats=control_probe(encoder,weights,load_item(r),v,mode,'cpu')
                probes.append(dict(arm=m['arm'],training_seed=m['training_seed'],motion_id=r['motion_id'],variant=v,**stats))
        del state,encoder,weights
    assert len(probes)==288
    write(PROTOCOL/'control_probes.json',dict(status='passed',rows=probes,CPU_encoder_forwards=432,MDM_calls=0,
        interpretation='Projected neural residual magnitude has no physical units; it is not a head-control error or proof of semantic success.'))
    plan=dict(version='publication-static-diagnostics-20261020-v1',dataset=old['dataset'],common=old['common'],semantic_assets=old['semantic_assets'],mdm_root=old['mdm_root'],
        examples=examples,models=models,jobs=jobs,references=references,sampling=old['sampling'],training_seeds=SEEDS,sampling_seeds=SAMPLES,
        analysis_directory=str(ANALYSIS),preferred_gpu_uuid=old['preferred_gpu_uuid'],expected_artifacts=dependencies+[artifact(PROTOCOL/'signal_audit.json'),artifact(PROTOCOL/'control_probes.json')],
        selection=dict(low_head_sources='All8 previously frozen standing low-head sources, no output-based selection',orientation_sources='Largest4 orientationRMS among remaining frozen157val, descending thenID',
            complete_pool=157,generated_metrics_used=False,representative_population=False),
        budget=dict(samples=432,jobs=18,samples_per_job=24,missing_parity_replays=18,observed_parity_replays=2,total_generated=452,mdm_calls=452000,
            absolute_seconds=10800,per_job_seconds=600,memory_bytes=8*1024**3,training_updates=0,first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['Twelve selected development val sources:8 low-head standing arm motions,4 largest orientation excursions; not a population benchmark or formaltest.',
            'Absolute encoding remains primary; reference-delta is retained candidate/mechanism diagnostic, not a reopened adoption decision.',
            'Valid zero-linear-acceleration+fixed initial orientation is distinct from missing IMU. Physical zero is train-normalized, never a zero rotation matrix.',
            'Zero-acceleration with original time-varying orientation is a signal intervention at the head sensor origin; original full-body GT is not its unique answer.',
            'Counterfactual signals have no full-body or position/velocity GT. Head speed/spread, response, jerk, floor and Matching are descriptors, not stationary-control errors.',
            'Same text, timestamps, source-addressed noise,1000DDPM and guidance. Original/MDM outputs reused; missing equivalence checks and original parity are counted separately.',
            'Zero static-delta residual follows equality to its reference; valid static presence remains true. Neural residual norm is not a physical control metric.',
            'Constant world-velocity translation leaves ideal linear acceleration and global orientation unchanged. Two displayed references share exactly the same supplied IMU and the same generated result, not two sampling trials.',
            'No synthetic-signal FID/R-precision/MPJPE, no cropped evaluator. Matching uses common full-body evaluator and original caption; it does not certify compatibility or human semantic success.',
            'Joint/head and floor quantities are proxies; no true sensor-mount recovery, real-device calibration, subject-disjoint or pretraining-unseen claim.',
            '3 training seeds and3 sampling repeats retained, no best-of selection. Human review pending, paper and active method unchanged.'])
    write(PROTOCOL/'plan.json',plan)
    write(ANALYSIS/'live.json',dict(title='步骤20 · 有效静态IMU、缺失与匀速不可观测性',status='prepared',plan=artifact(PROTOCOL/'plan.json'),examples=examples,
        training_seeds=SEEDS,sampling_seeds=SAMPLES,summary={},completed_samples=0,total_samples=432,progress=None,notes=plan['scientific_limits']))
    probe={(r['arm'],r['training_seed'],r['motion_id'],r['variant']):r for r in probes}
    # Context rows are explicit reuse; their multiplicity is never treated as independent data.
    for jid,ref in references.items():
        job=next(j for j in old['jobs'] if j['id']==jid)
        for v in VARIANTS if job['arm']=='MDM' else ['observed','missing']:
            mdm={r['motion_id']:r for r in references[f'MDM-0-{job["sampling_seed"]}']['rows']}
            rows=[]
            for original in ref['rows']:
                mid=original['motion_id'];base=mdm[mid] if v=='missing' else original
                with np.load(verify(base['source'])) as z:motion=z['motion'][0]
                stats=probe.get((job['arm'],job['training_seed'],mid,v),dict(condition_present=0.,encoded_control_RMS=0.,projected_control_RMS=0.,projected_control_max_abs=0.))
                row=dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,variant=v,source=base['source'],random_plans=base['random_plans'],
                    metrics=dict(motion_metrics(motion),matching_score=base['metrics']['matching_score']),control=stats,reused=True,
                    reuse_rule='Zero adapters residual with absent condition, verified by every-job exact historical MDM parity' if v=='missing' else 'Frozen historical output')
                rows.append(row);write(ANALYSIS/'cases'/jid/v/(mid+'.json'),dict(row,motion=motion.tolist()))
            write(ANALYSIS/'passes'/(jid+'--'+v+'.json'),dict(**job,variant=v,rows=rows,reused=True))
    summarize(plan)
    print(dict(status='prepared',sources=12,new=432,parity=20,jobs=18,CPU_probes=288,plan=artifact(PROTOCOL/'plan.json')),flush=True)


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
        job=context['job'];torch.manual_seed(job['training_seed']);np.random.seed(job['sampling_seed']);mode='none' if job['arm']=='absolute' else 'static_delta'
        dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        state=torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)
        model,diffusion,controlled,encoder,original,handles,backbone=load_ric_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0')
        assert state['updates']==8000 and state['checkpoint_schema']=='publication-head-control-v1' and state['control_config']['reference_mode']==mode
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        weights=[a.weight for a in controlled.adapters];assert len(weights)==8 and all(torch.count_nonzero(a.bias).item()==0 for a in controlled.adapters)
        del state;model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward)
        output.mkdir(parents=True,exist_ok=False);examples=plan['examples'];wanted={r['motion_id'] for r in examples};cache={}
        ordered=sorted(dataset['records'],key=lambda r:r['motion_id'])
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                rr=ordered[start:start+64];values=model.encode_text([r['text'] for r in rr]);guard.ensure_finite(values,'CLIP')
                guard.state['caption_batches']+=1;guard.state['caption_examples']+=len(rr)
                for i,r in enumerate(rr):
                    if r['motion_id'] in wanted:cache[r['motion_id']]=values[:,i:i+1].clone()
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        rows=[];features=[];evaluation=[];parity=[];static_parity=[]
        refs={r['motion_id']:r for r in plan['references'][job['id']]['rows']}
        mdm={r['motion_id']:r for r in plan['references'][f'MDM-0-{job["sampling_seed"]}']['rows']}
        for ri,r in enumerate(examples):
            mid=r['motion_id'];item=load_item(r)
            for v in VARIANTS:
                y,control,present,stats=control_probe(encoder,weights,item,v,mode,'cuda:0')
                generated_needed=v in ['physical_static','zero_acc_orientation'] or ri==0 and (v=='missing' or v=='observed' and job['observed_parity'])
                if not generated_needed:continue
                if mode=='none':assert 'imu_reference' not in y
                else:y.pop('imu_reference')
                y.update(text_embed=cache[mid],imu_control=control,imu_condition_present=present,imu_control_mode=mode,
                    text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
                generated,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                    sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
                joints=backbone.decode_motion(generated);guard.ensure_finite(joints,'decoded');motion=joints[0].cpu().numpy();guard.state['decodes']+=1
                if v in ['observed','missing']:
                    ref=refs[mid] if v=='observed' else mdm[mid]
                    with np.load(verify(ref['source'])) as z:
                        ef=float(np.max(np.abs(generated.cpu().numpy().astype(np.float64)-z['normalized_humanml263'])));em=float(np.max(np.abs(joints.cpu().numpy().astype(np.float64)-z['motion'])))
                    assert ef<=2e-5 and em<=2e-5 and random[0]['random_plan_id']==ref['random_plans'][0]['random_plan_id']
                    parity.append(dict(variant=v,motion_id=mid,feature_max_abs=ef,joint_max_abs_m=em,reference=ref['source']));continue
                if mode=='static_delta' and v=='physical_static':
                    with np.load(verify(mdm[mid]['source'])) as z:ef=float(np.max(np.abs(generated.cpu().numpy().astype(np.float64)-z['normalized_humanml263'])))
                    assert ef<=2e-5;static_parity.append(dict(motion_id=mid,MDM_feature_max_abs=ef))
                path=output/(mid+'-'+v+'.npz');np.savez_compressed(path,normalized_humanml263=generated.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool))
                row=dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,variant=v,source=artifact(path),
                    input=r['input'],checkpoint=job['checkpoint'],random_plans=random,text_embedding_sha256=array_sha(cache[mid]),control_sha256=array_sha(control),control=stats,
                    metrics=motion_metrics(motion),reused=False)
                rows.append(row);features.append(generated[0,:,0].T.cpu().numpy());evaluation.append(r)
                write(ANALYSIS/'cases'/job['id']/v/(mid+'.json'),dict(row,motion=motion.tolist()))
                guard.state['samples']+=1;guard.state['phase']='sampling';guard.state['active_case']=mid+'--'+v;guard.publish()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'));means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
        text,embedding=co_embeddings(evaluator,vectorizer,evaluation,features,means,guard)
        for i,row in enumerate(rows):
            row['metrics']['matching_score']=float(np.linalg.norm(text[i].astype(np.float64)-embedding[i].astype(np.float64)))
            row['text_embedding']=text[i].tolist();row['motion_embedding']=embedding[i].tolist()
            page=ANALYSIS/'cases'/job['id']/row['variant']/(row['motion_id']+'.json');value=read(page);value.update(row);write(page,value)
        assert len(rows)==24 and guard.state['samples']==24 and guard.state['decodes']==context['sample_cap']
        assert guard.state['mdm_calls']==context['sample_cap']*1000 and guard.state['encoder_calls']==(48 if mode=='none' else 96)
        assert guard.state['caption_batches']==23 and guard.state['caption_examples']==1437 and guard.state['semantic_batches']==1 and model.rot2xyz.calls==0
        result=dict(**job,rows=rows,parity=parity,static_MDM_parity=static_parity,SMPL_calls=0)
        write(output/'pass.json',result)
        for v in ['physical_static','zero_acc_orientation']:write(ANALYSIS/'passes'/(job['id']+'--'+v+'.json'),dict(result,variant=v,rows=[r for r in rows if r['variant']==v]))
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
            for key in selected[0]['metrics']:
                seeds=[np.mean([r['metrics'][key] for r in selected if r['training_seed']==s]) for s in sorted({r['training_seed'] for r in selected},key=lambda x:x or 0)]
                source=[np.mean([r['metrics'][key] for r in selected if r['motion_id']==mid]) for mid in sorted({r['motion_id'] for r in selected})]
                values[key]=dict(mean=float(np.mean(seeds)),training_seed_std=float(np.std(seeds,ddof=1)) if len(seeds)>1 else None,
                    source_bootstrap95CI=bootstrap_means(source,seed=20261020) if final else None)
            summary[arm][v]=dict(metrics=values,samples=len(selected),sources=len({r['motion_id'] for r in selected}),training_seeds=len({r['training_seed'] for r in selected}))
    write(ANALYSIS/'summary.json',dict(status='completed' if final else 'partial',summary=summary,context_rows=len(rows),scientific_limits=plan['scientific_limits']))
    live=read(ANALYSIS/'live.json');live.update(summary=summary,completed_rows=len(rows));write(ANALYSIS/'live.json',live)
    with (ANALYSIS/'per_sample.csv').open('w') as f:
        keys=sorted(rows[0]['metrics']);w=csv.DictWriter(f,fieldnames=['arm','training_seed','sampling_seed','motion_id','variant','reused']+keys);w.writeheader()
        for r in rows:w.writerow({**{k:r[k] for k in ['arm','training_seed','sampling_seed','motion_id','variant','reused']},**r['metrics']})


def audit(planpath):
    plan=read(planpath);rows=[r for f in sorted((ANALYSIS/'passes').glob('*.json')) for r in read(f)['rows']];assert len(rows)==1008
    scalars=0;noise={};pairs=[]
    for r in rows:
        with np.load(verify(r['source'])) as z:motion=z['motion'][0];assert z['frame_mask'].all()
        values=motion_metrics(motion)
        if not r['reused']:values['matching_score']=float(np.linalg.norm(np.array(r['text_embedding'])-r['motion_embedding']))
        for k,v in values.items():assert np.isclose(v,r['metrics'][k],atol=1e-10,rtol=1e-10);scalars+=1
        page=read(ANALYSIS/'cases'/f'{r["arm"]}-{r["training_seed"] or 0}-{r["sampling_seed"]}'/r['variant']/(r['motion_id']+'.json'))
        np.testing.assert_array_equal(page['motion'],motion.astype(np.float64));assert page['metrics']==r['metrics']
        key=(r['motion_id'],r['sampling_seed']);fingerprint=r['random_plans'][0]['random_plan_id']
        if key in noise:assert noise[key]==fingerprint
        noise[key]=fingerprint
    for job in plan['jobs']:
        for mid in [r['motion_id'] for r in plan['examples']]:
            motions={}
            for v in VARIANTS:
                page=read(ANALYSIS/'cases'/job['id']/v/(mid+'.json'));motions[v]=page['motion']
            for a,b in [('physical_static','missing'),('zero_acc_orientation','physical_static'),('observed','physical_static')]:
                pairs.append(dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,pair=a+'--'+b,**displacement(motions[a],motions[b])))
    states=[read(RUN/j['id']/'worker_status.json') for j in plan['jobs']]
    assert sum(s['samples'] for s in states)==432 and sum(s['mdm_calls'] for s in states)==452000 and len(noise)==36
    results=[read(RUN/j['id']/'artifacts/pass.json') for j in plan['jobs']]
    parity=[r for p in results for r in p['parity']];assert len(parity)==20
    static=[r for p in results for r in p['static_MDM_parity']];assert len(static)==108
    effects={}
    for arm in ['absolute','delta']:
        for pair in ['physical_static--missing','zero_acc_orientation--physical_static','observed--physical_static']:
            selected=[r for r in pairs if r['arm']==arm and r['pair']==pair];effects[arm+'/'+pair]={}
            for key in ['head_relative_response_RMS_m','unobserved_relative_response_RMS_m','head_world_response_RMS_m']:
                source=[np.mean([r[key] for r in selected if r['motion_id']==x['motion_id']]) for x in plan['examples']]
                effects[arm+'/'+pair][key]=dict(mean=float(np.mean(source)),source_bootstrap95CI=bootstrap_means(source,seed=20261020))
    summarize(plan,True);write(ANALYSIS/'responses.json',dict(rows=pairs,effects=effects))
    write(ANALYSIS/'audit.json',dict(status='passed',plan=artifact(planpath),new_samples=432,parity_generations=20,context_rows=1008,
        scalar_replays=scalars,source_noise_groups=36,historical_parity=parity,static_delta_MDM_parity=static,training_updates=0,formal_test=False,active_method_changed=False))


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
                target=RUN/job['id'];target.mkdir();context=dict(plan=artifact(planpath),job=job,gpu_uuid=plan['preferred_gpu_uuid'],sample_cap=25+int(job['observed_parity']),
                    previous_samples=len(completed)*24,status_path=str(target/'worker_status.json'),deadline_monotonic=min(deadline,time.monotonic()+600))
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
                    out=ROOT/'outputs/itm_rework/protocol/publication_static_diagnostics_first_20261020_v1';out.mkdir(parents=True)
                    first=read(target/'artifacts/pass.json');checks=0
                    for r in first['rows']:
                        with np.load(verify(r['source'])) as z:metrics=motion_metrics(z['motion'][0])
                        for k,v in metrics.items():assert np.isclose(v,r['metrics'][k],atol=1e-10,rtol=1e-10);checks+=1
                    with (out/'browser.log').open('x') as f:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_static_diagnostics_frontend.cjs'),str(out/'browser')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
                    write(ANALYSIS/'first_delivery.json',dict(status='passed',job=job['id'],new_samples=24,scalar_replays=checks,browser=artifact(out/'browser/browser_check.json')))
                write(RUN/'queue_status.json',dict(status='running',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
            audit(planpath);out=ROOT/'outputs/itm_rework/protocol/publication_static_diagnostics_delivery_20261020_v1';out.mkdir(parents=True)
            with (out/'browser.log').open('x') as f:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_static_diagnostics_frontend.cjs'),str(out/'browser'),'--completed'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
            write(ANALYSIS/'completion_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'audit.json'),browser=artifact(out/'browser/browser_check.json')))
            live=read(ANALYSIS/'live.json');live.update(status='completed',progress=None);write(ANALYSIS/'live.json',live)
            write(RUN/'queue_status.json',dict(status='completed',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(RUN/'queue_status.json',dict(status='failed',failure=failure,completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
        live=read(ANALYSIS/'live.json');live.update(status='failed',failure=failure);write(ANALYSIS/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker','audit']);p.add_argument('--plan',type=Path,default=PROTOCOL/'plan.json');p.add_argument('--context',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='execute':execute(a.plan.resolve())
    elif a.action=='audit':audit(a.plan.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
