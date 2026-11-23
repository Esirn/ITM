#!/usr/bin/env python3
"""Five matched placement retrainings: probe gates, one-seed full development run."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha,encode_control
from itm.data.transpose_placement import CONFIGS,NAMES,PLACEMENT_VERSION,configured
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts,summarize,source_effects
from transpose_sites_metrics_20261104 import metrics_for

PROTOCOL=ROOT/'docs/itm_rework/protocol/transpose_sites_experiments_20261104_v1'
RUN=ROOT/'outputs/itm_rework/method/transpose_sites_experiments_authorized_20261104_v1'
OUT=ROOT/'outputs/itm_rework/analysis/transpose-sites-20261104-v1'
DATA=ROOT/'outputs/itm_rework/data/transpose_sites_inputs_20261104_v1/dataset.json'
OLD=ROOT/'docs/itm_rework/protocol/publication_controlnet_formal_20261015_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_controlnet_full_20261016_v1/plan.json'
NEW=[c for c in CONFIGS if c!='head'];SEED=20261012;DRAW=20261112


def prepare():
    assert not PROTOCOL.exists() and not RUN.exists() and not (OUT/'live.json').exists()
    assert read(OUT/'data_status.json')['status']=='completed'
    old,full,ds=map(read,[OLD,FULL,DATA]);assert ds['data_counts']==dict(train=1280,val=157) and ds['all_four_legacy_slots_bitwise_unchanged']
    PROTOCOL.mkdir(parents=True)
    headpass=ROOT/f'outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/controlnet-{SEED}-{DRAW}/artifacts/pass.json'
    mdmpass=ROOT/f'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1/MDM-0-{DRAW}/artifacts/pass.json'
    deps=old['expected_artifacts']+[artifact(p) for p in [Path(__file__),OLD,FULL,DATA,OUT/'data_audit.json',ROOT/'scripts/transpose_sites_metrics_20261104.py',
        ROOT/'scripts/build_transpose_sites_20261104.py',ROOT/'src/itm/data/transpose_placement.py',ROOT/'tests/test_transpose_placement_20261104.py',
        ROOT/'scripts/run_publication_controlnet.py',ROOT/'scripts/mdm_ric_only_runtime.py',ROOT/'src/itm/models/mdm_controlnet_baseline.py',
        ROOT/'src/itm/demo/static/transpose-sites-20261104.html',ROOT/'src/itm/demo/static/transpose-sites-20261104.js',ROOT/'scripts/check_transpose_sites_20261104.cjs',headpass,mdmpass]]
    deps += [r['input'] for r in ds['records']]+[ds['calibration']]
    refs={}
    for arm,path in [('head',headpass),('MDM',mdmpass)]:
        passed=read(path);deps += [passed['embeddings']]+[r['source'] for r in passed['rows']]
        refs[arm]=dict(pass_artifact=artifact(path),embeddings=passed['embeddings'],rows=[{k:r[k] for k in ['motion_id','source','metrics','checkpoint']} for r in passed['rows']])
    examples=[dict(e,input=next(r['input'] for r in ds['records'] if r['motion_id']==e['motion_id'])) for e in full['examples']]
    protected=read(ROOT/'docs/itm_rework/DISCUSSION_PROTOCOL_CHECK_20261012.json')['protected_material'];protected.update({a['path']:a['sha256'] for a in read(ROOT/'docs/itm_rework/protocol/head32_semantics_20261014_v2/audit.json')['artifacts'] if a['path'].startswith('paper/')})
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    schedule=[json.loads(line) for line in verify(old['seeds'][0]['schedule']).read_text().splitlines()]
    assert len(schedule)==128000
    plan=dict(version='transpose-sites-controlnet-development-v1',dataset=artifact(DATA),calibration=ds['calibration'],common=old['common'],semantic_assets=old['semantic_assets'],mdm_root=old['mdm_root'],
        preferred_gpu_uuid=old['preferred_gpu_uuid'],examples=examples,configs=CONFIGS,new_configs=NEW,training_seed=SEED,sampling_seed=DRAW,
        references=refs,expected_artifacts=deps,protected_hashes=protected,base_training=artifact(OLD),
        exposures=dict(nominal_sequences_per_config=128000,IMU_present_sequences_per_config=sum(r['imu_present'] for r in schedule),text_present_sequences_per_config=sum(r['text_present'] for r in schedule),active_exposures_per_slot={c:{str(s):sum(r['imu_present'] for r in schedule) for s in CONFIGS[c]} for c in NEW}),
        scope=['One prespecified training seed and one draw: development experiment, not complete3seed publication evidence.',
            'Head weights and157 predictions reused; five other configurations start from the same original initialization, never a head checkpoint or probe64.',
            'FrozenMDM/CLIP, absolute temporal encoder, copiedControlNet branch, fixedzero biases, diffusion denoising objective only.',
            'Same1280train/157val source groups,8000optimizer updates,128000 nominal exposures/config, same stochastic schedule and noise. No512test.',
            'Placement follows TransPose; ITM world-linear acceleration/smooth5/time bridge retained. No pelvis subtraction or hidden pelvis input in smaller configurations.',
            'Per-site conditional acceleration, fixed six-site mean, head/forearm/lowerleg/pelvis position proxies, fullbody semantics and quality. Independent orientation unavailable for263.',
            'Active-site failure has a configuration-dependent denominator; never replace the same fixed-site columns by it.',
            'Probe64 checks implementation; neither64 previews nor checkpoints choose designs, coefficients or the final8000 snapshot. Every completed checkpoint publishes4 previews and numeric checks.',
            'After each formal configuration, all157 sources get fullbodyMatching/R-precision/FID/Diversity and independent decoder/scalar/browser checks. No best sample.'],
        budget=dict(absolute_seconds=36000,per_training_worker_seconds=7200,per_sampling_worker_seconds=2700,maximum_memory_bytes=8*1024**3,minimum_free_bytes=15*1024**3,maximum_new_output_bytes=18*1024**3,training_updates_probe=64*5,training_updates_formal=8000*5,new_full_samples=785,new_training_previews=220,first_failure_stop=True,automatic_failure_retry=False))
    write(PROTOCOL/'plan.json',plan)
    for stage,updates in [('probe',64),('formal',8000)]:
        count=2 if stage=='probe' else 11
        for config in NEW:
            public=OUT/'training'/stage/config;public.mkdir(parents=True)
            pp=dict(old,stage=stage,seeds=old['seeds'][:1],dataset=plan['dataset'],control_config=dict(old['control_config'],reference_mode='none'),
                updates_per_arm=updates,epochs_per_arm=updates*16/1280,checkpoint_updates=[0,64] if stage=='probe' else list(range(0,8001,800)),checkpoint_interval=64 if stage=='probe' else 800,
                analysis_directory=str(public),placement_version=PLACEMENT_VERSION,sensor_config=config,sensor_slots=CONFIGS[config],
                previews=[dict(e,input=next(r['input'] for r in ds['records'] if r['motion_id']==e['motion_id'])) for e in old['previews']],
                counts_per_pair=dict(training_exposures=updates*16,validation_examples=count*1140,encoder_calls=updates*16+count*1140+(count-1)*4,mdm_training_calls=updates*16,mdm_validation_calls=count*1140,mdm_preview_calls=(count-1)*4000,caption_batches=23,caption_examples=1437,preview_samples=(count-1)*4,semantic_batches=count),
                queue_budget=dict(absolute_seconds=7200,per_pair_seconds=7200,memory_bytes=8*1024**3,first_failure_stop=True,automatic_failure_retry=False),
                input_artifacts=[r['input'] for r in ds['records']],expected_artifacts=deps,parent_plan=artifact(PROTOCOL/'plan.json'))
            write(PROTOCOL/stage/(config+'.json'),pp)
            write(public/'live.json',dict(status='prepared',stage=stage,sensor_config=config,slots=CONFIGS[config],points=[],progress=None,previews=pp['previews'],notes=plan['scope']))
    write(OUT/'live.json',dict(status='prepared',phase='prepared',plan=artifact(PROTOCOL/'plan.json'),configs=CONFIGS,examples=examples,completed_probes=[],completed_formal=[],completed_full=[],progress=None,summary=[],notes=plan['scope']))
    print(json.dumps(dict(status='prepared',configs=6,new_training_configs=5,formal_updates=40000,full_new_predictions=785)),flush=True)


def load_data(plan):
    ds=read(verify(plan['dataset']));data={}
    for r in ds['records']:
        with np.load(verify(r['input'])) as z:data[r['motion_id']]={k:z[k].copy() for k in ['motion','gt','imu','reference','timestamps','acceleration','orientation']}
        data[r['motion_id']]['text']=r['text']
    mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    return ds,data,mean,std


def train(stage,config):
    import run_publication_controlnet as worker
    from mdm_ric_only_runtime import load_ric_model
    from itm.models.mdm_controlnet_baseline import convert_loaded_model
    from run_mdm_correction_worker import batch_inputs
    planpath=PROTOCOL/stage/(config+'.json');pp=read(planpath)
    assert pp['sensor_config']==config and config in NEW and stage in ['probe','formal']
    # Reuse the audited training implementation. The wrapper explicitly changes
    # the six-bit mask on every train/validation/generation call and the loader.
    worker.batch_inputs=lambda items,rows,device:batch_inputs([configured(i,config) for i in items],rows,device)
    worker.load_controlnet_model=lambda package,state,device:convert_loaded_model(load_ric_model(package,state,device),state)
    def checkpoint(model,encoder,controlled,optimizer,plan,plan_path,seed,arm,update,output,frozen,guard):
        for n,p in model.named_parameters():
            if n in frozen:assert array_sha(p)==frozen[n],n
        for a in [controlled.input_projection,*controlled.adapters]:assert not a.bias.requires_grad and not torch.count_nonzero(a.bias)
        path=output/arm/f'checkpoint-{update:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
        payload=dict(checkpoint_schema='transpose-sites-controlnet-20261104-v1',placement_version=PLACEMENT_VERSION,sensor_config=config,sensor_slots=CONFIGS[config],
            control_config=plan['control_config'],imu_encoder=encoder.state_dict(),adapters=controlled.adapters.state_dict(),control_layers=controlled.control_layers.state_dict(),input_projection=controlled.input_projection.state_dict(),
            seed=seed,arm=arm,updates=update,sequence_exposures=update*16,plan=artifact(plan_path),dataset=plan['dataset'],imu_normalization=read(verify(plan['dataset']))['normalization'],frozen_parameters_verified=True,adapter_bias_frozen_zero=True)
        if update==plan['updates_per_arm']:payload['optimizer']=optimizer.state_dict()
        torch.save(payload,path.with_suffix('.pt.tmp'));os.replace(path.with_suffix('.pt.tmp'),path);guard.check();return artifact(path)
    worker.checkpoint=checkpoint
    worker.worker(planpath,RUN/'contexts'/(stage+'-'+config+'.json'),RUN/stage/config/'artifacts')


def decorate_point(plan,stage,config,point,ds,data,mean,std,calibration):
    from itm.data.humanml_torch import recover_from_ric_torch
    update=point['update'];pp=read(PROTOCOL/stage/(config+'.json'));directory=OUT/'training'/stage/config
    for ex in pp['previews']:
        mid=ex['motion_id'];source=RUN/stage/config/'artifacts/controlnet'/f'preview-{update:04d}'/(mid+'.npz')
        with np.load(source) as z:m=z['motion'][0];f=z['normalized_humanml263'][0,:,0].T
        decoded=recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy();np.testing.assert_allclose(m,decoded,atol=2e-5,rtol=0)
        metrics,curves,positions=metrics_for(m,data[mid],mean,std,calibration,config)
        path=directory/str(SEED)/'controlnet'/f'{update:04d}'/(mid+'.json');page=read(path)
        for k,v in page['metrics'].items():
            if k in metrics:
                if v is None:assert metrics[k] is None
                else:np.testing.assert_allclose(v,metrics[k],atol=1e-8,rtol=1e-8)
        page['metrics'].update(metrics);page.update(sensor_curves=curves,sensor_positions=positions.tolist(),sensor_config=config,sensor_slots=CONFIGS[config]);compact(path,page)
    write(RUN/'checks'/stage/config/f'point-{update:04d}.json',dict(status='passed',sources=4,update=update,decoder_and_scalar_replays=True,independent_orientation_scored=False))


def sample(config,parity=False):
    from mdm_ric_only_runtime import load_ric_model
    from itm.models.mdm_controlnet_baseline import convert_loaded_model
    from itm.models.mdm_imu_control import make_text_imu_guidance_model
    from itm.models.mdm_sampling import sample_addressed_ddpm
    from run_mdm_correction_worker import batch_inputs
    from evaluate_head_semantics import load_evaluator
    from run_publication_injection_full_v2 import co_embeddings
    from publication_head_full_metrics import retrieval_groups,retrieval_scores,fid_low_rank,metric_mean
    plan=read(PROTOCOL/'plan.json');ds,data,mean,std=load_data(plan);cal=read(verify(plan['calibration']));context=read(RUN/'execution.json')
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid'];torch.set_num_threads(2);torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    identity=plan['references']['head']['rows'][0]['checkpoint'] if config=='head' else artifact(RUN/'formal'/config/'artifacts/controlnet/checkpoint-8000.pt')
    state=torch.load(verify(identity),map_location='cpu',weights_only=True);assert state['updates']==8000 and state['adapter_bias_frozen_zero']
    if config!='head':assert state['sensor_config']==config and state['sensor_slots']==CONFIGS[config] and state['placement_version']==PLACEMENT_VERSION
    model,diffusion,control,encoder,original,handles,backbone=convert_loaded_model(load_ric_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0'),state)
    for p in model.parameters():p.requires_grad_(False)
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
    cache_ref=read(ROOT/'docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json')['text_cache']
    with np.load(verify(cache_ref)) as z:cache=dict(zip(z['ids'].tolist(),z['text']))
    progress=dict(phase='parity' if parity else 'sampling',config=config,samples=0,mdm_calls=0,semantic_batches=0)
    class Guard:
        state=progress
        def check(self):
            if time.monotonic()>context['deadline_monotonic']:raise TimeoutError('Placement queue deadline')
            if torch.cuda.max_memory_allocated()>plan['budget']['maximum_memory_bytes']:raise MemoryError('Placement GPU allocation cap')
        def before_denoise(self,case,step,examples):self.check();progress['mdm_calls']+=1;assert progress['mdm_calls']<=(2 if parity else 157)*1000
        def ensure_finite(self,value,stage):
            if isinstance(value,dict):
                for v in value.values():self.ensure_finite(v,stage)
            elif torch.is_tensor(value) and not torch.isfinite(value).all():raise FloatingPointError(stage)
    guard=Guard();examples=[e for e in plan['examples'] if not parity or e['motion_id'] in ['001539','012696']];rows=[];features=[]
    for ex in examples:
        mid=ex['motion_id'];item=data[mid];_,y=batch_inputs([configured(item,config,inference=True)],[dict(text_present=True,imu_present=True)],'cuda:0');y['text_embed']=torch.from_numpy(cache[mid])[None,None].cuda()
        with torch.no_grad():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
        y.pop('imu');y.pop('imu_reference');y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
        with torch.no_grad():f,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],sample_seed=DRAW,backbone_id=plan['common']['backbone']['sha256'],run_guard=guard);m=backbone.decode_motion(f)[0].cpu().numpy()
        if parity:
            old=next(r for r in plan['references']['head']['rows'] if r['motion_id']==mid)
            with np.load(verify(old['source'])) as z:np.testing.assert_allclose(f.cpu().numpy(),z['normalized_humanml263'],atol=2e-5,rtol=0);np.testing.assert_allclose(m,z['motion'][0],atol=2e-5,rtol=0)
            rows.append(dict(motion_id=mid,status='passed'));continue
        path=RUN/'predictions'/config/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,normalized_humanml263=f.cpu().numpy(),motion=m[None],frame_mask=np.ones((1,len(m)),bool))
        met,curves,positions=metrics_for(m,item,mean,std,cal,config);row=dict(arm=config,motion_id=mid,training_seed=SEED,sampling_seed=DRAW,checkpoint=identity,source=artifact(path),metrics=met,random_plan_id=random[0]['random_plan_id'])
        rp=RUN/'random_plans'/(random[0]['random_plan_id']+'.json')
        if not rp.exists():compact(rp,random[0])
        rows.append(row);features.append(f[0,:,0].T.cpu().numpy())
        compact(OUT/'cases'/config/(mid+'.json'),dict(motion=m.tolist(),metrics=met,sensor_curves=curves,sensor_positions=positions.tolist(),sensor_config=config,sensor_slots=CONFIGS[config],provenance=row))
        progress['samples']=len(rows);live=read(OUT/'live.json');live['progress']=progress;write(OUT/'live.json',live);print(config,mid,len(rows),'/157',flush=True)
    if parity:assert len(rows)==2;write(RUN/'checks/head_input_parity.json',dict(status='passed',rows=rows));return
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'));means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard)
    with np.load(verify(plan['references']['head']['embeddings'])) as z:assert z['ids'].tolist()==[e['motion_id'] for e in examples];gt=z['GT'];np.testing.assert_allclose(text,z['text'],atol=2e-5,rtol=0)
    matching,ranks=retrieval_scores(text,embedding,retrieval_groups(157))
    for i,r in enumerate(rows):
        r['metrics'].update(matching_score=float(matching[i]),retrieval_rank_32candidate=int(ranks[i]),**{f'R_precision_top{k}_32candidate':float(ranks[i]<=k) for k in [1,2,3]})
        path=OUT/'cases'/config/(r['motion_id']+'.json');p=read(path);p['metrics']=r['metrics'];compact(path,p)
    ep=RUN/'embeddings'/(config+'.npz');ep.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(ep,text=text,generated=embedding,GT=gt,ids=np.array([e['motion_id'] for e in examples]))
    rng=np.random.RandomState(20261104);a,b=rng.choice(157,150,replace=False),rng.choice(157,150,replace=False)
    compact(OUT/'passes'/(config+'.json'),dict(arm=config,rows=rows,metrics=metric_mean([r['metrics'] for r in rows]),FID_fullbody=fid_low_rank(gt,embedding),Diversity_fixed_pairs=float(np.linalg.norm(embedding[a]-embedding[b],axis=-1).mean()),embeddings=artifact(ep),sources=157,training_seed=SEED,sampling_seed=DRAW))


def references(plan,ds,data,mean,std,cal):
    from itm.data.humanml_torch import recover_from_ric_torch
    from publication_head_full_metrics import fid_low_rank
    for arm,ref in plan['references'].items():
        rows=[]
        for r in ref['rows']:
            mid=r['motion_id'];item=data[mid]
            with np.load(verify(r['source'])) as z:m=z['motion'][0];f=z['normalized_humanml263'][0,:,0].T
            np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),m,atol=2e-5,rtol=0)
            met,curves,positions=metrics_for(m,item,mean,std,cal,'head')
            for k,v in met.items():
                if k in r['metrics']:
                    if v is None:assert r['metrics'][k] is None
                    else:np.testing.assert_allclose(v,r['metrics'][k],atol=1e-8,rtol=1e-8)
            met.update({k:v for k,v in r['metrics'].items() if k.startswith(('matching','retrieval','R_precision'))})
            row=dict(arm=arm,motion_id=mid,training_seed=SEED if arm=='head' else None,sampling_seed=DRAW,source=r['source'],metrics=met,reused=True);rows.append(row)
            compact(OUT/'cases'/arm/(mid+'.json'),dict(motion=m.tolist(),metrics=met,sensor_curves=curves,sensor_positions=positions.tolist(),sensor_config=arm,sensor_slots=CONFIGS['head'] if arm=='head' else [],provenance=row))
        with np.load(verify(ref['embeddings'])) as z:fid=fid_low_rank(z['GT'],z['generated']);rng=np.random.RandomState(20261104);a,b=rng.choice(157,150,False),rng.choice(157,150,False);div=float(np.linalg.norm(z['generated'][a]-z['generated'][b],axis=-1).mean())
        compact(OUT/'passes'/(arm+'.json'),dict(arm=arm,rows=rows,FID_fullbody=fid,Diversity_fixed_pairs=div,embeddings=ref['embeddings'],sources=157,reused=True))
    write(RUN/'checks/reference_replays.json',dict(status='passed',decoder_replays=314,all_old_physical_scalars_replayed=True,head_input_slots_bitwise_unchanged=True))
    publish_summary(plan)


def publish_summary(plan):
    passes=[read(p) for p in sorted((OUT/'passes').glob('*.json'))];groups=summarize([r for p in passes for r in p['rows']])
    for g in groups:
        p=next(p for p in passes if p['arm']==g['arm']);g['FID_fullbody']=p['FID_fullbody'];g['Diversity_fixed_pairs']=p['Diversity_fixed_pairs'];g['slots']=CONFIGS.get(g['arm'],[])
    live=read(OUT/'live.json');live['summary']=groups;write(OUT/'live.json',live)
    result=dict(status=live['status'],summary=groups,scope=plan['scope'],training_seed=SEED,sampling_seed=DRAW)
    # Source intervals cover sources only, not the absent extra training seeds.
    result['effects']=source_effects([r for p in passes for r in p['rows']],[(p['arm'],'head') for p in passes if p['arm'] not in ['head','MDM']],['head_acceleration_RMSE_m_s2','left_forearm_acceleration_RMSE_m_s2','right_forearm_acceleration_RMSE_m_s2','left_lower_leg_acceleration_RMSE_m_s2','right_lower_leg_acceleration_RMSE_m_s2','pelvis_acceleration_RMSE_m_s2','matching_score','jerk_absolute_m_s3'])
    compact(OUT/'results.json',result)


def verify_full(config):
    from itm.data.humanml_torch import recover_from_ric_torch
    from publication_head_full_metrics import retrieval_groups,retrieval_scores,fid_low_rank
    plan=read(PROTOCOL/'plan.json');ds,data,mean,std=load_data(plan);cal=read(verify(plan['calibration']));p=read(OUT/'passes'/(config+'.json'));checks=0
    with np.load(verify(p['embeddings'])) as z:matching,ranks=retrieval_scores(z['text'],z['generated'],retrieval_groups(157));fid=fid_low_rank(z['GT'],z['generated'])
    np.testing.assert_allclose(fid,p['FID_fullbody'],atol=1e-8,rtol=0)
    for i,r in enumerate(p['rows']):
        with np.load(verify(r['source'])) as z:m=z['motion'][0];f=z['normalized_humanml263'][0,:,0].T
        np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),m,atol=2e-5,rtol=0)
        met,*_=metrics_for(m,data[r['motion_id']],mean,std,cal,config)
        for k,v in met.items():
            if v is None:assert r['metrics'][k] is None
            else:np.testing.assert_allclose(v,r['metrics'][k],atol=1e-8,rtol=1e-8);checks+=1
        np.testing.assert_allclose(matching[i],r['metrics']['matching_score'],atol=1e-8,rtol=0);assert ranks[i]==r['metrics']['retrieval_rank_32candidate']
    assert len(p['rows'])==157;write(RUN/'checks'/('full-'+config+'.json'),dict(status='passed',sources=157,scalar_replays=checks,decoder_replays=157,semantics_and_FID_reaggregated=True))


def execute():
    assert not RUN.exists();RUN.mkdir(parents=True);plan=read(PROTOCOL/'plan.json');start=time.monotonic();deadline=start+plan['budget']['absolute_seconds']
    from itm_contended_gpu_preflight import preflight_gpu
    torch.set_num_threads(2);ds,data,mean,std=load_data(plan);cal=read(verify(plan['calibration']));root_script=str(Path(__file__).resolve());checker=str(ROOT/'scripts/check_transpose_sites_20261104.cjs');node='/home/a200/miniconda3/bin/node'
    def status(phase,**extra):
        live=read(OUT/'live.json');live.update(status='running',phase=phase,**extra);write(OUT/'live.json',live);write(RUN/'queue_status.json',dict(status='running',phase=phase,elapsed_seconds=time.monotonic()-start,**extra))
    def protect():
        for path,sha in plan['protected_hashes'].items():assert artifact(ROOT/path)['sha256']==sha,path
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    def command(name,args,limit=7200,callback=None):
        assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
        total=sum(p.stat().st_size for d in [RUN,OUT] for p in d.rglob('*') if p.is_file());assert total<plan['budget']['maximum_new_output_bytes']
        timeout=min(deadline,time.monotonic()+limit)
        with (RUN/(name+'.log')).open('x') as log:
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);write(RUN/(name+'-process.json'),dict(pid=child.pid,command=args))
            try:
                while child.poll() is None:
                    if time.monotonic()>=timeout:raise TimeoutError(name+' deadline')
                    if callback:callback()
                    time.sleep(1)
                if child.returncode:raise RuntimeError(name+' failed; '+str(RUN/(name+'.log')))
                if callback:callback()
            except BaseException:
                if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
                raise
    try:
        for a in plan['expected_artifacts']:verify(a)
        protect()
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline_monotonic=deadline,started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),pid=os.getpid()))
            status('reference_metrics');references(plan,ds,data,mean,std,cal)
            status('data_frontend');command('data-browser',[node,checker,str(RUN/'checks/browser-data'),'--mode','input'],600)
            status('head_input_parity');command('head-input-parity',[sys.executable,root_script,'sample','--config','head','--parity'],600)
            for stage in ['probe','formal']:
                if stage=='formal':assert len(read(OUT/'live.json')['completed_probes'])==5
                for config in NEW:
                    status(stage+'_training',active_config=config)
                    write(RUN/'contexts'/(stage+'-'+config+'.json'),dict(plan=artifact(PROTOCOL/stage/(config+'.json')),seed=SEED,gpu_uuid=plan['preferred_gpu_uuid'],deadline_monotonic=min(deadline,time.monotonic()+7200),status_path=str(RUN/stage/config/'worker_status.json'),baseline_required=False))
                    seen=set()
                    def preview_checks():
                        live=read(OUT/'training'/stage/config/'live.json')
                        for point in live['points']:
                            update=point['update']
                            if not update or update in seen:continue
                            decorate_point(plan,stage,config,point,ds,data,mean,std,cal)
                            command(stage+'-'+config+f'-preview-{update:04d}',[node,checker,str(RUN/'checks'/('browser-'+stage+'-'+config+f'-{update:04d}')),'--mode',stage,'--config',config,'--update',str(update)],600)
                            seen.add(update)
                    command(stage+'-'+config,[sys.executable,root_script,'train','--stage',stage,'--config',config],7200,preview_checks)
                    assert len(seen)==(1 if stage=='probe' else 10)
                    live=read(OUT/'live.json');live['completed_'+stage].append(config);write(OUT/'live.json',live);protect()
                    if stage=='formal':
                        status('full_sampling',active_config=config);command('full-'+config,[sys.executable,root_script,'sample','--config',config],2700)
                        command('full-'+config+'-numeric',[sys.executable,root_script,'verify_full','--config',config],600)
                        command('full-'+config+'-browser',[node,checker,str(RUN/'checks'/('browser-full-'+config)),'--mode','full','--config',config],600)
                        live=read(OUT/'live.json');live['completed_full'].append(config);live['progress']=None;write(OUT/'live.json',live);publish_summary(plan)
            protect();live=read(OUT/'live.json');live.update(status='completed',phase='completed',progress=None);write(OUT/'live.json',live);publish_summary(plan)
            write(OUT/'completion_delivery.json',dict(status='completed',new_formal_configs=5,training_seeds=1,sampling_draws=1,new_full_predictions=785,probe_updates=320,formal_updates=40000,protected_files=len(plan['protected_hashes']),elapsed_seconds=time.monotonic()-start))
            write(RUN/'queue_status.json',dict(status='completed',elapsed_seconds=time.monotonic()-start))
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/'live.json',live);write(RUN/'queue_status.json',dict(status='failed',failure=failure,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','train','sample','verify_full']);p.add_argument('--stage',choices=['probe','formal']);p.add_argument('--config',choices=list(CONFIGS));p.add_argument('--parity',action='store_true');a=p.parse_args()
    if a.action=='train':train(a.stage,a.config)
    elif a.action=='sample':sample(a.config,a.parity)
    elif a.action=='verify_full':verify_full(a.config)
    else:globals()[a.action]()
