#!/usr/bin/env python3
"""Publication MotionLab Text-only/Text+IMU: private snapshot, fresh training, no GT hints."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from itm.models.publication_motionlab import make_adapter,flow_timestep,addressed_seed,convert_features,sample
from publication_motionlab_text_cache import load_text_cache
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from analyze_head_condition_contribution import quality_proxy
from run_expanded_canonical_training import write
from itm_contended_gpu_preflight import preflight_gpu

OFFICIAL=Path('/home/a200/mount/a40/relatedworks/MotionLab')
VENDOR=ROOT/'outputs/itm_rework/vendor/motionlab_20261017_v1'
OLD=ROOT/'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_frozen_copy_full_20261016_v1/plan.json'
RF_PYTHON='/home/a200/miniconda3/envs/rfmotion/bin/python'


def snapshot():
    receipt=VENDOR/'snapshot.json'
    if receipt.exists():return artifact(receipt)
    if VENDOR.exists():raise FileExistsError(VENDOR)
    VENDOR.mkdir(parents=True);files=[]
    for directory in ['rfmotion','configs']:
        for source in sorted((OFFICIAL/directory).rglob('*')):
            if source.is_file() and source.suffix in ('.py','.yaml','.json'):
                target=VENDOR/source.relative_to(OFFICIAL);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                files.append(dict(original=artifact(source),copy=artifact(target)))
    for name in ['Mean.npy','Std.npy','mean_motion.npy','std_motion.npy']:
        source=OFFICIAL/'datasets/all'/name;target=VENDOR/'datasets/all'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        files.append(dict(original=artifact(source),copy=artifact(target)))
    (VENDOR/'checkpoints').symlink_to(OFFICIAL/'checkpoints',target_is_directory=True)
    ref=(OFFICIAL/'.git/HEAD').read_text().strip();commit=(OFFICIAL/'.git'/ref[5:]).read_text().strip()
    assert commit=='98cc88c8e31e43be9f94c2d1edf4c21e4715c683'
    write(receipt,dict(commit=commit,files=files,external_assets_symlink=str(OFFICIAL/'checkpoints'),source_edited=False,
        newer_local_checkout_not_used='/home/a200/0relatedworks/MotionLab',scope='Matching original release-code snapshot; historical adapters and test scores not reused.'))
    return artifact(receipt)


def prepare(output,stage):
    public=ROOT/f'outputs/itm_rework/analysis/publication-motionlab-{stage}-20261017-v3'
    if output.exists() or public.exists():raise FileExistsError('Fresh protocol identity required')
    old,full=read(OLD),read(FULL);vendor=snapshot();snap=read(verify(vendor));seeds=old['seeds'][:1] if stage=='probe' else old['seeds']
    checkpoint=artifact(OFFICIAL/'checkpoints/motionflow/motionflow.ckpt')
    clip=OFFICIAL/'checkpoints/clip-vit-large-patch14'
    clip_assets=[artifact(clip/name) for name in ['config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt','special_tokens_map.json','model.safetensors','pytorch_model.bin']]
    probe=ROOT/'outputs/itm_rework/analysis/publication-motionlab-probe-20261017-v3/completion_delivery.json'
    if stage=='formal':assert read(probe)['status']=='passed'
    files=[Path(__file__),ROOT/'scripts/publication_motionlab_runtime_v2.py',ROOT/'src/itm/models/publication_motionlab.py',ROOT/'tests/test_publication_motionlab.py',
        ROOT/'scripts/observe_publication_motionlab_v3.py',ROOT/'scripts/check_publication_motionlab_frontend_v3.cjs',ROOT/'scripts/run_motionlab_pipeline_v3.py',
        ROOT/'src/itm/demo/static/motionlab-v3-review.html',ROOT/'src/itm/demo/static/motionlab-v3-review.js',ROOT/'scripts/sample_motionlab_text.py',ROOT/'scripts/publication_motionlab_text_cache.py',ROOT/'tests/test_publication_motionlab_text_cache.py']
    expected=old['expected_artifacts']+[artifact(p) for p in files]+[vendor,checkpoint]+clip_assets+[p['copy'] for p in snap['files']]
    for a in expected+old['input_artifacts']:verify(a)
    output.mkdir(parents=True);public.mkdir(parents=True);initial=[];torch.set_num_threads(2)
    for row in seeds:
        torch.manual_seed(row['seed']);adapter=make_adapter();state=torch.load(verify(row['initial']),map_location='cpu',weights_only=True)
        adapter.encoder.load_state_dict(state['imu_encoder']);path=output/f'initial-{row["seed"]}.pt';torch.save(adapter.state_dict(),path)
        initial.append(dict(seed=row['seed'],initial=artifact(path),schedule=row['schedule'],trainable_parameters=sum(p.numel() for p in adapter.parameters() if p.requires_grad)))
    validation=read(verify(old['validation']));assert len(validation)==1140
    plan=dict(version='publication-motionlab-v1',stage=stage,seeds=initial,dataset=old['dataset'],examples=full['examples'],
        updates=64 if stage=='probe' else 8000,checkpoint_interval=64 if stage=='probe' else 800,
        checkpoints=[0,64] if stage=='probe' else list(range(0,8001,800)),preview_ids=['001539','002137','014437','012696'],
        snapshot=vendor,runtime_root=str(VENDOR),checkpoint=checkpoint,rfmotion_python=RF_PYTHON,validation=old['validation'],
        semantic_assets=full['semantic_assets'],mdm_root=full['mdm_root'],retrieval=full['retrieval'],diversity=full['diversity'],
        sampling_seeds=[20261112,20261113,20261114],sampling=dict(scheduler_steps=201,nonzero_steps=200,text_scale=5.75,imu_scale=1.,joint_scale=1.,strict_FP32=True),
        source_identity='Release snapshot98cc88 matching original2025checkpoint; not the newer8b2f7b checkout. Native512D learned IMU tokens, no GT hint.',
        objective='Native flow-matching velocity MSE, equal complete-clip weighting,16 true-length clips accumulated per optimizer update. No pose/velocity/contrastive auxiliary losses.',
        optimizer=dict(lr=5e-5,betas=[.9,.999],eps=1e-8,weight_decay=.01),gradient_clip=1.,
        random_contract='Same prior source order, IMU initialization, modality dropout and exposure addresses; new MotionLab0..1000 flow times and native noise, not shared diffusion space with MDM.',
        presence_contract='Only missing IMU disables control. Missing path uses native uncond/text instructions and no hint tokens. Valid zero/static input is retained. Zero initialized valid tokens are not assumed equal to native Text-only.',
        preferred_gpu_uuid=old['preferred_gpu_uuid'],analysis_directory=str(public),expected_artifacts=expected,input_artifacts=old['input_artifacts'],
        budget=dict(absolute_seconds=1800 if stage=='probe' else 43200,per_seed_seconds=1800 if stage=='probe' else 14400,memory_bytes=12*1024**3,
            updates=(64 if stage=='probe' else 8000)*len(seeds),head_exposures=(64 if stage=='probe' else 8000)*16*len(seeds),
            first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['New1280train/157val protocol, fresh adapters; historical MotionLab results are excluded.',
            'Modern backbone pair uses native77-token CLIP, flow201-point scheduler and shared5.75 text CFG. MDM uses another prior/tokenizer/sampler; comparisons are not isolated architecture ablations.',
            'IMUtrain-only normalization retained; native motion normalization is frozen pretrained backbone data, never refit on val.',
            'No GT trajectories or poses enter conditional model inputs. Head/floor/contact measures are joint proxies, not sensor-mount closure.',
            'Missing IMU is distinct from valid static observations; valid zero-token task instructions can differ from native text at initialization.',
            'Probe64 updates/four-source diagnostics do not support population FID, retrieval, equivalence, or winner claims.',
            'Final8000 checkpoints, three training seeds/three sampling repeats; developmentval, not formaltest or held-out-subject evidence.'])
    if stage=='formal':
        plan['probe_delivery']=artifact(probe)
        plan['text_cache']=read(ROOT/'outputs/itm_rework/method/publication_motionlab_probe_authorized_20261017_v3/20261012/worker_status.json')['text_cache']
    else:
        plan['text_cache']=artifact(ROOT/'outputs/itm_rework/method/publication_motionlab_probe_authorized_20261017_v2/20261012/artifacts/text_cache.npz')
    scope=ROOT/'outputs/itm_rework/analysis/publication-motionlab-probe-20261017-v2/native_text_scope.json'
    plan['reused_native_text_scope']=artifact(scope)
    plan['reused_native_cache_interface']=artifact(ROOT/'outputs/itm_rework/method/publication_motionlab_probe_authorized_20261017_v2/20261012/artifacts/interface.json')
    plan['cache_repair']='v2 stopped before training/sampling; cache arrays are materialized once without changing feature values. Reuse native CLIP encoding only, never a prior adapter.'
    plan['expected_artifacts'] += [plan['text_cache'],plan['reused_native_text_scope'],plan['reused_native_cache_interface']]
    shutil.copyfile(scope,public/'native_text_scope.json')
    for r in full['examples']:write(public/'GT'/(r['motion_id']+'.json'),read(Path(full['analysis_directory'])/'GT'/(r['motion_id']+'.json')))
    write(output/'plan.json',plan)
    write(public/'live.json',dict(title='步骤14 · MotionLab Text-only／Text＋IMU'+(' · 独立实现核验' if stage=='probe' else ' · 三种子同来源实验'),
        stage=stage,status='prepared',plan=artifact(output/'plan.json'),examples=full['examples'],training_seeds=[s['seed'] for s in seeds],sampling_seeds=plan['sampling_seeds'],
        training_points=[],passes=[],summary={},progress=None,total_samples=0 if stage=='probe' else 1884,completed_samples=0,notes=plan['scientific_limits']))
    print(dict(stage=stage,seeds=len(seeds),updates=plan['updates'],snapshot_files=len(snap['files']),checkpoint=checkpoint),flush=True)


class Guard:
    def __init__(self,plan,ctx):
        self.plan,self.ctx=plan,ctx;self.start=time.monotonic();self.state=dict(status='running',phase='loading',seed=ctx['seed'],updates=0,
            training_exposures=0,validation_examples=0,preview_samples=0,final_samples=0,flow_training_calls=0,sampling_denoiser_calls=0,peak_allocated_bytes=0)
        self.publish()
    def check(self):
        if time.monotonic()>self.ctx['deadline']:raise TimeoutError('MotionLab worker deadline')
        if torch.cuda.is_initialized():
            peak=torch.cuda.max_memory_allocated();self.state['peak_allocated_bytes']=max(peak,self.state['peak_allocated_bytes'])
            if peak>self.plan['budget']['memory_bytes']:raise MemoryError('MotionLab memory cap')
    def publish(self):
        self.check();self.state['elapsed_seconds']=time.monotonic()-self.start;write(self.ctx['status_path'],self.state)
        p=Path(self.plan['analysis_directory'])/'live.json';live=read(p);live['progress']=self.state;write(p,live)


def worker(plan_path,ctx_path,output):
    from publication_motionlab_runtime_v2 import load_backbone,parameter_digest
    plan,ctx=read(plan_path),read(ctx_path);guard=Guard(plan,ctx)
    try:
        assert ctx['plan']==artifact(plan_path) and os.environ.get('CUDA_VISIBLE_DEVICES')==ctx['gpu_uuid']
        for a in plan['expected_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        model,dm=load_backbone(plan);base_digest=parameter_digest(model);public=Path(plan['analysis_directory'])
        dataset=read(verify(plan['dataset']));records={r['motion_id']:r for r in dataset['records']};data={}
        mdm_mean,mdm_std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        native_mean,native_std=dm.mean.numpy(),dm.std.numpy();max_error=0.
        for mid,r in records.items():
            with np.load(verify(r['input'])) as z:item={k:z[k].copy() for k in ('motion','gt','imu','timestamps')}
            item['native']=convert_features(item['motion'],mdm_mean,mdm_std,native_mean,native_std)
            with torch.no_grad():decoded=dm.feats2joints(torch.from_numpy(item['native']))
            max_error=max(max_error,float(np.abs(decoded.numpy()-item['gt']).max()));data[mid]=item;guard.check()
        if max_error>2e-5:raise ValueError('Native normalization/coordinate roundtrip failed')
        output.mkdir(parents=True,exist_ok=False);write(output/'interface.json',dict(sources=len(data),native_normalization_roundtrip_max_abs_m=max_error,
            base_parameter_sha256=base_digest,base_parameters=sum(p.numel() for p in model.parameters()),native_control_dim=512,official_loading_report=model._publication_loading_report))
        cache_path=verify(plan['text_cache']) if plan.get('text_cache') else None
        if cache_path is None:
            ids=sorted(records);pooled=[];hidden=[];scope=[];guard.state['phase']='native_text_cache';guard.publish()
            with torch.no_grad():
                for start in range(0,len(ids),64):
                    mids=ids[start:start+64];captions=[records[mid]['text'] for mid in mids];values=model.text_encoder(captions)
                    pooled.append(values[0].cpu().numpy());hidden.append(values[1].cpu().numpy())
                    raw=model.text_encoder.tokenizer(captions,truncation=False).input_ids
                    scope += [dict(motion_id=mid,native_tokens=len(tokens),truncated=len(tokens)>77) for mid,tokens in zip(mids,raw)]
                empty_tuple=model.text_encoder([''])
            cache_path=output/'text_cache.npz';np.savez_compressed(cache_path,ids=np.array(ids),pooled=np.concatenate(pooled),hidden=np.concatenate(hidden),empty_pooled=empty_tuple[0].cpu().numpy(),empty_hidden=empty_tuple[1].cpu().numpy())
            write(public/'native_text_scope.json',scope)
        guard.state['phase']='materialize_text_cache';guard.publish()
        cache,empty_arrays=load_text_cache(cache_path,sorted(records))
        empty=tuple(torch.from_numpy(value).to('cuda:0') for value in empty_arrays)
        def text(mid,present=True):return tuple(torch.from_numpy(v).to('cuda:0') for v in cache[mid]) if present else empty
        # Independent native text API comparison, plus missing NaN-control equivalence.
        if plan['stage']=='probe':
            guard.state['phase']='native_sampling_parity';guard.publish()
            from sample_motionlab_text import sample_batch
            mid=plan['preview_ids'][0];n=len(data[mid]['imu']);seed=addressed_seed(plan['checkpoint']['sha256'],20261112,mid)
            with torch.no_grad():
                native,calls=sample(model,text(mid),empty,n,seed)
                missing,other_calls=sample(model,text(mid),empty,n,seed,torch.full((1,n,512),float('nan'),device='cuda:0'),False)
                assert torch.equal(native,missing)
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(seed);reference,_=sample_batch(model,dm,[records[mid]['text']],[n],'cuda:0')
            error=float(np.abs(native.cpu().numpy()-reference).max())
            if error>1e-4:raise ValueError('Native text API parity failed: '+str(error))
            write(output/'native_parity.json',dict(status='passed',motion_id=mid,native_text_API_feature_max_abs=error,
                missing_NaN_control_feature_max_abs=0.,extra_sampling_denoiser_calls=600,extra_samples=3,IMU_off_is_not_valid_zero_control=True))
        seed_plan=next(s for s in plan['seeds'] if s['seed']==ctx['seed']);adapter=make_adapter().to('cuda:0')
        adapter.load_state_dict(torch.load(verify(seed_plan['initial']),map_location='cpu'));adapter.output.bias.requires_grad_(False)
        optimizer=torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad],**dict(plan['optimizer'],betas=tuple(plan['optimizer']['betas'])))
        schedule=[json.loads(line) for line in verify(seed_plan['schedule']).read_text().splitlines()];assert len(schedule)==128000
        def tokens(mid,present=True):
            item=data[mid];n=len(item['imu']);imu=torch.from_numpy(item['imu'][None]).to('cuda:0');s=torch.tensor([[False]*4+[True,False]],device='cuda:0')
            valid=torch.ones((1,n),dtype=torch.bool,device='cuda:0');times=torch.from_numpy(item['timestamps'][None]).to('cuda:0')
            return adapter(imu,s,valid,times,torch.tensor([present],device='cuda:0'))[0]
        def loss_for(row,train):
            mid=row['motion_id'];item=data[mid];n=len(item['imu']);target=torch.from_numpy(item['native'][None]).to('cuda:0')
            timestep=flow_timestep(ctx['seed'],row['exposure']) if train else row['timestep']
            noise=torch.randn(target.shape,device='cuda:0',generator=torch.Generator(device='cuda:0').manual_seed(row['noise_seed']))
            t=torch.tensor([timestep],device='cuda:0');noisy=model.noise_scheduler.scale_noise(sample=target,noise=noise,timestep=t)
            text_present=row.get('text_present',True) if train else True;imu_present=row.get('imu_present',True) if train else True
            instruction='text_hint' if imu_present and text_present else 'hint' if imu_present else 'text' if text_present else 'uncond'
            args=dict(instructions=model.instructions[instruction],hidden_states=noisy,timestep=t,text=text(mid,text_present),text_lengths=[77 if text_present else 0],target_lengths=[n],target_lengths_z=[n],return_dict=False)
            if imu_present:args.update(hint=tokens(mid),hint_lengths=torch.ones((1,n),device='cuda:0',dtype=torch.bool))
            prediction=model.denoiser(**args)[0];value=(prediction-(noise-target)).square().mean()
            guard.state['flow_training_calls']+=int(train)
            return value,timestep
        validation=read(verify(plan['validation']))
        def validate():
            rows=[];adapter.eval()
            with torch.no_grad():
                for row in validation:
                    loss,_=loss_for(row,False);rows.append(dict(motion_id=row['motion_id'],split=row['split'],timestep=row['timestep'],loss=float(loss)));guard.state['validation_examples']+=1;guard.check()
            return dict(rows=rows,**{split:float(np.mean([r['loss'] for r in rows if r['split']==split])) for split in ('train','val')})
        def predict(mid,arm,sampling_seed,update,checkpoint,scope):
            if scope=='preview' and arm=='motionlab_text':
                reference_public=ROOT/'outputs/itm_rework/analysis/publication-motionlab-probe-20261017-v3' if plan['stage']=='formal' else public
                reference=reference_public/'previews'/str(plan['seeds'][0]['seed'])/'0'/arm/(mid+'.json')
                if reference.exists() and (plan['stage']=='formal' or update!=0):
                    page=read(reference);row=dict(page['provenance'],reused_text_preview=True)
                    assert row['checkpoint']==plan['checkpoint']
                    directory=Path('previews')/str(ctx['seed'])/str(update)/arm
                    write(public/directory/(mid+'.json'),dict(page,provenance=row,metrics=row['metrics']))
                    path=output/'preview'/str(update)/f'{arm}-{sampling_seed}'/(mid+'.json');write(path,row)
                    guard.state['preview_samples']+=1;guard.state['reused_text_previews']=guard.state.get('reused_text_previews',0)+1;guard.publish()
                    return row,directory
            adapter.eval();n=len(data[mid]['imu']);seed=addressed_seed(plan['checkpoint']['sha256'],sampling_seed,mid);start=time.monotonic()
            with torch.no_grad():
                features,calls=sample(model,text(mid),empty,n,seed,tokens(mid) if arm=='motionlab_imu' else None,present=arm=='motionlab_imu')
                joints=dm.feats2joints(features)
            native=features[0].cpu().numpy();motion=joints[0].cpu().numpy();guard.state['sampling_denoiser_calls']+=calls
            if calls!=200 or not np.isfinite(motion).all():raise ValueError('MotionLab sampling contract')
            converted=convert_features(native,native_mean,native_std,mdm_mean,mdm_std);item=data[mid]
            metrics=evaluate_motion(motion,item['gt'],'head');metrics.update(evaluate_sensor_relative(motion,item['gt'],'head'))
            metrics={k:v for k,v in metrics.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
            metrics.update(quality_proxy(motion,np.rint((item['motion']*mdm_std+mdm_mean)[:,-4:]).astype(bool)))
            directory=Path('cases')/f'{arm}-{ctx["seed"] if arm=="motionlab_imu" else 0}-{sampling_seed}' if scope=='final' else Path('previews')/str(ctx['seed'])/str(update)/arm
            path=output/scope/str(update)/f'{arm}-{sampling_seed}'/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,native_motionlab263=native,normalized_humanml263=converted.T[None,:,None],motion=motion[None],frame_mask=np.ones((1,n),bool))
            row=dict(motion_id=mid,arm=arm,training_seed=ctx['seed'] if arm=='motionlab_imu' else None,sampling_seed=sampling_seed,updates=update,
                source=artifact(path),input=records[mid]['input'],checkpoint=checkpoint if arm=='motionlab_imu' else plan['checkpoint'],
                native_noise_seed=seed,native_noise_group=f'motionlab-{sampling_seed}-{mid}',metrics=metrics,sampling_seconds=time.monotonic()-start)
            write(path.with_suffix('.json'),row);write(public/directory/(mid+'.json'),dict(motion_id=mid,motion=motion.tolist(),metrics=metrics,provenance=row))
            guard.state['final_samples' if scope=='final' else 'preview_samples']+=1;guard.publish();return row,directory
        log=(output/'updates.jsonl').open('x')
        for update in plan['checkpoints']:
            if update:
                guard.state['phase']='training';guard.publish();adapter.train()
                for offset in range((update-plan['checkpoint_interval'])*16,update*16,16):
                    group=schedule[offset:offset+16];optimizer.zero_grad(set_to_none=True);values=[];timesteps=[]
                    for row in group:
                        if records[row['motion_id']]['split']!='train':raise ValueError('Train source required')
                        with torch.random.fork_rng(devices=[0]):
                            torch.manual_seed(row['encoder_seed']);loss,t=loss_for(row,True)
                        if not torch.isfinite(loss):raise FloatingPointError('Flow loss')
                        if loss.requires_grad:(loss/16).backward()
                        values.append(float(loss.detach()));timesteps.append(t);guard.state['training_exposures']+=1;guard.check()
                    norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
                    if not torch.isfinite(norm):raise FloatingPointError('IMU adapter gradient')
                    optimizer.step();guard.state['updates']+=1
                    log.write(json.dumps(dict(update=offset//16+1,ids=[r['motion_id'] for r in group],flow_times=timesteps,loss=float(np.mean(values)),gradient_norm=float(norm)))+'\n')
                    if guard.state['updates']%25==0:log.flush();guard.publish();print(ctx['seed'],guard.state['updates'],flush=True)
            path=output/'checkpoints'/f'{update:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
            payload=dict(schema='publication-motionlab-v1',adapter=adapter.state_dict(),updates=update,seed=ctx['seed'],plan=artifact(plan_path),base=plan['checkpoint'])
            if update==plan['updates']:payload['optimizer']=optimizer.state_dict()
            torch.save(payload,path);checkpoint=artifact(path);guard.state['phase']='fixed_validation';guard.publish();result=validate();write(output/'validation'/f'{update:04d}.json',result)
            for mid in plan['preview_ids']:
                for arm in ['motionlab_text','motionlab_imu']:predict(mid,arm,20261112,update,checkpoint,'preview')
            live=read(public/'live.json');live['training_points'].append(dict(seed=ctx['seed'],update=update,validation=dict(train=result['train'],val=result['val'])));write(public/'live.json',live);guard.publish()
        log.close()
        if plan['stage']=='formal':
            guard.state['phase']='full_sampling';guard.publish()
            for sample_seed in plan['sampling_seeds']:
                for arm in (['motionlab_text','motionlab_imu'] if ctx['seed']==plan['seeds'][0]['seed'] else ['motionlab_imu']):
                    rows=[]
                    for r in plan['examples']:
                        row,directory=predict(r['motion_id'],arm,sample_seed,plan['updates'],checkpoint,'final');rows.append(row)
                    result=dict(id=f'{arm}-{ctx["seed"] if arm=="motionlab_imu" else 0}-{sample_seed}',arm=arm,training_seed=ctx['seed'] if arm=='motionlab_imu' else None,sampling_seed=sample_seed,rows=rows,case_directory=str(directory))
                    write(output/'passes'/(result['id']+'.json'),result)
                    live=read(public/'live.json');live['passes'].append({k:v for k,v in result.items() if k!='rows'});live['completed_samples']+=157;write(public/'live.json',live)
        assert parameter_digest(model)==base_digest and not torch.count_nonzero(adapter.output.bias)
        assert guard.state['updates']==plan['updates'] and guard.state['training_exposures']==plan['updates']*16
        guard.state.update(status='completed',phase='completed',frozen_base_verified=True,text_cache=artifact(cache_path));guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)))
        write(ctx['status_path'],guard.state);raise


def execute(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    for a in plan['expected_artifacts']:verify(a)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    run.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];done=[];uuid=plan['preferred_gpu_uuid'];public=Path(plan['analysis_directory'])
    def status(name,**extra):write(run/'queue_status.json',dict(status=name,plan=artifact(plan_path),completed_seeds=done,elapsed_seconds=time.monotonic()-start,budget=plan['budget'],**extra))
    status('running');live=read(public/'live.json');live['status']='running';write(public/'live.json',live)
    try:
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for s in plan['seeds']:
                directory=run/str(s['seed']);directory.mkdir();limit=min(deadline,time.monotonic()+plan['budget']['per_seed_seconds'])
                ctx=dict(plan=artifact(plan_path),seed=s['seed'],gpu_uuid=uuid,deadline=limit,status_path=str(directory/'worker_status.json'));write(directory/'execution.json',ctx)
                def check():
                    if time.monotonic()>limit:raise TimeoutError('MotionLab parent deadline')
                preflight_gpu(uuid,evidence_dir=directory/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
                command=[plan['rfmotion_python'],str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--context',str(directory/'execution.json'),'--output',str(directory/'artifacts')]
                with (directory/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    try:code=child.wait(timeout=max(1,limit-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                state=read(directory/'worker_status.json')
                if code or state['status']!='completed':raise RuntimeError('MotionLab worker failed: '+str(state.get('failure',code)))
                done.append(dict(seed=s['seed'],status=artifact(directory/'worker_status.json')));status('running')
            status('completed');live=read(public/'live.json');live['status']='completed';write(public/'live.json',live)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));status('failed',failure=failure)
        live=read(public/'live.json');live.update(status='failed',failure=failure);write(public/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--stage',choices=['probe','formal'],required=True);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('execute');q.add_argument('--plan',type=Path,required=True);q.add_argument('--run',type=Path,required=True)
    q=sub.add_parser('worker')
    for key in ('plan','context','output'):q.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output.resolve(),a.stage)
    elif a.action=='execute':execute(a.plan.resolve(),a.run.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
