#!/usr/bin/env python3
"""Fixed-weight, same-device warm inference measurement; no model selection."""
import argparse,fcntl,gc,json,os,shutil,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha,encode_control
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_resources_20261103_v1'
RUN=ROOT/'outputs/itm_rework/method/publication_resources_authorized_20261103_v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-resources-20261103-v1'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_resources_20261103_v1'
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json'
DIRECT=ROOT/'docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json'
POSE=ROOT/'docs/itm_rework/protocol/publication_test_imuposer_20261102_v1/plan.json'
ML=ROOT/'docs/itm_rework/protocol/publication_test_motionlab_20261102_v2/plan.json'
ARMS=['absolute','controlnet','frozen_copy','simple_text_imu','simple_imu_only','imuposer','motionlab_text','motionlab_imu']
SEED=20261012;SAMPLE=20261112

def aggregate(records):
    assert len(records)==5 and [r['repeat'] for r in records]==list(range(5))
    result={}
    for key in ['wall_seconds','cuda_event_seconds','peak_allocated_bytes','peak_reserved_bytes','incremental_peak_allocated_bytes']:
        a=np.array([r[key] for r in records],dtype=np.float64)
        assert np.isfinite(a).all() and (a>=0).all()
        result[key]=dict(mean=float(a.mean()),median=float(np.median(a)),std=float(a.std(ddof=1)),minimum=float(a.min()),maximum=float(a.max()))
    return result

def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT,DELIVERY])
    full,mm,direct,pose,ml=[read(p) for p in [FULL,MM,DIRECT,POSE,ML]]
    examples=[dict(min(full['examples'],key=lambda r:(abs(r['frames']-n),r['motion_id'])),target_frames=n) for n in [64,128,196]]
    assert [r['frames'] for r in examples]==[64,132,196]
    models=[]
    for arm in ARMS[:3]:
        m=next(m for m in mm['models'] if m['arm']==arm and m['training_seed']==SEED)
        old=read(ROOT/'docs/itm_rework/protocol'/__import__('run_publication_multimodality').HISTORY[arm][0]/'plan.json')
        job=next(j for j in old['jobs'] if j['arm']==arm and j['training_seed']==SEED and j['sampling_seed']==SAMPLE)
        hist=__import__('run_publication_multimodality').HISTORY[arm]
        passed=read(ROOT/'outputs/itm_rework/method'/hist[1]/job['id']/'artifacts/pass.json')
        refs={r['motion_id']:r['source'] for r in passed['rows'] if r['motion_id'] in {e['motion_id'] for e in examples}}
        models.append(dict(**m,family='mdm',references=refs,python=sys.executable))
    for arm in ARMS[3:5]:
        old=ROOT/'outputs/itm_rework/method/publication_direct_formal_authorized_20261016_v1'/str(SEED)/'artifacts'
        models.append(dict(arm=arm,family='direct',training_seed=SEED,checkpoint=artifact(old/'checkpoints'/arm/'8000.pt'),python=sys.executable,
            references={e['motion_id']:artifact(old/'final'/arm/'8000'/(e['motion_id']+'.npz')) for e in examples}))
    pm=next(m for m in pose['models'] if m['training_seed']==SEED)
    old=ROOT/'outputs/itm_rework/method/publication_imuposer_formal_authorized_20261017_v2'/str(SEED)/'artifacts/final/8000'
    models.append(dict(arm='imuposer',family='pose',training_seed=SEED,checkpoint=pm['checkpoint'],python=sys.executable,
        references={e['motion_id']:artifact(old/(e['motion_id']+'.npz')) for e in examples}))
    oldml=read(verify(ml['training_plan']))
    for arm in ARMS[6:]:
        m=next(m for m in ml['models'] if m['arm']==arm and m['training_seed'] in [None,SEED])
        old=ROOT/'outputs/itm_rework/method/publication_motionlab_formal_authorized_20261017_v3'/str(SEED)/f'artifacts/final/8000/{arm}-{SAMPLE}'
        models.append(dict(**m,family='motionlab',python=ml['rfmotion_python'],references={e['motion_id']:artifact(old/(e['motion_id']+'.npz')) for e in examples}))
    deps=mm['expected_artifacts']+pose['expected_artifacts']+ml['expected_artifacts']
    deps += [artifact(p) for p in [Path(__file__),FULL,MM,DIRECT,POSE,ML,
        ROOT/'src/itm/demo/static/resources-20261103.html',ROOT/'src/itm/demo/static/resources-20261103.js',
        ROOT/'scripts/check_publication_resources_20261103.cjs',ROOT/'tests/test_publication_resources_20261103.py']]
    deps += [direct['text_cache'],oldml['text_cache']]+[m['checkpoint'] for m in models]+[a for m in models for a in m['references'].values()]+[e['input'] for e in examples]
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    notes=[
        'Same physicalGPU1, FP32, B1,2CPUthreads. Final8000 weights; first predeclared training seed20261012. No training or parameter selection.',
        'Three development clips selected only by nearest lengths64/128/196, ties byID: actual64/132/196. Complete clips, no time stretch or result selection.',
        'Each length has1 full warmup/parity sample then5 measured repeats with identical20261112 addressed noise. Repeats measure execution variation, not independent motion outcomes.',
        'Wall interval includes IMU encoding, original sampler/RNG bookkeeping and motion decode; GPU inputs/text features already resident. CUDA synchronize at both ends. No loading, metrics, D2H or fileIO inside interval.',
        'Cached text scope: pretrained text encoders remain resident in generative models; direct regressors consume cached512D features without a residentCLIP. Not an uncached-text end-to-end comparison.',
        'SameMDM controlled methods all use1000 steps, factorized4-branch batchedCFG(2.5,1,1). MotionLab uses200 actual Euler calls and native2/4 branches; different backbones are not same-sampler efficiency ablations.',
        'MDMText-only native2-branch optimization is not benchmarked here. Efficiency claims focus on the three controlledMDM implementations; no inference speed claim from trainable count alone.',
        'Peak allocated memory includes resident model/buffers/inputs. Incremental peak also recorded. CUDA reserved memory is allocator information, not equivalent to allocated or processVRAM.',
        'Eight representative model identities, not three training seeds for timing. Total learned parameters and actual training subset separately counted; fixedSMPL decoder assets are not learnedRNN parameters.',
        'Quality linked from existing512 results; frozen-copy only157val remains separate. Three timing sources do not estimate population performance. All visual comparison centered on pelvisXYZ becauseIMUPoser has no translation.',
        'No test-driven tuning, source filtering or best-of. Human semantics and sensor-mount closure remain pending.']
    for p in [PROTOCOL,OUT,DELIVERY]:p.mkdir(parents=True)
    plan=dict(version='publication-resources-20261103-v1',examples=examples,models=models,mdm_plan=artifact(MM),direct_plan=artifact(DIRECT),pose_plan=artifact(POSE),motionlab_plan=artifact(ML),
        expected_artifacts=deps,preferred_gpu_uuid=mm['preferred_gpu_uuid'],repeats=5,warmups=1,sampling_seed=SAMPLE,parity_atol=2e-5,
        budget=dict(absolute_seconds=7200,per_model_seconds=1200,memory_bytes=12*1024**3,minimum_free_bytes=8*1024**3,training_updates=0,first_failure_stop=True,automatic_failure_retry=False))
    write(PROTOCOL/'plan.json',plan)
    for ex in examples:compact(OUT/'GT'/(ex['motion_id']+'.json'),read(Path(full['analysis_directory'])/'GT'/(ex['motion_id']+'.json')))
    write(OUT/'live.json',dict(status='prepared',plan=artifact(PROTOCOL/'plan.json'),examples=examples,models=models,notes=notes,completed_models=[],progress=None,results=[]))
    print(json.dumps(dict(status='prepared',models=8,lengths=[e['frames'] for e in examples],measured_samples=120,warmup_samples=24)),flush=True)

def worker(index):
    plan=read(PROTOCOL/'plan.json');job=plan['models'][index];ctx=read(RUN/job['arm']/'execution.json')
    assert ctx['plan']==artifact(PROTOCOL/'plan.json') and os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    for a in plan['expected_artifacts']:verify(a)
    started=time.monotonic();torch.set_num_threads(2);torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    state=dict(status='running',arm=job['arm'],phase='loading',measured=0,warmups=0)
    def check():
        if time.monotonic()>ctx['deadline']:raise TimeoutError('Resource worker deadline')
        if torch.cuda.max_memory_allocated()>plan['budget']['memory_bytes']:raise MemoryError('Resource worker memory cap')
    def publish():
        check();state['elapsed_seconds']=time.monotonic()-started;write(RUN/job['arm']/'worker_status.json',state)
        live=read(OUT/'live.json');live.update(progress=state,status='running');write(OUT/'live.json',live)
    try:
        mm,direct,pose,ml=[read(verify(plan[k])) for k in ['mdm_plan','direct_plan','pose_plan','motionlab_plan']]
        dataset=read(verify(mm['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        from run_publication_robustness import load_item
        items={r['motion_id']:load_item(r) for r in plan['examples']};family=job['family']
        counters=dict(denoiser_calls=0,encoder_calls=0)
        if family in ['mdm','direct']:
            with np.load(verify(direct['text_cache'])) as z:captions=dict(zip(z['ids'].tolist(),z['text'].copy()))
            text={mid:torch.from_numpy(captions[mid]).cuda() for mid in items}
        if family=='mdm':
            from run_publication_multimodality import load_architecture
            from itm.models.mdm_imu_control import make_text_imu_guidance_model
            from itm.models.mdm_sampling import sample_addressed_ddpm
            from run_mdm_correction_worker import batch_inputs
            model,diffusion,controlled,encoder,original,handles,backbone=load_architecture(mm,job,mean,std)
            guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original).eval()
            total=sum(p.numel() for p in model.parameters())
            train=sum(p.numel() for p in encoder.parameters())+sum(a.weight.numel() for a in controlled.adapters)
            if job['arm'] in ['controlnet','frozen_copy']:train+=controlled.input_projection.weight.numel()
            if job['arm']=='controlnet':train+=sum(p.numel() for p in controlled.control_layers.parameters())
            conditions={}
            for ex in plan['examples']:
                mid=ex['motion_id'];item=dict(items[mid],motion=np.zeros((ex['frames'],263),np.float32),sensor_mask=np.array([False]*4+[True,False]))
                _,y=batch_inputs([item],[dict(text_present=True,imu_present=True)],'cuda:0');y['text_embed']=text[mid][None,None]
                y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'));y.pop('imu_reference');conditions[mid]=y
            def denoise_hook(*args):counters['denoiser_calls']+=1
            model.register_forward_pre_hook(denoise_hook)
            def infer(mid):
                y=dict(conditions[mid]);y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none');counters['encoder_calls']+=1
                f,_=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],sample_seed=SAMPLE,backbone_id=mm['common']['backbone']['sha256'])
                return f[0,:,0].T,backbone.decode_motion(f)[0],None
            calls=1000;branches=4
        elif family=='direct':
            from itm.models.publication_direct_baselines import make_direct_model
            from run_publication_test_direct_20261023 import model_inputs
            model=make_direct_model(job['arm']=='simple_text_imu').cuda().eval();model.load_state_dict(torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)['model_state'])
            from train_mdm_imu_control import _legacy_compatibility
            _legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
            from data_loaders.humanml.scripts.motion_process import recover_from_ric
            norm=[torch.from_numpy(v).cuda() for v in [mean,std]]
            conditions={mid:model_inputs(item,captions[mid],'cuda:0') for mid,item in items.items()}
            total=train=sum(p.numel() for p in model.parameters())
            def infer(mid):
                f=model(*conditions[mid])[0];m=recover_from_ric((f*norm[1]+norm[0])[None,None],22).view(-1,22,3)
                return f,m,None
            calls=0;branches=1
        elif family=='pose':
            from itm.models.publication_imuposer import load_official,head_features
            RNN,math,body=load_official(pose['snapshot_directory'],verify(pose['body_asset']),'cuda:0')
            model=RNN(12,144,512).cuda().eval();model.load_state_dict(torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)['state_dict'])
            conditions={mid:torch.from_numpy(head_features(item['acceleration'],item['orientation'])[None]).cuda() for mid,item in items.items()}
            total=train=sum(p.numel() for p in model.parameters())
            def infer(mid):
                f=model(conditions[mid],torch.tensor([conditions[mid].shape[1]]))[0][0];r=math.r6d_to_rotation_matrix(f).reshape(-1,24,3,3)
                m=body.forward_kinematics(r)[1][:,:22];return f,m-m[:,:1],r
            calls=0;branches=1
        else:
            from publication_motionlab_runtime_v2 import load_backbone
            from publication_motionlab_cache_20261102_v2 import initialize_native_cache
            from publication_motionlab_text_cache import load_text_cache
            from itm.models.publication_motionlab import make_adapter,sample,addressed_seed,convert_features
            old=read(verify(ml['training_plan']));model,dm=load_backbone(old);initialize_native_cache(model,196)
            olddata=read(verify(old['dataset']));cache,blank=load_text_cache(verify(old['text_cache']),sorted(r['motion_id'] for r in olddata['records']))
            text={mid:tuple(torch.from_numpy(v).cuda() for v in cache[mid]) for mid in items};empty=tuple(torch.from_numpy(v).cuda() for v in blank)
            total=sum(p.numel() for p in model.parameters());train=0;adapter=None
            if job['arm']=='motionlab_imu':
                adapter=make_adapter().cuda().eval();adapter.load_state_dict(torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)['adapter']);total+=sum(p.numel() for p in adapter.parameters());train=sum(p.numel() for p in adapter.parameters() if p.requires_grad)
            conditions={mid:[torch.from_numpy(item['imu'][None]).cuda(),torch.tensor([[False]*4+[True,False]],device='cuda:0'),torch.ones((1,len(item['imu'])),dtype=torch.bool,device='cuda:0'),torch.from_numpy(item['timestamps'][None]).cuda(),torch.tensor([True],device='cuda:0')] for mid,item in items.items()}
            def infer(mid):
                tokens=None
                if adapter is not None:tokens=adapter(*conditions[mid])[0];counters['encoder_calls']+=1
                f,n=sample(model,text[mid],empty,len(items[mid]['imu']),addressed_seed(old['checkpoint']['sha256'],SAMPLE,mid),tokens=tokens,present=adapter is not None);counters['denoiser_calls']+=n
                m=dm.feats2joints(f)[0];normal=convert_features(f[0],torch.from_numpy(dm.mean.numpy()).cuda(),torch.from_numpy(dm.std.numpy()).cuda(),torch.from_numpy(mean).cuda(),torch.from_numpy(std).cuda())
                return normal,m,f[0]
            calls=200;branches=2 if adapter is None else 4
        for p in model.parameters():p.requires_grad_(False)
        params=dict(total_learned_parameters=int(total),training_parameters=int(train),frozen_learned_parameters=int(total-train),resident_text_encoder=family in ['mdm','motionlab'],decoder='meanShapeSMPL' if family=='pose' else 'HumanML_RIC')
        results=[];publish()
        for ex in plan['examples']:
            mid=ex['motion_id'];state.update(phase='warmup_parity',motion_id=mid,frames=ex['frames']);publish()
            with torch.no_grad():f,m,extra=infer(mid)
            torch.cuda.synchronize();warm_f=f.cpu().numpy();warm_m=m.cpu().numpy()
            with np.load(verify(job['references'][mid])) as z:
                expected_f=z['rotation6D'] if family=='pose' else z['normalized_humanml263'][0,:,0].T
                expected_m=z['motion'][0]
                # Native MotionLab saved normalized features use the same canonical train statistics.
                df=float(np.abs(warm_f-expected_f).max());dj=float(np.abs(warm_m-expected_m).max())
                np.testing.assert_allclose(warm_f,expected_f,atol=plan['parity_atol'],rtol=0)
                np.testing.assert_allclose(warm_m,expected_m,atol=plan['parity_atol'],rtol=0)
            del f,m,extra;state['warmups']+=1;measures=[]
            for repeat in range(5):
                check();state.update(phase='measuring',repeat=repeat);publish();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
                start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
                before=counters.copy();begin=time.perf_counter();start_event.record()
                with torch.no_grad():f,m,extra=infer(mid)
                end_event.record();torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();event_seconds=start_event.elapsed_time(end_event)/1000.
                actual=f.cpu().numpy();motion=m.cpu().numpy();np.testing.assert_array_equal(actual,warm_f);np.testing.assert_array_equal(motion,warm_m)
                assert counters['denoiser_calls']-before['denoiser_calls']==calls
                measures.append(dict(repeat=repeat,wall_seconds=elapsed,cuda_event_seconds=event_seconds,baseline_allocated_bytes=base,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,
                    incremental_peak_allocated_bytes=peak-base,denoiser_calls=calls,branch_examples_per_denoiser_call=branches,encoder_calls=counters['encoder_calls']-before['encoder_calls'],feature_max_abs_from_warmup=0.))
                if repeat==0:
                    path=RUN/job['arm']/(mid+'.npz');np.savez_compressed(path,features=actual,motion=motion,extra=extra.cpu().numpy() if extra is not None else np.empty(0))
                    from publication_robustness import motion_metrics
                    if family=='pose':
                        from itm.models.publication_imuposer import pose_metrics
                        metrics=pose_metrics(motion,items[mid]['gt'])
                    else:metrics=motion_metrics(motion,items[mid],mean,std)
                    compact(OUT/'cases'/job['arm']/(mid+'.json'),dict(motion=motion.tolist(),metrics=metrics,source=artifact(path),provenance=dict(arm=job['arm'],sampling_seed=SAMPLE,training_seed=job['training_seed'],repeat=0,no_best_of=True)))
                del f,m,extra;state['measured']+=1
            results.append(dict(arm=job['arm'],motion_id=mid,frames=ex['frames'],parameters=params,denoiser_steps=calls,branches=branches,
                historical_feature_max_abs=df,historical_motion_max_abs_m=dj,reference=job['references'][mid],measurements=measures,aggregate=aggregate(measures)))
            compact(OUT/'measurements'/job['arm']/(mid+'.json'),results[-1]);publish()
        assert state['measured']==15 and state['warmups']==3
        compact(RUN/job['arm']/'result.json',dict(status='passed',arm=job['arm'],parameters=params,rows=results,torch_version=torch.__version__,cuda_version=torch.version.cuda))
        state.update(status='completed',phase='completed');publish()
    except BaseException as e:
        state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));write(RUN/job['arm']/'worker_status.json',state);raise

def execute():
    assert not RUN.exists();plan=read(PROTOCOL/'plan.json');RUN.mkdir(parents=True);started=time.monotonic();done=[]
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
    def publish(status,**extra):write(RUN/'queue_status.json',dict(status=status,completed_models=done,elapsed_seconds=time.monotonic()-started,**extra))
    publish('running')
    try:
        from itm_contended_gpu_preflight import preflight_gpu
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            for i,job in enumerate(plan['models']):
                target=RUN/job['arm'];target.mkdir();deadline=min(started+plan['budget']['absolute_seconds'],time.monotonic()+plan['budget']['per_model_seconds'])
                write(target/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline=deadline))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                command=[job['python'],str(Path(__file__).resolve()),'worker','--index',str(i)]
                with (target/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(1,deadline-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0,job['arm']+' worker failed'
                result=read(target/'result.json');assert result['status']=='passed' and len(result['rows'])==3
                for row in result['rows']:assert row['aggregate']==aggregate(row['measurements'])
                done.append(job['arm']);live=read(OUT/'live.json');live['results']+=result['rows'];live.update(completed_models=done,progress=None);write(OUT/'live.json',live);publish('running')
            write(OUT/'results.json',dict(status='completed',plan=artifact(PROTOCOL/'plan.json'),rows=read(OUT/'live.json')['results'],notes=read(OUT/'live.json')['notes']))
            write(DELIVERY/'numeric_delivery.json',dict(status='passed',models=8,cases=3,measured_repeats=120,warmup_historical_replays=24,all_repeats_equal_warmup=True,raw_aggregate_replayed=True,training_updates=0))
            subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_resources_20261103.cjs'),str(DELIVERY/'browser')],cwd=ROOT,check=True,timeout=600)
            assert read(DELIVERY/'browser/browser_check.json')['status']=='passed'
            live=read(OUT/'live.json');live.update(status='completed',progress=None);write(OUT/'live.json',live)
            write(OUT/'completion_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'numeric_delivery.json'),browser=artifact(DELIVERY/'browser/browser_check.json'),results=artifact(OUT/'results.json'),human_semantics_passed=False))
            publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(OUT/'live.json');live.update(status='failed',failure=failure);write(OUT/'live.json',live);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker']);p.add_argument('--index',type=int);a=p.parse_args()
    if a.action=='worker':worker(a.index)
    else:globals()[a.action]()
