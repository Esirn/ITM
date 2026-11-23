#!/usr/bin/env python3
"""Bounded paired direct-regression baselines; deterministic outputs are not resampled."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from itm.models.publication_direct_baselines import paired_models,sequence_mse
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from run_expanded_canonical_training import write
from run_mdm_correction_worker import load_model
from run_publication_head_full import co_embeddings
from publication_head_full_metrics import retrieval_scores,metric_mean,fid_low_rank
from evaluate_head_semantics import load_evaluator
from analyze_head_condition_contribution import quality_proxy
from itm_contended_gpu_preflight import preflight_gpu

ARMS=('simple_text_imu','simple_imu_only')
OLD_TRAIN=ROOT/'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_controlnet_full_20261016_v1/plan.json'
PROBE_RUN=ROOT/'outputs/itm_rework/method/publication_direct_probe_authorized_20261016_v1'


def aggregate(passes):
    from publication_controlnet_full_metrics import seed_aggregate
    result=seed_aggregate([p for p in passes if p['arm'] not in ARMS])
    for arm in ARMS:
        selected=[dict(p,arm='absolute') for p in passes if p['arm']==arm]
        if selected:
            values=seed_aggregate(selected)['absolute']
            for v in values.values():v['stochastic_sampling']=False
            result[arm]=values
    return result


def prepare(output,stage):
    public=ROOT/f'outputs/itm_rework/analysis/publication-direct-{stage}-20261016-v1'
    if output.exists() or public.exists():raise FileExistsError('New identity required')
    old,full=read(OLD_TRAIN),read(FULL)
    reference=Path(full['analysis_directory']);delivery=reference/'completion_delivery.json'
    assert read(delivery)['status']=='passed'
    refs=read(reference/'live.json');assert refs['status']=='completed' and len(refs['passes'])==21
    updates=64 if stage=='probe' else 8000
    seeds=old['seeds'][:1] if stage=='probe' else old['seeds']
    probe=None
    if stage=='formal':
        probe=ROOT/'outputs/itm_rework/protocol/publication_direct_probe_delivery_20261016_v1/observer.json'
        assert read(probe)['status']=='completed'
    files=[Path(__file__),ROOT/'src/itm/models/publication_direct_baselines.py',ROOT/'tests/test_publication_direct_baselines.py',
        ROOT/'scripts/observe_publication_direct_baselines.py',ROOT/'scripts/check_publication_direct_frontend.cjs',
        ROOT/'src/itm/demo/static/direct-review.html',ROOT/'src/itm/demo/static/direct-review.js',
        ROOT/'scripts/run_publication_head_full.py',ROOT/'scripts/publication_head_full_metrics.py',ROOT/'scripts/publication_controlnet_full_metrics.py']
    expected=old['expected_artifacts']+[artifact(p) for p in files]+[artifact(OLD_TRAIN),artifact(FULL),artifact(delivery),artifact(reference/'live.json')]
    for a in expected+old['input_artifacts']:verify(a)
    output.mkdir(parents=True);public.mkdir(parents=True)
    initial=[]
    for seed in seeds:
        models=paired_models(seed['seed']);path=output/f"initial-{seed['seed']}.pt"
        torch.save({arm:net.state_dict() for arm,net in models.items()},path)
        initial.append(dict(seed=seed['seed'],initial=artifact(path),schedule=seed['schedule'],
            parameters={a:sum(p.numel() for p in m.parameters()) for a,m in models.items()}))
    validation=sorted({r['motion_id'] for r in read(verify(old['validation']))})
    assert len(validation)==285
    plan=dict(version='publication-direct-baselines-v1',stage=stage,dataset=old['dataset'],common=old['common'],
        examples=full['examples'],seeds=initial,updates=updates,batch_size=16,checkpoints=[0,64] if stage=='probe' else list(range(0,8001,800)),
        checkpoint_interval=64 if stage=='probe' else 800,validation_ids=validation,
        preview_ids=['001539','002137','014437','012696'],semantic_assets=full['semantic_assets'],mdm_root=full['mdm_root'],
        retrieval=full['retrieval'],diversity=full['diversity'],optimizer=dict(lr=3e-4,weight_decay=1e-4,betas=[.9,.999],eps=1e-8),
        objective='Normalized263 MSE; equal weight per complete clip,16 clips per optimizer update; no diffusion noise.',
        architecture='Two256-dim Transformer layers,4heads,FF512,dropout0.1; ordered six12-dim slots+6mask flags; physical timestamps; optional same native512-dim CLIP.',
        conditions='Paired head slot4 always valid in training. No modality dropout or CFG for these supervised regressors. IMU-only never reads caption embeddings.',
        training_order='Original head-only1280-source100-epoch schedule; same order and paired common initial weights across two variants. Diffusion timestep/noise fields are not used.',
        parameter_counts={str(s['seed']):s['parameters'] for s in initial},
        reference_live=artifact(reference/'live.json'),reference_delivery=artifact(delivery),
        reference_roots=dict(MDM='/analysis-assets/publication-head-full-20261014-v1',absolute='/analysis-assets/publication-head-full-20261014-v1',controlnet='/analysis-assets/publication-controlnet-full-20261016-v1'),
        preferred_gpu_uuid=old['preferred_gpu_uuid'],analysis_directory=str(public),expected_artifacts=expected,input_artifacts=old['input_artifacts'],
        budget=dict(absolute_seconds=900 if stage=='probe' else 7200,per_seed_seconds=900 if stage=='probe' else 2400,
            memory_bytes=6*1024**3,training_updates=updates*2*len(seeds),training_exposures=updates*16*2*len(seeds),
            final_predictions=157*2*len(seeds),first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['Direct deterministic reconstruction baselines, not official IMUPoser.',
            'Same1280train/157val and8000 updates; baseline AdamW3e-4/1e-4 follows prior direct-baseline setting, not the diffusion optimizer.',
            'No stochastic sampling; each trained regressor predicts each source once. No copying outputs to fabricate3 sampling repeats.',
            'Regression validation MSE is not the diffusion fixed-noise denoising MSE.',
            'All157val retained; joint/contact/floor proxies, no certified sensor closure or formaltest.',
            '64-update probe is implementation validation; formal training restarts from the paired initialization.'])
    if probe:
        plan['implementation_probe']=artifact(probe)
        plan['text_cache']=artifact(PROBE_RUN/str(seeds[0]['seed'])/'artifacts/text_cache.npz')
    for r in full['examples']:write(public/'GT'/(r['motion_id']+'.json'),read(reference/'GT'/(r['motion_id']+'.json')))
    write(output/'plan.json',plan)
    write(public/'live.json',dict(title='步骤10 · 直接回归文本＋IMU／仅IMU'+(' · 实现核验' if stage=='probe' else ' · 三种子同预算训练与完整评价'),
        stage=stage,status='prepared',plan=artifact(output/'plan.json'),examples=full['examples'],training_seeds=[s['seed'] for s in seeds],sampling_seeds=full['sampling_seeds'],
        passes=refs['passes'],summary=refs['summary'],reference_roots=plan['reference_roots'],training_points=[],progress=None,
        completed_samples=0,total_samples=plan['budget']['final_predictions'],notes=plan['scientific_limits']))
    print(dict(stage=stage,seeds=len(seeds),updates=updates,final_predictions=plan['budget']['final_predictions']),flush=True)


class Guard:
    def __init__(self,plan,context):
        self.plan,self.context=plan,context;self.started=time.monotonic()
        self.state=dict(status='running',phase='loading',seed=context['seed'],updates={a:0 for a in ARMS},
            training_exposures=0,model_forwards=0,validation_predictions=0,preview_predictions=0,final_predictions=0,
            semantic_batches=0,caption_batches=0,peak_allocated_bytes=0)
        self.publish()
    def check(self):
        if time.monotonic()>self.context['deadline']:raise TimeoutError('Direct-baseline deadline')
        if torch.cuda.is_initialized():
            peak=torch.cuda.max_memory_allocated();self.state['peak_allocated_bytes']=max(peak,self.state['peak_allocated_bytes'])
            if peak>self.plan['budget']['memory_bytes']:raise MemoryError('Direct-baseline memory cap')
    def publish(self):
        self.state['elapsed_seconds']=time.monotonic()-self.started;write(self.context['status_path'],self.state)
        p=Path(self.plan['analysis_directory'])/'live.json';d=read(p);d['progress']=self.state;write(p,d)


def worker(plan_path,context_path,output):
    plan,ctx=read(plan_path),read(context_path);guard=Guard(plan,ctx)
    try:
        assert ctx['plan']==artifact(plan_path) and os.environ.get('CUDA_VISIBLE_DEVICES')==ctx['gpu_uuid']
        for a in plan['expected_artifacts']+plan['input_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        seed_plan=next(s for s in plan['seeds'] if s['seed']==ctx['seed']);dataset=read(verify(plan['dataset']))
        records={r['motion_id']:r for r in dataset['records']};data={}
        for mid,r in records.items():
            with np.load(verify(r['input'])) as z:data[mid]={k:z[k].copy() for k in ('motion','gt','imu','timestamps')}
        mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        output.mkdir(parents=True,exist_ok=False)
        if plan.get('text_cache') or ctx.get('text_cache'):
            cache_path=verify(plan.get('text_cache',ctx.get('text_cache')))
        else:
            old=read(OLD_TRAIN);initial=torch.load(verify(old['seeds'][0]['initial']),map_location='cpu',weights_only=True)
            initial['control_config']['reference_mode']='none'
            values=load_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),initial,'cuda:0');model=values[0]
            ids=sorted(records);texts=[]
            with torch.inference_mode():
                for offset in range(0,len(ids),64):
                    batch=ids[offset:offset+64];texts.append(model.encode_text([records[mid]['text'] for mid in batch])[0].float().cpu().numpy());guard.state['caption_batches']+=1
            cache_path=output/'text_cache.npz';np.savez_compressed(cache_path,ids=np.array(ids),text=np.concatenate(texts))
            values[5].remove();del model,values,initial;gc.collect();torch.cuda.empty_cache()
        with np.load(cache_path) as z:
            assert z['ids'].tolist()==sorted(records)
            text={mid:z['text'][i].copy() for i,mid in enumerate(z['ids'].tolist())}
        from train_mdm_imu_control import _legacy_compatibility
        _legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
        from data_loaders.humanml.scripts.motion_process import recover_from_ric
        normalization=[torch.from_numpy(x).to('cuda:0') for x in (mean,std)]
        models=paired_models(ctx['seed']);initial=torch.load(verify(seed_plan['initial']),map_location='cpu',weights_only=True)
        for arm,m in models.items():m.load_state_dict(initial[arm]);m.to('cuda:0')
        optimizers={a:torch.optim.AdamW(m.parameters(),**dict(plan['optimizer'],betas=tuple(plan['optimizer']['betas']))) for a,m in models.items()}
        schedule=[json.loads(line) for line in verify(seed_plan['schedule']).read_text().splitlines()]
        assert len(schedule)==128000 and all(records[r['motion_id']]['split']=='train' and records[r['motion_id']]['training_admissible'] for r in schedule)
        def batch(ids,target=False):
            length=max(len(data[mid]['imu']) for mid in ids);b=len(ids)
            imu=np.zeros((b,length,6,12),np.float32);times=np.zeros((b,length),np.float32);mask=np.zeros((b,length),bool)
            targets=np.zeros((b,length,263),np.float32) if target else None
            for i,mid in enumerate(ids):
                n=len(data[mid]['imu']);imu[i,:n]=data[mid]['imu'];times[i,:n]=data[mid]['timestamps'];mask[i,:n]=True
                if target:targets[i,:n]=data[mid]['motion']
            active=np.zeros((b,6),bool);active[:,4]=True
            args=[torch.from_numpy(x).to('cuda:0') for x in (imu,active,mask,times,np.stack([text[mid] for mid in ids]))]
            return args,torch.from_numpy(targets).to('cuda:0') if target else None
        def forward(arm,args):
            guard.check();guard.state['model_forwards']+=1
            pred=models[arm](*args)
            if not torch.isfinite(pred).all():raise FloatingPointError('Direct model output')
            return pred
        def validation(arm):
            rows=[];models[arm].eval()
            with torch.inference_mode():
                for offset in range(0,len(plan['validation_ids']),16):
                    ids=plan['validation_ids'][offset:offset+16];args,target=batch(ids,True);prediction=forward(arm,args)
                    for i,mid in enumerate(ids):
                        n=len(data[mid]['imu']);loss=float((prediction[i,:n]-target[i,:n]).double().square().mean())
                        rows.append(dict(motion_id=mid,split=records[mid]['split'],mse=loss))
                    guard.state['validation_predictions']+=len(ids)
            return dict(rows=rows,**{s:float(np.mean([r['mse'] for r in rows if r['split']==s])) for s in ('train','val')})
        def predict(arm,mid,update,checkpoint,scope):
            models[arm].eval();args,_=batch([mid]);start=time.monotonic()
            with torch.inference_mode():
                features=forward(arm,args)[0];motion=recover_from_ric((features*normalization[1]+normalization[0])[None,None],22).view(-1,22,3)
            f=features.cpu().numpy();motion=motion.cpu().numpy();item=data[mid]
            contact=np.rint((item['motion']*std+mean)[:,-4:]).astype(bool)
            metrics=evaluate_motion(motion,item['gt'],'head');metrics.update(evaluate_sensor_relative(motion,item['gt'],'head'))
            metrics={k:v for k,v in metrics.items() if isinstance(v,(int,float)) and not isinstance(v,bool)};metrics.update(quality_proxy(motion,contact))
            path=output/scope/arm/f'{update:04d}'/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,normalized_humanml263=f.T[None,:,None],motion=motion[None],frame_mask=np.ones((1,len(f)),bool))
            row=dict(arm=arm,training_seed=ctx['seed'],sampling_seed=0,motion_id=mid,checkpoint=checkpoint,input=records[mid]['input'],
                source=artifact(path),metrics=metrics,deterministic=True,forward_seconds=time.monotonic()-start)
            directory=Path('cases')/f'{arm}-{ctx["seed"]}-0' if scope=='final' else Path('previews')/str(ctx['seed'])/str(update)/arm
            page=dict(arm=arm,motion_id=mid,motion=motion.tolist(),metrics=metrics,provenance=row)
            write(Path(plan['analysis_directory'])/directory/(mid+'.json'),page);write(path.with_suffix('.json'),row)
            guard.state[scope+'_predictions']+=1
            return f,row,directory
        stream=(output/'updates.jsonl').open('x')
        checkpoints={};public=Path(plan['analysis_directory'])
        for update in plan['checkpoints']:
            if update:
                guard.state['phase']='training';guard.publish()
                for m in models.values():m.train()
                for offset in range((update-plan['checkpoint_interval'])*16,update*16,16):
                    group=schedule[offset:offset+16];ids=[r['motion_id'] for r in group];args,target=batch(ids,True);losses={};gradients={}
                    for arm,m in models.items():
                        optimizers[arm].zero_grad(set_to_none=True)
                        with torch.random.fork_rng(devices=[0]):
                            torch.manual_seed(group[0]['encoder_seed']^0x44495245);pred=forward(arm,args)
                        loss=sequence_mse(pred,target,args[2]);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                        if not torch.isfinite(norm):raise FloatingPointError('Direct gradient')
                        optimizers[arm].step();guard.state['updates'][arm]+=1;guard.state['training_exposures']+=16
                        losses[arm]=float(loss.detach());gradients[arm]=float(norm)
                    stream.write(json.dumps(dict(update=offset//16+1,ids=ids,losses=losses,gradient_norm=gradients))+'\n')
                    if (offset//16+1)%50==0:stream.flush();guard.publish();print(ctx['seed'],guard.state['updates'],flush=True)
            guard.state['phase']='validation';guard.publish();point=dict(seed=ctx['seed'],update=update,validation={})
            for arm,m in models.items():
                path=output/'checkpoints'/arm/f'{update:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
                payload=dict(schema='publication-direct-v1',model_state=m.state_dict(),include_text=arm=='simple_text_imu',
                    seed=ctx['seed'],arm=arm,updates=update,head_exposures=update*16,plan=artifact(plan_path),dataset=plan['dataset'])
                if update==plan['updates']:payload['optimizer']=optimizers[arm].state_dict()
                torch.save(payload,path);checkpoints[arm]=artifact(path)
                result=validation(arm);write(output/'validation'/arm/f'{update:04d}.json',result)
                point['validation'][arm]=dict(train=result['train'],val=result['val'])
                if update<plan['updates']:
                    for mid in plan['preview_ids']:predict(arm,mid,update,checkpoints[arm],'preview')
            live=read(public/'live.json');live['training_points'].append(point);write(public/'live.json',live);guard.publish()
        stream.close();guard.state['phase']='final_evaluation';guard.publish()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        # The official GT evaluator is repeated here on the exact157-source batches.
        gt_text,gt_motion=co_embeddings(evaluator,vectorizer,plan['examples'],[data[r['motion_id']]['motion'] for r in plan['examples']],means,guard)
        for arm in ARMS:
            features=[];rows=[]
            for r in plan['examples']:
                f,row,directory=predict(arm,r['motion_id'],plan['updates'],checkpoints[arm],'final');features.append(f);rows.append(row)
            text_embedding,motion_embedding=co_embeddings(evaluator,vectorizer,plan['examples'],features,means,guard)
            np.testing.assert_allclose(text_embedding,gt_text,atol=2e-5,rtol=2e-5)
            matching,ranks=retrieval_scores(text_embedding,motion_embedding,plan['retrieval']['groups'])
            for i,row in enumerate(rows):
                row['metrics'].update(matching_score=float(matching[i]),retrieval_rank_32candidate=int(ranks[i]),**{f'R_precision_top{k}_32candidate':float(ranks[i]<=k) for k in (1,2,3)})
                page=read(public/directory/(row['motion_id']+'.json'));page.update(metrics=row['metrics'],provenance=row);write(public/directory/(row['motion_id']+'.json'),page)
                source=verify(row['source']);write(source.with_suffix('.json'),row)
            embedding_path=output/(arm+'-embeddings.npz');np.savez_compressed(embedding_path,text=text_embedding,generated=motion_embedding,GT=gt_motion,ids=np.array([r['motion_id'] for r in plan['examples']]))
            metrics=metric_mean([r['metrics'] for r in rows]);metrics['FID_fullbody']=dict(mean=fid_low_rank(gt_motion,motion_embedding),valid_sources=157,total_sources=157)
            div=plan['diversity'];metrics['Diversity_150pairs']=dict(mean=float(np.linalg.norm(motion_embedding[div['first']].astype(np.float64)-motion_embedding[div['second']].astype(np.float64),axis=-1).mean()),valid_sources=157,total_sources=157)
            result=dict(id=f'{arm}-{ctx["seed"]}-0',arm=arm,training_seed=ctx['seed'],sampling_seed=0,metrics=metrics,rows=rows,case_directory=str(directory),embeddings=artifact(embedding_path),deterministic=True,subgroups={})
            write(output/(arm+'-pass.json'),result)
            live=read(public/'live.json');live['passes'].append({k:result[k] for k in ('id','arm','training_seed','sampling_seed','metrics','case_directory','deterministic','subgroups')});live['summary']=aggregate(live['passes']);live['completed_samples']+=157;write(public/'live.json',live)
        expected=plan['updates']*2*16
        assert guard.state['training_exposures']==expected and guard.state['updates']=={a:plan['updates'] for a in ARMS}
        assert guard.state['final_predictions']==314 and guard.state['semantic_batches']==15
        assert guard.state['preview_predictions']==(len(plan['checkpoints'])-1)*8
        guard.state.update(status='completed',phase='completed',text_cache=artifact(cache_path));guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.publish();raise


def execute(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    for a in plan['expected_artifacts']:verify(a)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    run.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];completed=[];uuid=plan['preferred_gpu_uuid']
    write(run/'queue_status.json',dict(status='running',plan=artifact(plan_path),budget=plan['budget'],completed_seeds=[]))
    public=Path(plan['analysis_directory']);live=read(public/'live.json');live['status']='running';write(public/'live.json',live)
    try:
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for i,s in enumerate(plan['seeds']):
                directory=run/str(s['seed']);directory.mkdir();limit=min(deadline,time.monotonic()+plan['budget']['per_seed_seconds'])
                ctx=dict(plan=artifact(plan_path),seed=s['seed'],gpu_uuid=uuid,deadline=limit,status_path=str(directory/'worker_status.json'))
                if i:ctx['text_cache']=read(run/str(plan['seeds'][0]['seed'])/'worker_status.json')['text_cache']
                write(directory/'execution.json',ctx)
                def check():
                    if time.monotonic()>limit:raise TimeoutError('Parent deadline')
                preflight_gpu(uuid,evidence_dir=directory/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--context',str(directory/'execution.json'),'--output',str(directory/'artifacts')]
                with (directory/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    try:code=child.wait(timeout=max(1,limit-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                state=read(directory/'worker_status.json');assert code==0 and state['status']=='completed'
                completed.append(dict(seed=s['seed'],status=artifact(directory/'worker_status.json')))
                write(run/'queue_status.json',dict(status='running',plan=artifact(plan_path),completed_seeds=completed,budget=plan['budget'],elapsed_seconds=time.monotonic()-start))
            write(run/'queue_status.json',dict(status='completed',plan=artifact(plan_path),completed_seeds=completed,budget=plan['budget'],elapsed_seconds=time.monotonic()-start))
            live=read(public/'live.json');live['status']='completed';live['completion_message']='直接回归共同主表已完成；确定性模型每来源只评价一次。';write(public/'live.json',live)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(run/'queue_status.json',dict(status='failed',failure=failure,completed_seeds=completed))
        live=read(public/'live.json');live.update(status='failed',failure=failure);write(public/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare');a.add_argument('--stage',choices=['probe','formal'],required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('execute');a.add_argument('--plan',type=Path,required=True);a.add_argument('--run',type=Path,required=True)
    a=sub.add_parser('worker')
    for key in ('plan','context','output'):a.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output.resolve(),a.stage)
    elif a.action=='execute':execute(a.plan.resolve(),a.run.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
