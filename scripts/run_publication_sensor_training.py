#!/usr/bin/env python3
"""Same original training math; only available sensor slots change."""
import argparse,json,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha,encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.metrics.humanml_semantics import evaluator_features,padded_motion,restore_embedding_order
from run_mdm_correction_worker import batch_inputs
from run_publication_head_ablation import same_zero_bias_training
from run_expanded_canonical_training import write
from analyze_head_condition_contribution import quality_proxy
from evaluate_head_semantics import load_evaluator
from publication_sensor_metrics import SLOTS,with_sensor_config,sensor_metrics,load_sensor_model
from publication_sensor_references import reference_point
ARMS={'wrists':'none','head_wrists':'none'}

class PairGuard:
    def __init__(self,context,plan):
        self.context,self.plan=context,plan
        self.started=self.last_phase_time=time.monotonic();self.last_phase='loading'
        self.phase_seconds={}
        self.state=dict(status='running',seed=context['seed'],phase='loading',updates={a:0 for a in ARMS},training_exposures=0,
            validation_examples=0,mdm_training_calls=0,mdm_validation_calls=0,mdm_preview_calls=0,encoder_calls=0,
            caption_batches=0,caption_examples=0,preview_samples=0,decodes=0,semantic_batches=0,peak_allocated_bytes=0)
        self.persist()
    def check(self):
        if time.monotonic()>=self.context['deadline_monotonic']:raise TimeoutError('Paired training deadline')
        if torch.cuda.is_initialized():
            peak=torch.cuda.max_memory_allocated();self.state['peak_allocated_bytes']=max(peak,self.state['peak_allocated_bytes'])
            if peak>self.plan['queue_budget']['memory_bytes']:raise MemoryError('Paired training memory cap')
    def bump(self,key,amount=1):
        self.check();self.state[key]+=amount
        limits=self.plan['counts_per_pair']
        if key in limits and self.state[key]>limits[key]+(4000 if key=='mdm_preview_calls' and self.context['baseline_required'] else 0):raise RuntimeError('Count limit '+key)
    def forward(self,module,args):self.bump('mdm_'+('preview' if self.state['phase']=='preview' else self.state['phase'])+'_calls')
    def before_denoise(self,case,step,examples):self.check();self.state['active_case']=case;self.state['active_step']=step
    def ensure_finite(self,value,stage):
        if isinstance(value,dict):
            for v in value.values():self.ensure_finite(v,stage)
        elif torch.is_tensor(value) and not torch.isfinite(value).all():raise FloatingPointError(stage)
    def persist(self):
        now=time.monotonic();self.phase_seconds[self.last_phase]=self.phase_seconds.get(self.last_phase,0.)+now-self.last_phase_time
        self.last_phase_time=now;self.last_phase=self.state['phase']
        self.state.update(elapsed_seconds=now-self.started,phase_seconds=self.phase_seconds)
        write(self.context['status_path'],self.state)
    def publish(self):
        self.persist();path=Path(self.plan['analysis_directory'])/'live.json';live=read(path)
        live['progress']=dict(self.state);live['status']='running';write(path,live)


def checkpoint(model,encoder,controlled,optimizer,plan,plan_path,seed,arm,update,output,frozen,guard):
    for name,p in model.named_parameters():
        if name in frozen and array_sha(p)!=frozen[name]:raise ValueError('Frozen parameter changed: '+name)
    for adapter in controlled.adapters:
        if adapter.bias.requires_grad or torch.count_nonzero(adapter.bias).item():raise ValueError('Bias changed')
    path=output/arm/f'checkpoint-{update:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    payload=dict(checkpoint_schema='publication-sensor-config-v1',control_config=dict(plan['control_config'],reference_mode=ARMS[arm]),
        imu_encoder=encoder.state_dict(),adapters=controlled.adapters.state_dict(),seed=seed,arm=arm,updates=update,
        sensor_config=arm,sensor_slots=SLOTS[arm],
        sequence_exposures=update*16,plan=artifact(plan_path),dataset=plan['dataset'],imu_normalization=read(verify(plan['dataset']))['normalization'],
        frozen_parameters_verified=True,adapter_bias_frozen_zero=True,semantic_admission=False)
    if update==plan['updates_per_arm']:payload['optimizer']=optimizer.state_dict()
    torch.save(payload,path.with_suffix('.pt.tmp'));guard.check();os.replace(path.with_suffix('.pt.tmp'),path)
    return artifact(path)


def worker(plan_path,context_path,output):
    plan,context=read(plan_path),read(context_path);guard=PairGuard(context,plan);models={};logs={}
    try:
        if artifact(plan_path)!=context['plan'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=context['gpu_uuid']:raise ValueError('Plan/GPU identity mismatch')
        for a in plan['expected_artifacts']+plan['input_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        seed=context['seed'];seed_plan=next(s for s in plan['seeds'] if s['seed']==seed)
        torch.manual_seed(seed);np.random.seed(seed)
        dataset=read(verify(plan['dataset']));data={};records={r['motion_id']:r for r in dataset['records']}
        for r in dataset['records']:
            with np.load(verify(r['input'])) as z:data[r['motion_id']]={k:z[k].copy() for k in ('motion','gt','imu','reference','timestamps','acceleration','orientation')}
            data[r['motion_id']].update(text=r['text'],sensor_mask=np.array([False,False,False,False,True,False]))
        mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        initial=torch.load(verify(seed_plan['initial']),map_location='cpu',weights_only=True)
        output.mkdir(parents=True,exist_ok=False)
        for arm,mode in ARMS.items():
            state=dict(initial,control_config=dict(plan['control_config'],reference_mode=mode))
            values=load_sensor_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0',arm)
            model,diffusion,controlled,encoder,original,handles,backbone=values
            parameters=same_zero_bias_training(model)
            frozen={n:array_sha(p) for n,p in model.named_parameters() if not p.requires_grad}
            optimizer=torch.optim.AdamW(parameters,**dict(plan['optimizer'],betas=tuple(plan['optimizer']['betas'])))
            model.register_forward_pre_hook(guard.forward)
            encoder.register_forward_pre_hook(lambda module,args:guard.bump('encoder_calls'))
            models[arm]=dict(model=model,diffusion=diffusion,controlled=controlled,encoder=encoder,original=original,handles=handles,
                backbone=backbone,optimizer=optimizer,parameters=parameters,frozen=frozen)
            logs[arm]=(output/(arm+'-updates.jsonl')).open('x')
        current=models['wrists']
        assert sum(p.numel() for p in current['parameters'])==8705024
        for arm,m in models.items():
            assert m['frozen']==current['frozen']
            assert all(torch.equal(v.detach().cpu(),initial['imu_encoder'][k]) for k,v in m['encoder'].state_dict().items())
            assert all(torch.equal(v.detach().cpu(),initial['adapters'][k]) for k,v in m['controlled'].adapters.state_dict().items())
        write(output/'initialization_check.json',dict(seed=seed,paired_tensor_identity=True,initial_encoder_and_adapters_identical=True,frozen_bias=True,
            frozen_parameter_hashes=current['frozen'],trainable_parameters={a:sum(p.numel() for p in m['parameters']) for a,m in models.items()},sensor_slots=SLOTS))
        texts={};model=models['wrists']['model'];model.eval()
        with torch.no_grad():
            ordered=sorted(data)
            for offset in range(0,len(ordered),64):
                ids=ordered[offset:offset+64];embedding=model.encode_text([data[mid]['text'] for mid in ids]).detach()
                if not torch.isfinite(embedding).all():raise FloatingPointError('CLIP cache')
                guard.bump('caption_batches');guard.bump('caption_examples',len(ids))
                for i,mid in enumerate(ids):texts[mid]=embedding[:,i:i+1].clone()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        previews=plan['previews'];caption_lengths=np.array([r['caption_length'] for r in previews]);lengths=np.array([r['frames'] for r in previews])
        words=np.stack([np.stack([vectorizer[t][0] for t in r['tokens']]).astype(np.float32) for r in previews])
        positions=np.stack([np.stack([vectorizer[t][1] for t in r['tokens']]).astype(np.float32) for r in previews])
        caption_order=np.argsort(caption_lengths)[::-1].copy();motion_order=np.argsort(lengths[caption_order])[::-1].copy()
        eval_mean,eval_std=[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        def embeddings(features):
            values=np.stack([padded_motion(evaluator_features(f,mean,std,eval_mean,eval_std),r['frames']) for f,r in zip(features,previews)])
            with torch.inference_mode():
                text,motion=evaluator.get_co_embeddings(torch.from_numpy(words[caption_order]),torch.from_numpy(positions[caption_order]),
                    torch.from_numpy(caption_lengths[caption_order]),torch.from_numpy(values[caption_order]),torch.from_numpy(lengths[caption_order]))
            guard.bump('semantic_batches')
            return [restore_embedding_order(v.numpy(),caption_order,motion_order) for v in (text,motion)]
        gt_text,gt_embed=embeddings([data[r['motion_id']]['motion'] for r in previews])
        validation=read(verify(plan['validation']))
        schedule=[json.loads(line) for line in verify(seed_plan['schedule']).read_text().splitlines()]
        def validate(arm,update):
            m=models[arm];m['model'].eval();guard.state['phase']='validation';guard.state['active_arm']=arm;guard.publish();rows=[]
            with torch.no_grad():
                for row in validation:
                    item=with_sensor_config(data[row['motion_id']],arm);x0,y=batch_inputs([item],[row],'cuda:0');y['text_embed']=texts[row['motion_id']]
                    y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm]);y['imu_control_mode']=ARMS[arm]
                    noise=np.random.RandomState(row['noise_seed']).standard_normal(tuple(x0.shape)).astype(np.float32)
                    t=torch.tensor([row['timestep']],device='cuda:0');xt=m['diffusion'].q_sample(x0,t,noise=torch.from_numpy(noise).to('cuda:0'))
                    pred=m['model'](xt,m['diffusion']._scale_timesteps(t),y=y)
                    guard.ensure_finite(pred,'validation');loss=float((pred-x0).double().square().mean())
                    rows.append(dict(**row,mse=loss,frames=records[row['motion_id']]['frames'],noise_sha256=array_sha(noise)))
                    guard.bump('validation_examples')
            path=output/arm/f'validation-{update:04d}.json';write(path,rows)
            return dict(rows=artifact(path),**{split:float(np.mean([r['mse'] for r in rows if r['split']==split])) for split in ('train','val')})
        def generate(arm,update,checkpoint_identity,baseline=False):
            m=models[arm];m['model'].eval();guard.state['phase']='preview';guard.state['active_arm']='MDM' if baseline else arm;guard.publish()
            guided=make_text_imu_guidance_model(m['model'],mode='factorized',branch_execution='batched',bypass_encoder=m['original']);guided.eval()
            features=[];payloads=[];sources=[]
            for r in previews:
                mid=r['motion_id'];item=with_sensor_config(data[mid],arm);row=dict(text_present=True,imu_present=not baseline)
                inference_item=dict(item,motion=np.zeros_like(item['motion']))
                _,y=batch_inputs([inference_item],[row],'cuda:0');y['text_embed']=texts[mid]
                if baseline:y['imu_control']=torch.zeros((1,r['frames'],512),device='cuda:0')
                else:
                    with torch.no_grad():y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm])
                y['imu_control_mode']=ARMS[arm];y.pop('imu_reference');y.update(text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
                generated,random=sample_addressed_ddpm(guided,m['diffusion'],y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                    sample_seed=plan['preview_sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
                joints=m['backbone'].decode_motion(generated);guard.ensure_finite(joints,'decoded preview')
                motion=joints[0].cpu().numpy();feature=generated[0,:,0].T.cpu().numpy();features.append(feature)
                raw=item['motion']*std+mean;contact=np.rint(raw[:,-4:]).astype(bool)
                assert np.allclose(raw[:,-4:],contact,atol=2e-5)
                metrics=sensor_metrics(motion,item['gt'])
                metrics={k:v for k,v in metrics.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
                metrics.update(quality_proxy(motion,contact))
                path=output/('MDM' if baseline else arm)/f'preview-{update:04d}'/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,normalized_humanml263=generated.cpu().numpy(),motion=motion[None],gt=item['gt'][None],frame_mask=np.ones((1,len(motion)),bool))
                metadata=dict(arm='MDM' if baseline else arm,seed=seed,update=update,motion_id=mid,checkpoint=checkpoint_identity,input=r['input'],random_plans=random,
                    source=artifact(path),metrics=metrics,sample_seed=plan['preview_sampling_seed'])
                write(path.with_suffix('.json'),metadata);sources.append(metadata)
                payloads.append(dict(**{k:r[k] for k in ('motion_id','caption','source_group_id','frames')},fps=20,
                    timestamps=item['timestamps'].tolist(),head_acceleration=item['acceleration'][:,4].tolist(),wrists_acceleration=item['acceleration'][:,:2].tolist(),
                    arm=metadata['arm'],seed=seed,update=update,motion=motion.tolist(),gt=item['gt'].tolist(),metrics=metrics,provenance=metadata))
                guard.state['preview_samples']+=1;guard.state['decodes']+=1;guard.check()
            text,embedding=embeddings(features);np.testing.assert_allclose(text,gt_text,atol=2e-5,rtol=2e-5)
            matching=np.linalg.norm(gt_text.astype(np.float64)-embedding.astype(np.float64),axis=-1)
            for payload,score in zip(payloads,matching):
                payload['metrics']['matching_score']=float(score)
                directory=Path(plan['analysis_directory'])/str(seed)/('MDM' if baseline else arm)/f'{update:04d}'
                directory.mkdir(parents=True,exist_ok=True);write(directory/(payload['motion_id']+'.json'),payload)
            rows=[dict(motion_id=p['motion_id'],metrics=p['metrics'],source=p['provenance']['source']) for p in payloads]
            keys=rows[0]['metrics'];means={k:float(np.mean([r['metrics'][k] for r in rows if r['metrics'][k] is not None])) if any(r['metrics'][k] is not None for r in rows) else None for k in keys}
            return dict(rows=rows,means=means,valid_n=4,checkpoint=checkpoint_identity,case_directory=str(directory.relative_to(Path(plan['analysis_directory']))))
        baseline=None
        for update in plan['checkpoint_updates']:
            if update:
                for m in models.values():same_zero_bias_training(m['model'])
                guard.state['phase']='training';guard.publish()
                for offset in range((update-plan['checkpoint_interval'])*16,update*16,16):
                    group=schedule[offset:offset+16]
                    for arm,m in models.items():
                        guard.state['active_arm']=arm;m['optimizer'].zero_grad(set_to_none=True);losses=[];noise_hashes=[]
                        for row in group:
                            item=with_sensor_config(data[row['motion_id']],arm);x0,y=batch_inputs([item],[row],'cuda:0')
                            y['text_embed']=torch.where(y['text_condition_present'][None,:,None],texts[row['motion_id']],0)
                            y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm],seed=row['encoder_seed']);y['imu_control_mode']=ARMS[arm]
                            noise=np.random.RandomState(row['noise_seed']).standard_normal(tuple(x0.shape)).astype(np.float32);noise_hashes.append(array_sha(noise))
                            t=torch.tensor([row['timestep']],device='cuda:0');xt=m['diffusion'].q_sample(x0,t,noise=torch.from_numpy(noise).to('cuda:0'))
                            prediction=m['model'](xt,m['diffusion']._scale_timesteps(t),y=y)
                            loss=(prediction-x0).square().mean()
                            if prediction.dtype!=torch.float32 or not torch.isfinite(loss):raise FloatingPointError('Training loss')
                            if loss.requires_grad:(loss/16).backward()
                            losses.append(float(loss.detach()));guard.bump('training_exposures')
                        norm=torch.nn.utils.clip_grad_norm_(m['parameters'],1.)
                        if not torch.isfinite(norm):raise FloatingPointError('Gradient')
                        m['optimizer'].step();guard.state['updates'][arm]+=1
                        logs[arm].write(json.dumps(dict(sensor_config=arm,update=guard.state['updates'][arm],epoch=group[0]['epoch'],first_exposure=group[0]['exposure'],
                            last_exposure=group[-1]['exposure'],loss=float(np.mean(losses)),clip_norm=float(norm),per_sequence_mse=losses,noise_sha256=noise_hashes))+'\n')
                    if guard.state['updates']['head_wrists']%50==0:
                        for stream in logs.values():stream.flush()
                        guard.publish();print('seed',seed,'paired updates',guard.state['updates'],'phase training',flush=True)
            point=dict(seed=seed,update=update,sequence_exposures_per_arm=update*16,validation={},methods={},checkpoints={})
            for arm,m in models.items():
                point['checkpoints'][arm]=checkpoint(m['model'],m['encoder'],m['controlled'],m['optimizer'],plan,plan_path,seed,arm,update,output,m['frozen'],guard)
                point['validation'][arm]=validate(arm,update)
            previous,reference=reference_point(plan,seed,update)
            if update==0:
                for split in ('train','val'):
                    assert all(point['validation'][arm][split]==previous['validation']['absolute'][split] for arm in ARMS), 'Nonzero initial effect'
            else:
                for arm in ARMS:point['methods'][arm]=generate(arm,update,point['checkpoints'][arm])
            point['methods'].update(reference)
            if plan['stage']=='formal':point['validation']['head']=previous['validation']['absolute']
            point_path=output/f'point-{update:04d}.json';write(point_path,point)
            directory=Path(plan['analysis_directory']);public_path=directory/str(seed)/f'point-{update:04d}.json';write(public_path,point)
            live=read(directory/'live.json');live['points'].append(dict(seed=seed,update=update,path=str(public_path.relative_to(directory)),
                validation=point['validation'],methods={a:dict(means=v['means'],valid_n=v['valid_n'],case_directory=v['case_directory']) for a,v in point['methods'].items()},
                checkpoints=point['checkpoints']));write(directory/'live.json',live)
            guard.publish();print('published seed',seed,'update',update,'validation',point['validation'],flush=True)
        for stream in logs.values():stream.flush()
        expected=plan['counts_per_pair']
        for key in expected:
            if guard.state[key]!=expected[key]:raise ValueError('Incomplete '+key)
        if guard.state['mdm_preview_calls']!=plan['counts_per_pair']['mdm_preview_calls']:raise ValueError('Incomplete sampling forwards')
        if guard.state['preview_samples']!=plan['counts_per_pair']['preview_samples']:raise ValueError('Incomplete previews')
        if guard.state['updates']!={a:plan['updates_per_arm'] for a in ARMS}:raise ValueError('Incomplete paired updates')
        guard.state.update(status='completed',phase='completed',frozen_parameters_verified=True,adapter_bias_frozen_zero=True);guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.persist()
        live=read(Path(plan['analysis_directory'])/'live.json');live.update(status='failed',progress=guard.state);write(Path(plan['analysis_directory'])/'live.json',live)
        raise
    finally:
        for stream in logs.values():stream.close()
        for m in models.values():m['handles'].remove()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
