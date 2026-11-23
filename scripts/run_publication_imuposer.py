#!/usr/bin/env python3
"""Pinned official RNN head adaptation; complete20Hz clips, pose-only metrics."""
import argparse
import fcntl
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
from itm.models.publication_imuposer import load_official,head_features,masked_pose_loss,pose_metrics
from publication_head_full_metrics import metric_mean
from run_expanded_canonical_training import write
from itm_contended_gpu_preflight import preflight_gpu

OLD=ROOT/'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_frozen_copy_full_20261016_v1/plan.json'
VENDOR=ROOT/'outputs/itm_rework/vendor/imuposer_20261017_v2'
OFFICIAL=Path('/home/a200/0relatedworks/IMUPoser')
ARM='imuposer'


def snapshot():
    receipt=VENDOR/'snapshot.json'
    if receipt.exists():
        result=read(receipt)
        for pair in result['files']:verify(pair['copy'])
        return artifact(receipt)
    assert not VENDOR.exists();VENDOR.mkdir(parents=True)
    relative=['config.py','__init__.py','smpl/__init__.py','smpl/parametricModel.py','smpl/smpl_vert_segmentation.py',
              'math/__init__.py','math/general.py','math/angular.py','math/spatial.py','models/LSTMs/RNN.py']
    files=[]
    for name in relative:
        source=OFFICIAL/'src/imuposer'/name;dest=VENDOR/'imuposer'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest);files.append(dict(original=artifact(source),copy=artifact(dest)))
    for source,name in [(OFFICIAL/'LICENSE','LICENSE'),(OFFICIAL/'src/imuposer/models/LSTMs/IMUPoser_Model.py','reference/IMUPoser_Model.py')]:
        dest=VENDOR/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        files.append(dict(original=artifact(source),copy=artifact(dest)))
    write(receipt,dict(scope='Private local research snapshot; exact source copies, no external-workspace edits.',files=files))
    return artifact(receipt)


def aggregate(passes):
    if not passes:return {}
    keys=sorted({k for p in passes for k in p['metrics']});result={}
    for key in keys:
        values=[p['metrics'][key]['mean'] for p in passes if p['metrics'].get(key,{}).get('mean') is not None]
        result[key]=dict(mean=float(np.mean(values)) if values else None,
            training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None,
            valid_training_seeds=len(values),deterministic=True,models=len(passes))
    return {ARM:result}


def prepare(output,stage):
    public=ROOT/f'outputs/itm_rework/analysis/publication-imuposer-{stage}-20261017-v2'
    if output.exists() or public.exists():raise FileExistsError('Fresh protocol and public identity required')
    old,full=read(OLD),read(FULL);vendor=snapshot();snap=read(verify(vendor))
    admission=ROOT/'outputs/itm_rework/protocol/publication_imuposer_interface_20261016_v1/audit.json'
    audit=read(admission);assert audit['status']=='passed_cpu_interface_only'
    body=next(a for a in audit['official_files'] if a['path'].endswith('.pkl'));verify(body)
    for a in audit['official_files']:verify(a)
    updates=64 if stage=='probe' else 8000;seeds=old['seeds'][:1] if stage=='probe' else old['seeds']
    probe=ROOT/'outputs/itm_rework/analysis/publication-imuposer-probe-20261017-v2/completion_delivery.json'
    if stage=='formal':assert read(probe)['status']=='passed'
    files=[Path(__file__),ROOT/'src/itm/models/publication_imuposer.py',ROOT/'tests/test_publication_imuposer.py',
           ROOT/'scripts/observe_publication_imuposer.py',ROOT/'scripts/check_publication_imuposer_frontend.cjs',
           ROOT/'scripts/run_imuposer_pipeline.py',ROOT/'src/itm/demo/static/imuposer-review.html',ROOT/'src/itm/demo/static/imuposer-review.js']
    references=Path(full['analysis_directory']);direct=ROOT/'outputs/itm_rework/analysis/publication-direct-formal-20261016-v1'
    for r in (references,direct):assert read(r/'completion_delivery.json')['status']=='passed'
    expected=old['expected_artifacts']+[artifact(p) for p in files]+[vendor,body,artifact(admission),artifact(OLD),artifact(FULL),
        artifact(references/'completion_delivery.json'),artifact(direct/'completion_delivery.json'),artifact(references/'live.json'),artifact(direct/'live.json')]
    expected += [p['copy'] for p in snap['files']]
    for a in expected+old['input_artifacts']:verify(a)
    output.mkdir(parents=True);public.mkdir(parents=True);torch.set_num_threads(2)
    RNN,math,body_cpu=load_official(VENDOR,verify(body),'cpu');initial=[]
    for row in seeds:
        torch.manual_seed(row['seed']);model=RNN(12,144,512);assert model.rnn.dropout==0 and model.dropout.p==.2
        parameters=sum(p.numel() for p in model.parameters());assert parameters==10656400
        path=output/f'initial-{row["seed"]}.pt';torch.save(model.state_dict(),path)
        initial.append(dict(seed=row['seed'],initial=artifact(path),schedule=row['schedule']))
    validation=sorted({r['motion_id'] for r in read(verify(old['validation']))});assert len(validation)==285
    plan=dict(version='publication-official-imuposer-v1',stage=stage,dataset=old['dataset'],seeds=initial,updates=updates,batch_size=16,
        checkpoint_interval=64 if stage=='probe' else 800,checkpoints=[0,64] if stage=='probe' else list(range(0,8001,800)),
        validation_ids=validation,preview_ids=['001539','002137','014437','012696'],examples=full['examples'],
        snapshot=vendor,snapshot_directory=str(VENDOR),body_asset=body,parameters=parameters,
        optimizer=dict(lr=3e-4,betas=[.9,.999],eps=1e-8,weight_decay=0),gradient_clip=None,
        source='Exact official RNN(12,144,512),2-layer bidirectional LSTM; input dropout0.2, interlayer dropout0. No official pretrained weights used.',
        adaptation='Only head12 selected; full20Hz clips, source-disjoint data, batch16, masked equal-clip6D+24joint MSE and fixed8000 updates. Original loader25Hz/windows and padded reduction are not reused.',
        shape_policy='Official mean male SMPL shape for training loss and primary decoding, both predicted and target FK in loss; source beta never enters network or primary decoder. Source-shaped GT is retained as delivered for evaluation.',
        no_root_translation=True,deterministic=True,GT_translation_input=False,reference_full_plan=artifact(FULL),
        preferred_gpu_uuid=old['preferred_gpu_uuid'],analysis_directory=str(public),expected_artifacts=expected,input_artifacts=old['input_artifacts'],
        budget=dict(absolute_seconds=1200 if stage=='probe' else 14400,per_seed_seconds=1200 if stage=='probe' else 4800,
            memory_bytes=6*1024**3,training_updates=updates*len(seeds),head_exposures=updates*16*len(seeds),
            final_predictions=157*len(seeds),preview_predictions=(2 if stage=='probe' else 11)*4*len(seeds),
            first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['Official architecture adapted to this head-only20Hz/source-disjoint protocol; not a reproduction of official benchmark scores.',
            'Deterministic pose-only model. No GT root translation completion; world path/contact/floor/FID/Matching are unsupported, not zero.',
            'Mean male SMPL decoder; source-specific shape is not supplied. Mean-shape FK supervision and delivered source-shape GT evaluation are explicitly different.',
            'All displayed methods are root-centered in XYZ per frame; this page cannot assess root/world movement or squat root-height timing.',
            'Reference generative models use final8000 checkpoints and3 sampling repeats; direct models and IMUPoser predict once per source/seed.',
            'Fixed128train+157val loss curves; not diffusion-denoising loss, no best-val checkpoint selection.',
            'Full157 development val, not formaltest, subject holdout or certified physical sensor closure.'])
    if stage=='formal':plan['implementation_probe']=artifact(probe)
    refs=read(references/'live.json');direct_live=read(direct/'live.json');reference_summary=dict(refs['summary'])
    for arm in ('simple_text_imu','simple_imu_only'):reference_summary[arm]=direct_live['summary'][arm]
    roots=dict(refs['reference_roots'],frozen_copy='/analysis-assets/publication-frozen-copy-full-20261016-v1',
        simple_text_imu='/analysis-assets/publication-direct-formal-20261016-v1',simple_imu_only='/analysis-assets/publication-direct-formal-20261016-v1')
    for row in full['examples']:write(public/'GT'/(row['motion_id']+'.json'),read(references/'GT'/(row['motion_id']+'.json')))
    write(output/'plan.json',plan)
    write(public/'live.json',dict(title='步骤13 · 官方IMUPoser head架构适配'+(' · 实现核验' if stage=='probe' else ' · 三种子同预算训练'),stage=stage,
        status='prepared',plan=artifact(output/'plan.json'),examples=full['examples'],training_seeds=[s['seed'] for s in seeds],sampling_seeds=full['sampling_seeds'],
        reference_roots=roots,reference_summary=reference_summary,summary={},passes=[],training_points=[],progress=None,
        completed_samples=0,total_samples=plan['budget']['final_predictions'],notes=plan['scientific_limits']))
    print(dict(stage=stage,seeds=len(seeds),updates=updates,parameters=parameters,final_predictions=plan['budget']['final_predictions']),flush=True)


class Guard:
    def __init__(self,plan,context):
        self.plan,self.context=plan,context;self.start=time.monotonic()
        self.state=dict(status='running',phase='loading',seed=context['seed'],updates=0,training_exposures=0,
            model_forwards=0,validation_predictions=0,preview_predictions=0,final_predictions=0,peak_allocated_bytes=0)
        self.publish()
    def check(self):
        if time.monotonic()>self.context['deadline']:raise TimeoutError('IMUPoser worker deadline')
        if torch.cuda.is_initialized():
            peak=torch.cuda.max_memory_allocated();self.state['peak_allocated_bytes']=max(peak,self.state['peak_allocated_bytes'])
            if peak>self.plan['budget']['memory_bytes']:raise MemoryError('IMUPoser memory cap')
    def publish(self):
        self.state['elapsed_seconds']=time.monotonic()-self.start;write(self.context['status_path'],self.state)
        p=Path(self.plan['analysis_directory'])/'live.json';live=read(p);live['progress']=self.state;write(p,live)


def worker(plan_path,context_path,output):
    plan,ctx=read(plan_path),read(context_path);guard=Guard(plan,ctx)
    try:
        assert ctx['plan']==artifact(plan_path) and os.environ.get('CUDA_VISIBLE_DEVICES')==ctx['gpu_uuid']
        for a in plan['expected_artifacts']+plan['input_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        RNN,math,body=load_official(plan['snapshot_directory'],verify(plan['body_asset']),'cuda:0')
        dataset=read(verify(plan['dataset']));records={r['motion_id']:r for r in dataset['records']};data={}
        output.mkdir(parents=True,exist_ok=False)
        guard.state['phase']='target_preparation';guard.publish()
        with torch.inference_mode():
            for mid,r in records.items():
                with np.load(verify(r['input'])) as z:
                    rotation=z['canonical_local_rotation'].copy();gt=z['gt'].copy();features=head_features(z['acceleration'],z['orientation'])
                R=torch.from_numpy(rotation).to('cuda:0');pose=math.rotation_matrix_to_r6d(R).reshape(len(R),144)
                target_joint=body.forward_kinematics(R)[1]
                data[mid]=dict(features=features,rotation=rotation,gt=gt,pose=pose.cpu().numpy(),joints=target_joint.cpu().numpy())
                guard.check()
        seed_plan=next(s for s in plan['seeds'] if s['seed']==ctx['seed']);torch.manual_seed(ctx['seed']);model=RNN(12,144,512).to('cuda:0')
        model.load_state_dict(torch.load(verify(seed_plan['initial']),map_location='cpu',weights_only=True))
        optimizer=torch.optim.Adam(model.parameters(),**dict(plan['optimizer'],betas=tuple(plan['optimizer']['betas'])))
        schedule=[json.loads(line) for line in verify(seed_plan['schedule']).read_text().splitlines()]
        assert len(schedule)==128000 and all(records[r['motion_id']]['split']=='train' and records[r['motion_id']]['training_admissible'] for r in schedule)
        def batch(ids):
            lengths=np.array([len(data[mid]['features']) for mid in ids]);t=int(lengths.max());b=len(ids)
            x=np.zeros((b,t,12),np.float32);p=np.zeros((b,t,144),np.float32);j=np.zeros((b,t,24,3),np.float32)
            for i,mid in enumerate(ids):
                n=lengths[i];x[i,:n]=data[mid]['features'];p[i,:n]=data[mid]['pose'];j[i,:n]=data[mid]['joints']
            return [torch.from_numpy(a).to('cuda:0') for a in (x,p,j)],torch.from_numpy(lengths)
        def forward(x,lengths):
            guard.check();guard.state['model_forwards']+=1;prediction=model(x,lengths)[0]
            if not torch.isfinite(prediction).all():raise FloatingPointError('IMUPoser forward')
            return prediction
        def validation():
            model.eval();rows=[]
            with torch.inference_mode():
                for start in range(0,len(plan['validation_ids']),16):
                    ids=plan['validation_ids'][start:start+16];args,lengths=batch(ids);prediction=forward(args[0],lengths)
                    total,pose,joint=masked_pose_loss(prediction,args[1],args[2],lengths,math,body,per_clip=True)
                    values=torch.stack([total,pose,joint],dim=1).cpu().numpy()
                    for mid,v in zip(ids,values):rows.append(dict(motion_id=mid,split=records[mid]['split'],loss=float(v[0]),pose_mse=float(v[1]),joint_mse=float(v[2])))
                    guard.state['validation_predictions']+=len(ids)
            return dict(rows=rows,**{s:float(np.mean([r['loss'] for r in rows if r['split']==s])) for s in ('train','val')})
        def predict(mid,update,checkpoint,scope):
            model.eval();args,lengths=batch([mid]);before=time.monotonic()
            with torch.inference_mode():
                pose=forward(args[0],lengths)[0];rotation=math.r6d_to_rotation_matrix(pose).reshape(-1,24,3,3)
                joints=body.forward_kinematics(rotation)[1][:,:22];joints=joints-joints[:,:1]
            motion=joints.cpu().numpy();rotation=rotation.cpu().numpy();pose=pose.cpu().numpy();item=data[mid]
            assert np.allclose(motion[:,0],0,atol=1e-7)
            metrics=pose_metrics(motion,item['gt'],rotation,item['rotation'])
            path=output/scope/str(update)/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,rotation6D=pose,local_rotation=rotation,motion=motion[None],frame_mask=np.ones((1,len(motion)),bool))
            row=dict(arm=ARM,motion_id=mid,training_seed=ctx['seed'],sampling_seed=0,updates=update,input=records[mid]['input'],
                input_feature_sha256=array_sha(item['features']),source=artifact(path),checkpoint=checkpoint,metrics=metrics,deterministic=True,
                GT_translation_used=False,source_shape_used=False,mean_shape_decoder=True,forward_seconds=time.monotonic()-before)
            directory=Path('cases')/f'imuposer-{ctx["seed"]}-0' if scope=='final' else Path('previews')/str(ctx['seed'])/str(update)
            write(Path(plan['analysis_directory'])/directory/(mid+'.json'),dict(motion_id=mid,arm=ARM,motion=motion.tolist(),metrics=metrics,provenance=row))
            write(path.with_suffix('.json'),row);guard.state[scope+'_predictions']+=1
            return row,directory
        public=Path(plan['analysis_directory']);log=(output/'updates.jsonl').open('x');checkpoint=None
        for update in plan['checkpoints']:
            if update:
                guard.state['phase']='training';guard.publish();model.train()
                for offset in range((update-plan['checkpoint_interval'])*16,update*16,16):
                    group=schedule[offset:offset+16];ids=[r['motion_id'] for r in group];args,lengths=batch(ids);optimizer.zero_grad(set_to_none=True)
                    with torch.random.fork_rng(devices=[0]):
                        torch.manual_seed(group[0]['encoder_seed']^0x49504f53);prediction=forward(args[0],lengths)
                    loss,pose_loss,joint_loss=masked_pose_loss(prediction,args[1],args[2],lengths,math,body)
                    if not torch.isfinite(loss):raise FloatingPointError('IMUPoser loss')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'))
                    if not torch.isfinite(norm):raise FloatingPointError('IMUPoser gradient')
                    optimizer.step();guard.state['updates']+=1;guard.state['training_exposures']+=16
                    log.write(json.dumps(dict(update=offset//16+1,ids=ids,loss=float(loss.detach()),pose_mse=float(pose_loss.detach()),joint_mse=float(joint_loss.detach()),gradient_norm=float(norm)))+'\n')
                    if guard.state['updates']%50==0:log.flush();guard.publish();print(ctx['seed'],guard.state['updates'],flush=True)
            path=output/'checkpoints'/f'{update:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
            payload=dict(schema='publication-official-imuposer-v1',state_dict=model.state_dict(),seed=ctx['seed'],updates=update,head_exposures=update*16,
                plan=artifact(plan_path),dataset=plan['dataset'],snapshot=plan['snapshot'],mean_shape_decoder=True,root_translation=False)
            if update==plan['updates']:payload['optimizer']=optimizer.state_dict()
            torch.save(payload,path);checkpoint=artifact(path);guard.state['phase']='validation';guard.publish()
            result=validation();write(output/'validation'/f'{update:04d}.json',result)
            live=read(public/'live.json');live['training_points'].append(dict(seed=ctx['seed'],update=update,validation=dict(imuposer=dict(train=result['train'],val=result['val']))));write(public/'live.json',live)
            for mid in plan['preview_ids']:predict(mid,update,checkpoint,'preview')
            guard.publish()
        log.close();guard.state['phase']='final_evaluation';guard.publish();rows=[]
        for r in plan['examples']:
            row,directory=predict(r['motion_id'],plan['updates'],checkpoint,'final');rows.append(row)
            if len(rows)%10==0:guard.publish()
        result=dict(id=f'imuposer-{ctx["seed"]}-0',arm=ARM,training_seed=ctx['seed'],sampling_seed=0,rows=rows,metrics=metric_mean([r['metrics'] for r in rows]),case_directory=str(directory),deterministic=True)
        write(output/'pass.json',result);live=read(public/'live.json');live['passes'].append({k:v for k,v in result.items() if k!='rows'})
        live['summary']=aggregate(live['passes']);live['completed_samples']+=157;write(public/'live.json',live)
        assert guard.state['updates']==plan['updates'] and guard.state['training_exposures']==plan['updates']*16
        assert guard.state['final_predictions']==157 and guard.state['preview_predictions']==len(plan['checkpoints'])*4
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.publish();raise


def execute(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    for a in plan['expected_artifacts']:verify(a)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    run.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];done=[];uuid=plan['preferred_gpu_uuid'];public=Path(plan['analysis_directory'])
    def status(name,**extra):write(run/'queue_status.json',dict(status=name,plan=artifact(plan_path),completed_seeds=done,budget=plan['budget'],elapsed_seconds=time.monotonic()-start,**extra))
    status('running');live=read(public/'live.json');live['status']='running';write(public/'live.json',live)
    try:
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for s in plan['seeds']:
                directory=run/str(s['seed']);directory.mkdir();limit=min(deadline,time.monotonic()+plan['budget']['per_seed_seconds'])
                ctx=dict(plan=artifact(plan_path),seed=s['seed'],gpu_uuid=uuid,deadline=limit,status_path=str(directory/'worker_status.json'));write(directory/'execution.json',ctx)
                def check():
                    if time.monotonic()>limit:raise TimeoutError('IMUPoser parent deadline')
                preflight_gpu(uuid,evidence_dir=directory/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--context',str(directory/'execution.json'),'--output',str(directory/'artifacts')]
                with (directory/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    try:code=child.wait(timeout=max(1,limit-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                state=read(directory/'worker_status.json');assert code==0 and state['status']=='completed'
                done.append(dict(seed=s['seed'],status=artifact(directory/'worker_status.json')));status('running')
            status('completed');live=read(public/'live.json');live['status']='completed';write(public/'live.json',live)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));status('failed',failure=failure)
        live=read(public/'live.json');live.update(status='failed',failure=failure);write(public/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--output',type=Path,required=True);q.add_argument('--stage',choices=['probe','formal'],required=True)
    q=sub.add_parser('execute');q.add_argument('--plan',type=Path,required=True);q.add_argument('--run',type=Path,required=True)
    q=sub.add_parser('worker')
    for key in ('plan','context','output'):q.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output.resolve(),a.stage)
    elif a.action=='execute':execute(a.plan.resolve(),a.run.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
