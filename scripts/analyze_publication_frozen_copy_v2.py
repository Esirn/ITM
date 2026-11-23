#!/usr/bin/env python3
"""Independent ControlNet-baseline audit; no generator or training calls.

The observer never trains, samples, selects checkpoints, or changes the queue.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from itm.models.mdm_correction import artifact, read, verify, array_sha
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from itm.metrics.humanml_semantics import evaluator_features, padded_motion, restore_embedding_order
from analyze_head_condition_contribution import quality_proxy
from evaluate_head_semantics import load_evaluator
from run_expanded_canonical_training import ROOT, write


def audit_and_analyze(plan_path,run,output,partial=False):
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(2);start=time.monotonic()
    plan=read(plan_path);queue=read(run/'queue_status.json');public=Path(plan['analysis_directory'])
    live=read(public/'live.json');points=list(live['points'])
    if not partial:
        assert queue['status']=='completed' and len(queue['completed_pairs'])==len(plan['seeds'])
        assert {(p['seed'],p['update']) for p in points}=={(s['seed'],u) for s in plan['seeds'] for u in plan['checkpoint_updates']}
    assert points and len({(p['seed'],p['update']) for p in points})==len(points)
    for item in plan['expected_artifacts']+plan['input_artifacts']:verify(item)
    dataset=read(verify(plan['dataset']));records={r['motion_id']:r for r in dataset['records']}
    validation=read(verify(plan['validation']))
    mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
    previews=plan['previews'];gt={};contacts={};source_groups={};rows=[];curves=[];random_ids={};scalar_replays=0
    for r in previews:
        with np.load(verify(r['input'])) as z:
            gt[r['motion_id']]=z['gt'].copy();raw=z['motion']*std+mean
            contacts[r['motion_id']]=np.rint(raw[:,-4:]).astype(bool)
    for public_point in points:
        point=read(public/public_point['path']);seed,update=point['seed'],point['update']
        assert all(point[k]==public_point[k] for k in ('seed','update','checkpoints'))
        assert point['head_exposures_per_arm']==update*16
        for arm in ('frozen_copy',):
            ckpt=point['checkpoints'][arm];verify(ckpt)
            validation_rows=read(verify(point['validation'][arm]['rows']))
            assert len(validation_rows)==1140
            for actual,expected in zip(validation_rows,validation):assert all(actual[k]==v for k,v in expected.items())
            for split in ('train','val'):
                value=float(np.mean([r['mse'] for r in validation_rows if r['split']==split]))
                assert value==point['validation'][arm][split]
            curves.append(dict(seed=seed,arm=arm,update=update,head_exposures=update*16,train_MSE=point['validation'][arm]['train'],
                val_MSE=point['validation'][arm]['val'],validation_rows=point['validation'][arm]['rows'],checkpoint=ckpt))
        if 'absolute' in point['validation']:
            curves.append(dict(seed=seed,arm='absolute',update=update,head_exposures=update*16,
                train_MSE=point['validation']['absolute']['train'],val_MSE=point['validation']['absolute']['val']))
        if 'controlnet' in point['validation']:
            curves.append(dict(seed=seed,arm='controlnet',update=update,head_exposures=update*16,
                train_MSE=point['validation']['controlnet']['train'],val_MSE=point['validation']['controlnet']['val']))
        for arm,method in point['methods'].items():
            assert len(method['rows'])==method['valid_n']==4
            assert {r['motion_id'] for r in method['rows']}=={r['motion_id'] for r in previews}
            for k,value in method['means'].items():
                values=[r['metrics'][k] for r in method['rows'] if r['metrics'][k] is not None]
                assert value==(float(np.mean(values)) if values else None)
            signature=tuple(verify(r['source']) for r in method['rows'])
            if signature not in source_groups:source_groups[signature]=method
            for row in method['rows']:
                mid=row['motion_id'];path=verify(row['source']);metadata=read(path.with_suffix('.json'))
                assert metadata['input']==records[mid]['input'] and metadata['sample_seed']==20261112
                if arm=='frozen_copy':assert metadata['checkpoint']==point['checkpoints'][arm] and metadata['update']==update and metadata['seed']==seed
                random=metadata['random_plans'][0]
                encoded=json.dumps(random['noise_draws'],sort_keys=True,separators=(',',':')).encode()
                assert hashlib.sha256(encoded).hexdigest()==random['random_plan_id'] and len(random['noise_draws'])==1000
                if mid in random_ids:assert random_ids[mid]==random['random_plan_id']
                else:random_ids[mid]=random['random_plan_id']
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['gt'][0],gt[mid]);assert z['frame_mask'].all()
                    motion=z['motion'][0].copy()
                metrics=evaluate_motion(motion,gt[mid],'head');metrics.update(evaluate_sensor_relative(motion,gt[mid],'head'))
                metrics={k:v for k,v in metrics.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
                metrics.update(quality_proxy(motion,contacts[mid]))
                for k,v in metrics.items():
                    assert row['metrics'][k]==v,(seed,update,arm,mid,k,row['metrics'][k],v)
                    scalar_replays+=1
                page=read(public/method['case_directory']/(mid+'.json'))
                assert page['metrics']==row['metrics']
                np.testing.assert_array_equal(np.asarray(page['motion']),motion);np.testing.assert_array_equal(np.asarray(page['gt']),gt[mid])
                rows.append(dict(seed=seed,arm=arm,update=update,motion_id=mid,metrics=row['metrics'],source=row['source']))
    # Re-run only the small official CPU evaluator, never the generator.
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
    caption_lengths=np.array([r['caption_length'] for r in previews]);lengths=np.array([r['frames'] for r in previews])
    words=np.stack([np.stack([vectorizer[t][0] for t in r['tokens']]).astype(np.float32) for r in previews])
    positions=np.stack([np.stack([vectorizer[t][1] for t in r['tokens']]).astype(np.float32) for r in previews])
    caption_order=np.argsort(caption_lengths)[::-1].copy();motion_order=np.argsort(lengths[caption_order])[::-1].copy()
    eval_mean,eval_std=[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    batches=0;parity=0.
    for paths,method in source_groups.items():
        features=[]
        for path,r in zip(paths,previews):
            assert path.stem==r['motion_id']
            with np.load(path) as z:feature=z['normalized_humanml263'][0,:,0].T
            features.append(padded_motion(evaluator_features(feature,mean,std,eval_mean,eval_std),r['frames']))
        with torch.inference_mode():
            text,motion=evaluator.get_co_embeddings(torch.from_numpy(words[caption_order]),torch.from_numpy(positions[caption_order]),
                torch.from_numpy(caption_lengths[caption_order]),torch.from_numpy(np.stack(features)[caption_order]),torch.from_numpy(lengths[caption_order]))
        text,motion=[restore_embedding_order(v.numpy(),caption_order,motion_order) for v in (text,motion)]
        score=np.linalg.norm(text.astype(np.float64)-motion.astype(np.float64),axis=-1)
        for actual,row in zip(score,method['rows']):
            error=abs(float(actual)-row['metrics']['matching_score']);parity=max(parity,error);assert error<5e-6
        batches+=1
    log_checks=[];states=[]
    for seed_plan in plan['seeds']:
        seed=seed_plan['seed'];directory=run/str(seed)/'artifacts'
        if not directory.exists():continue
        state=read(run/str(seed)/'worker_status.json');states.append(state)
        if not partial:assert state['status']=='completed' and state['updates']==dict(frozen_copy=plan['updates_per_arm'])
        init=read(directory/'initialization_check.json');assert init['copied_pretrained_layers_identical'] and init['frozen_bias']
        assert init['trainable_parameters']['frozen_copy']==8967168 and init['copied_layer_trainable_parameters']==0
        assert init['copied_layer_train_mode']
        values=[json.loads(line) for line in (directory/'frozen_copy-updates.jsonl').read_text().splitlines()]
        if not partial:assert len(values)==plan['updates_per_arm']
        old_run=ROOT/'outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1'
        old_values=[json.loads(line) for line in (old_run/str(seed)/'artifacts/absolute-updates.jsonl').read_text().splitlines()]
        for a,b in zip(values,old_values):
            assert all(a[k]==b[k] for k in ('update','epoch','first_exposure','last_exposure','noise_sha256'))
            assert len(a['per_sequence_mse'])==16 and all(np.isfinite(a['per_sequence_mse']))
        log_checks.append(dict(seed=seed,updates_checked=len(values),paired_noise_arrays_checked=len(values)*16))
        if not partial:
            ckpt=torch.load(directory/'frozen_copy'/f"checkpoint-{plan['updates_per_arm']:04d}.pt",map_location='cpu',weights_only=True)
            assert ckpt['checkpoint_schema']=='publication-frozen-copy-imu-v1'
            assert ckpt['plan']==artifact(plan_path) and ckpt['dataset']==plan['dataset'] and ckpt['updates']==plan['updates_per_arm']
            assert ckpt['control_config']['reference_mode']=='none'
            assert ckpt['adapter_bias_frozen_zero'] and ckpt['frozen_parameters_verified']
            assert ckpt['imu_normalization']==dataset['normalization']
            assert all(torch.count_nonzero(v).item()==0 for k,v in ckpt['adapters'].items() if k.endswith('.bias'))
            assert torch.count_nonzero(ckpt['input_projection']['bias']).item()==0
            assert any(torch.count_nonzero(v).item()>0 for k,v in ckpt['adapters'].items() if k.endswith('.weight'))
            initial=torch.load(verify(seed_plan['initial']),map_location='cpu',weights_only=True)
            assert any(not torch.equal(v,initial['imu_encoder'][k]) for k,v in ckpt['imu_encoder'].items())
            original_model=torch.load(verify(plan['common']['backbone']),map_location='cpu',weights_only=True)
            assert all(torch.equal(v,original_model['seqTransEncoder.layers.'+k]) for k,v in ckpt['control_layers'].items())
            assert ckpt['copied_layers_frozen'] and ckpt['branch_train_dropout_unchanged']
    summaries=[]
    for arm in ('frozen_copy',):
        finals=[p for p in points if arm in p['methods'] and p['update']==plan['updates_per_arm']]
        if not finals:continue
        metrics={}
        for key in finals[0]['methods'][arm]['means']:
            values=[p['methods'][arm]['means'][key] for p in finals if p['methods'][arm]['means'][key] is not None]
            metrics[key]=dict(mean=float(np.mean(values)) if values else None,training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None,
                valid_training_seeds=len(values),source_count_per_seed=4,sampling_repeats=1)
        summaries.append(dict(arm=arm,training_seeds=[p['seed'] for p in finals],update=plan['updates_per_arm'],metrics=metrics,
            train_MSE=[p['validation'][arm]['train'] for p in finals],val_MSE=[p['validation'][arm]['val'] for p in finals]))
    output.mkdir(parents=True);write(output/'rows.json',rows);write(output/'curves.json',curves);write(output/'final_seed_summary.json',summaries)
    columns=['seed','arm','update','motion_id']+sorted(rows[0]['metrics'])
    with (output/'per_source.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for r in rows:writer.writerow(dict(**{k:r[k] for k in columns if k in r},**r['metrics']))
    result=dict(status='passed_partial_checkpoint_audit' if partial else 'passed',plan=artifact(plan_path),queue=artifact(run/'queue_status.json'),
        completed_public_points=len(points),public_rows=len(rows),unique_generated_arrays=4*len(source_groups),
        scalar_metric_replays=scalar_replays,paired_training_log_checks=log_checks,
        compute=[dict(**read(run/str(p['seed'])/'artifacts/initialization_check.json'),
                      elapsed_seconds=read(run/str(p['seed'])/'worker_status.json')['elapsed_seconds'],
                      phase_seconds=read(run/str(p['seed'])/'worker_status.json')['phase_seconds'],
                      peak_allocated_bytes=read(run/str(p['seed'])/'worker_status.json')['peak_allocated_bytes']) for p in plan['seeds']],
        official_CPU_evaluator_batches=batches,matching_max_abs_replay_error=parity,
        three_training_seeds_complete=not partial and plan['stage']=='formal',implementation_probe=plan['stage']=='probe',full_population_sampling_complete=False,FID=None,R_precision=None,conditional_Multimodality=None,
        random_groups_fixed_across_models_seeds_checkpoints=True,generated_model_forwards=0,new_generations=0,
        elapsed_seconds=time.monotonic()-start,code=artifact(Path(__file__)),interpretation='ControlNet-style task adaptation; fixed four-source diagnostics, not a full-population result.')
    write(output/'audit.json',result)
    if not partial:
        plots(output,curves,points);report(output,plan,summaries,states)
        live=read(public/'live.json');live['summary']='completion_summary.json';live['completion_analysis_status']='passed'
        write(public/'completion_summary.json',dict(audit=result,final_seed_summary=summaries,
            report=artifact(output/'report.md'),curves=artifact(output/'training_curves.png'),per_source_csv=artifact(output/'per_source.csv')))
        write(public/'live.json',live)
    print({k:result[k] for k in ('status','completed_public_points','unique_generated_arrays','scalar_metric_replays','matching_max_abs_replay_error')},flush=True)
    return result


def plots(output,curves,points):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,seed in enumerate(sorted({r['seed'] for r in curves})):
        for arm,style in (('frozen_copy','-'),('controlnet','--'),('absolute',':')):
            values=sorted((r for r in curves if r['seed']==seed and r['arm']==arm),key=lambda r:r['update'])
            x=[r['update'] for r in values]
            for axis,key in ((axes[0,0],'train_MSE'),(axes[0,1],'val_MSE')):axis.plot(x,[r[key] for r in values],style,label=f'{seed} {arm}')
            ps=sorted((p for p in points if p['seed']==seed and arm in p['methods']),key=lambda p:p['update'])
            for axis,key in ((axes[1,0],'observed_relative_position_mean_m'),(axes[1,1],'observed_relative_jerk_mean_m_s3')):
                axis.plot([p['update'] for p in ps],[p['methods'][arm]['means'][key] for p in ps],style,label=f'{seed} {arm}')
    for ax,title in zip(axes.flat,['Fixed train denoising MSE (128sources ×4timesteps)','Fixed val denoising MSE (157sources ×4timesteps)','Four-source preview head position (m)','Four-source preview head jerk (m/s³)']):
        ax.set_title(title);ax.set_xlabel('Optimizer updates per arm');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('ControlNet-style baseline | fixed budget | previews do not select weights')
    fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/('training_curves.'+suffix),dpi=160)
    plt.close(fig)


def report(output,plan,summaries,states):
    lines=['# 冻结复制层候选：实现核验' if plan['stage']=='probe' else '# 冻结复制层候选：三种子训练完成','',
        f"本步每种子{plan['updates_per_arm']}更新、{plan['updates_per_arm']*16}次单头实例曝光；冻结MDM／CLIP，复制8层保持预训练权重不变，只训练IMU编码与零连接。",'',
        '相同train／val、优化器、文本缓存、IMU初始编码器、顺序、扩散时间步、噪声、条件dropout及验证计划；复制层可训练性为唯一结构因素；不以训练参数少直接推断FLOPs。',
        '', '固定四来源、一次采样重复；全部预览保留。不能据此计算标准FID、R-precision或条件Multimodality。',
        '', '| 方法 | 训练种子数 | 头部相对位置m | 头部相对速度m/s | 相对jerk m/s³ | Matching |', '| --- | --- | --- | --- | --- | --- |']
    for s in summaries:
        def value(key):
            r=s['metrics'][key];sd=r['training_seed_std']
            return f"{r['mean']:.6f}"+(f" ± {sd:.6f}" if sd is not None else ' (单种子核验)')
        lines.append('| '+s['arm']+' | '+str(len(s['training_seeds']))+' | '+' | '.join(value(k) for k in
            ('observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','observed_relative_jerk_mean_m_s3','matching_score'))+' |')
    lines+=['', f"训练实例曝光合计{sum(s['training_exposures'] for s in states)}；新预览{sum(s['preview_samples'] for s in states)}；峰值显存{max(s['peak_allocated_bytes'] for s in states)/1024**2:.1f}MiB。",
        '', *plan['scientific_limits'], '', '[前端](http://10.21.22.119:8001/static/frozen-copy-review.html'+('?stage=probe' if plan['stage']=='probe' else '')+')。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def observe(plan_path,run,output):
    plan=read(plan_path);public=Path(plan['analysis_directory'])
    status_path=public/'completion_observer.json'
    if status_path.exists():raise FileExistsError(status_path)
    start=time.monotonic();write(status_path,dict(status='waiting_for_training',plan=artifact(plan_path),code=artifact(Path(__file__)),
        poll_seconds=10,model_generations=0,deadline_seconds=plan['queue_budget']['absolute_seconds']+1200))
    try:
        while time.monotonic()-start<plan['queue_budget']['absolute_seconds']+1200:
            queue=read(run/'queue_status.json')
            if queue['status']=='failed':raise RuntimeError('Training queue failed: '+str(queue.get('failure')))
            if queue['status']=='completed':break
            time.sleep(10)
        else:raise TimeoutError('Completion observer deadline')
        write(status_path,dict(status='analyzing',queue=artifact(run/'queue_status.json'),code=artifact(Path(__file__))))
        result=audit_and_analyze(plan_path,run,output)
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_frozen_copy_frontend.cjs'),str(output/'browser')]
        if plan['stage']=='probe':command.append('--probe')
        completed=__import__('subprocess').run(command,cwd=ROOT,capture_output=True,text=True,timeout=300)
        (output/'browser.log').write_text(completed.stdout+completed.stderr)
        if completed.returncode:raise RuntimeError('Final browser audit failed '+str(completed.returncode))
        write(status_path,dict(status='completed',analysis=artifact(output/'audit.json'),browser=artifact(output/'browser/browser_check.json'),
            elapsed_seconds=time.monotonic()-start,code=artifact(Path(__file__)),training_queue_changed=False))
    except BaseException as error:
        write(status_path,dict(status='failed',failure=dict(type=type(error).__name__,message=str(error)),elapsed_seconds=time.monotonic()-start,training_queue_changed=False))
        live=read(public/'live.json');live['completion_analysis_status']='failed';live['completion_failure']=str(error)
        if read(run/'queue_status.json')['status']=='failed':live['status']='failed'
        write(public/'live.json',live);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    for action in ('analyze','observe'):
        p=sub.add_parser(action)
        for key in ('plan','run','output'):p.add_argument('--'+key,type=Path,required=True)
        if action=='analyze':p.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    if args.action=='observe':observe(args.plan.resolve(),args.run.resolve(),args.output.resolve())
    else:audit_and_analyze(args.plan.resolve(),args.run.resolve(),args.output.resolve(),args.partial)
