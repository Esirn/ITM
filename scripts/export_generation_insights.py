#!/usr/bin/env python3
"""Bounded CPU export: frozen21 embedding populations and two full motion diagnostics."""
import argparse
from pathlib import Path
import time

import numpy as np

from itm.models.mdm_correction import ROOT,artifact,verify,read
from run_expanded_canonical_training import write
from generation_insights_metrics import fid_components,fit_gt_pca,temporal_signals


def export(output,protocol):
    if output.exists() or protocol.exists():raise FileExistsError('Fresh insight identity required')
    start=time.monotonic();deadline=start+180;output.mkdir(parents=True);protocol.mkdir(parents=True)
    plan_path=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json';plan=read(plan_path)
    run=ROOT/'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1'
    public=Path(plan['analysis_directory']);examples=plan['examples'];ids=[r['motion_id'] for r in examples]
    inputs=[artifact(run/j['id']/'artifacts/pass.json') for j in plan['jobs']]
    inputs += [read(verify(p))['embeddings'] for p in inputs]
    protected=[artifact(public/f) for f in ('summary.json','audit.json','live.json','paired_analysis.json','decision_pending.json')]
    for mid in ('012696','014437'):
        inputs.append(next(r['input'] for r in examples if r['motion_id']==mid))
    write(protocol/'plan.json',dict(version='generation-insights-v1',sampling_plan=artifact(plan_path),inputs=inputs,
        protected=protected,source_order=ids,PCA='Fit first2 axes to all157GT motion embeddings only; project outputs without refitting; display only, never recompute FID in2D.',
        event_sources=['012696','014437'],event_proxies=dict(height_prominence_m=.15,minimum_separation_s=.4,peak_is_not_kick_count=True,temporal_warping=False),
        budget=dict(seconds=180,embedding_populations=21,generated_motion_arrays=42,GT_motion_arrays=2,generator_forwards=0,training_updates=0),
        code=[artifact(Path(__file__)),artifact(ROOT/'scripts/generation_insights_metrics.py'),artifact(ROOT/'tests/test_generation_insights.py')]))
    first=read(verify(inputs[0]));with_embeddings=np.load(verify(first['embeddings']))
    gt=with_embeddings['GT'].copy();text=with_embeddings['text'].copy();with_embeddings.close()
    center,axes,variance=fit_gt_pca(gt);gt_matching=np.linalg.norm(text.astype(float)-gt.astype(float),axis=-1)
    dataset_sources={r['motion_id']:r for r in examples};views={};decomposition=[];metric_replays=0
    for j in plan['jobs']:
        if time.monotonic()>deadline:raise TimeoutError('Insight export deadline')
        result=read(run/j['id']/'artifacts/pass.json')
        with np.load(verify(result['embeddings'])) as z:
            assert z['ids'].tolist()==ids;np.testing.assert_array_equal(z['GT'],gt);np.testing.assert_array_equal(z['text'],text)
            generated=z['generated'].copy()
        parts=fid_components(gt,generated)
        assert np.isclose(parts['total'],result['metrics']['FID_fullbody']['mean'],rtol=0,atol=1e-10)
        decomposition.append(dict(**{k:j[k] for k in ('id','arm','training_seed','sampling_seed')},**parts))
        coordinates=(generated.astype(float)-center)@axes.T
        own_ranks=np.zeros(157,dtype=int);retrieval={}
        for group in plan['retrieval']['groups']:
            candidates=group['candidates'];n=group['query_count']
            distances=np.linalg.norm(text[candidates[:n],None].astype(float)-generated[candidates][None].astype(float),axis=-1)
            orders=np.argsort(distances,axis=-1,kind='stable')
            for local,index in enumerate(candidates[:n]):
                own_ranks[index]=int(np.flatnonzero(orders[local]==local)[0]+1)
                retrieval[ids[index]]=[dict(motion_id=ids[candidates[k]],distance=float(distances[local,k]),
                    is_paired_source=candidates[k]==index) for k in orders[local,:3]]
        points=[]
        for i,row in enumerate(result['rows']):
            mid=row['motion_id'];assert mid==ids[i]
            score=float(np.linalg.norm(text[i].astype(float)-generated[i].astype(float)))
            assert abs(score-row['metrics']['matching_score'])<1e-10
            assert own_ranks[i]==row['metrics']['retrieval_rank_32candidate'];metric_replays+=1
            points.append(dict(motion_id=mid,x=float(coordinates[i,0]),y=float(coordinates[i,1]),
                head_relative_cm=row['metrics']['observed_relative_position_mean_m']*100,
                head_world_cm=row['metrics']['head_or_wrists_position_joint_proxy_m']*100,matching=score,
                GT_matching=float(gt_matching[i]),matching_minus_GT=score-float(gt_matching[i]),rank=int(own_ranks[i]),nearest=retrieval[mid]))
        views[j['id']]=dict(arm=j['arm'],training_seed=j['training_seed'],sampling_seed=j['sampling_seed'],points=points)
    gt_coords=(gt.astype(float)-center)@axes.T
    write(output/'semantics.json',dict(version='generation-insights-v1',sources=[dict(motion_id=r['motion_id'],caption=r['caption'],source_group_id=r['source_group_id']) for r in examples],
        PCA=dict(fit='GT only',dimensions=512,axes=2,explained_variance=variance.tolist(),projection_is_not_FID=True),
        GT=[dict(motion_id=mid,x=float(gt_coords[i,0]),y=float(gt_coords[i,1]),matching=float(gt_matching[i])) for i,mid in enumerate(ids)],
        views=views,FID=decomposition,conditional_multimodality=None))
    event_rows=[]
    for mid in ('012696','014437'):
        r=dataset_sources[mid]
        with np.load(verify(r['input'])) as z:truth=z['gt'].copy();timestamps=z['timestamps'].copy()
        packets={'GT':dict(arm='GT',training_seed=None,sampling_seed=None,**temporal_signals(truth,truth))}
        for j in plan['jobs']:
            result=read(run/j['id']/'artifacts/pass.json');row=next(row for row in result['rows'] if row['motion_id']==mid)
            with np.load(verify(row['source'])) as z:motion=z['motion'][0].copy()
            packet=dict(arm=j['arm'],training_seed=j['training_seed'],sampling_seed=j['sampling_seed'],**temporal_signals(motion,truth))
            packets[j['id']]=packet;event_rows.append(dict(motion_id=mid,job=j['id'],**packet['diagnostics']))
        write(output/'events'/(mid+'.json'),dict(motion_id=mid,caption=r['caption'],timestamps=timestamps.tolist(),packets=packets,
            scope='Joint-height and timing diagnostics only, not certified action counts or real-device sensor trajectories.'))
    write(output/'event_metrics.json',event_rows)
    feedback=dict(status='user_qualitative_feedback_recorded',dataset_or_formal_metric_unchanged=True,
        observations=[dict(motion_id='001539',user_observation='全身动作幅度不大，头部更小，两方法差异不明显',scope='source-level general observation'),
            dict(motion_id='012696',user_observation='IMU方法明显好于MDM；绝对优于差分；部分生成存在重复踢腿，不适合作成功展示',scope='No exact training/sampling identity supplied for duplicate kicks'),
            dict(motion_id='014437',user_observation='IMU改善蹲跳时机幅度节奏；部分有早蹲；训练第一种子、采样第三次更适合展示',
                training_seed=20261012,sampling_seed=20261114,original_user_sampling_ids=[20261012,20261013,20261014],
                interpretation='User wrote20261012/13/14 for sampling. Actual frozen sampling IDs20261112/13/14; first/second/third mapping recorded as an assumption, not explicit confirmation.',
                presentation_candidate=True,selection_after_viewing=True,never_replaces_aggregate=True)],
        development_direction='Continue existing absolute mainline; retain delta ablation and all checkpoints; no explicit deletion instruction.',
        causal_limits='Shared errors may reflect prior, caption ambiguity, adapters or guidance. No claim that all repetition is caused by backbone.')
    write(output/'user_feedback.json',feedback)
    write(output/'manifest.json',dict(status='completed',source_population=157,training_seeds=plan['training_seeds'],sampling_seeds=plan['sampling_seeds'],
        views=21,embedding_metric_replays=metric_replays,event_sources=['012696','014437'],generated_motion_arrays=42,
        sampler_steps=1000,step_scope='Full trained1000-step DDPM, not a reduced-step sampler.',feedback=feedback,
        facts=dict(MDM_FID=.8560334153069581,absolute_FID=2.0179082123697394,delta_FID=.9649008041570507),
        claims=['Control metrics test observed motion retention. Semantic retrieval tests broad language compatibility, not exact event count or timing.',
            'FID describes mean/covariance of the whole512-dimensional population; cannot score one clip or certify physical realism.',
            'Diversity across different conditions is not conditionalMultimodality; official32x10 remains uncomputed.',
            'Two diagnostic sources and post-view presentation candidate do not replace full157-source results.']))
    for a in protected:verify(a)
    write(protocol/'audit.json',dict(status='passed',embedding_populations=21,metric_replays=metric_replays,generated_motion_arrays=42,GT_motion_arrays=2,
        original_results_unchanged=True,training_updates=0,generator_forwards=0,elapsed_seconds=time.monotonic()-start,
        outputs=[artifact(p) for p in sorted(output.rglob('*.json'))]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True)
    a=p.parse_args();export(a.output.resolve(),a.protocol.resolve())
