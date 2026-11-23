"""Independent replays and complete32-source summaries for feedback candidates."""
import numpy as np
import torch
from itm.models.mdm_correction import read,verify,artifact
from itm.models.inertial_sampling_feedback_20261105 import representation_metrics,PARENTS
from itm.data.humanml_torch import recover_from_ric_torch
from transpose_sites_metrics_20261104 import metrics_for
from baseline_test_common_20261102 import summarize,source_effects
from run_publication_test_main import compact
from run_expanded_canonical_training import write


def load_data(plan):
    ds=read(verify(plan['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    data={}
    for ex in plan['examples']:
        with np.load(verify(ex['input'])) as z:data[ex['motion_id']]={k:z[k].copy() for k in ['motion','gt','imu','reference','timestamps','acceleration','orientation']}
        data[ex['motion_id']]['text']=ex['caption']
    return data,mean,std,read(verify(plan['calibration']))


def finish(plan,run,out,arm,rows,partial=False):
    from evaluate_head_semantics import load_evaluator
    from run_publication_injection_full_v2 import co_embeddings
    from publication_head_full_metrics import retrieval_scores
    data,mean,std,cal=load_data(plan);by_id={e['motion_id']:e for e in plan['examples']}
    features=[];scalar_replays=0
    for row in rows:
        mid=row['motion_id']
        with np.load(verify(row['source'])) as z:
            f=z['normalized_humanml263'][0,:,0].T.copy();m=z['motion'][0].copy()
        decoded=recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy()
        np.testing.assert_allclose(decoded,m,atol=2e-5,rtol=0)
        met,curves,positions=metrics_for(m,data[mid],mean,std,cal,'head')
        for k,v in met.items():
            if k not in row.get('metrics',{}):continue
            old=row['metrics'][k]
            if v is None:assert old is None
            else:np.testing.assert_allclose(old,v,atol=1e-8,rtol=1e-8);scalar_replays+=1
        met.update(representation_metrics(torch.from_numpy(f*std+mean)))
        bones=np.linalg.norm(m[:,1:]-m[:,PARENTS[1:]],axis=-1)
        neck=np.linalg.norm(m[:,15]-m[:,12],axis=-1)
        met.update(neck_length_min_m=float(neck.min()),neck_length_max_m=float(neck.max()))
        row['metrics']=met
        compact(out/'cases'/arm/(mid+'.json'),dict(motion=m.tolist(),metrics=met,sensor_curves=curves,
            sensor_positions=positions.tolist(),sensor_slots=[4] if arm!='mdm_text' else [],
            bone_lengths=bones.tolist(),feedback_trace=row.get('feedback_trace',[]),provenance=row))
        features.append(f)
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    class Counter:
        state=dict(semantic_batches=0)
        def check(self):pass
    text,embedding=co_embeddings(evaluator,vectorizer,[by_id[r['motion_id']] for r in rows],features,means,Counter())
    matching=np.linalg.norm(text-embedding,axis=-1)
    main_indices=[i for i,r in enumerate(rows) if r['motion_id'] in plan['main_ids']]
    ranks={}
    if not partial:
        assert len(rows)==36 and len(main_indices)==32
        _,rr=retrieval_scores(text[main_indices],embedding[main_indices],[dict(candidates=list(range(32)),query_count=32)])
        ranks={i:int(v) for i,v in zip(main_indices,rr)}
    for i,row in enumerate(rows):
        row['metrics'].update(matching_score=float(matching[i]),retrieval_rank_32candidate=ranks.get(i),
            **{f'R_precision_top{k}_32candidate':float(ranks[i]<=k) if i in ranks else None for k in [1,2,3]})
        p=out/'cases'/arm/(row['motion_id']+'.json');page=read(p);page['metrics']=row['metrics'];page['provenance']=row;compact(p,page)
    folder='partials' if partial else 'passes'
    compact(out/folder/(arm+'.json'),dict(arm=arm,rows=rows,main_sources=len(main_indices),preview_sources=len(rows)-len(main_indices),partial=partial))
    ep=run/'embeddings'/folder/(arm+'.npz');ep.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(ep,text=text,generated=embedding,ids=np.array([r['motion_id'] for r in rows]))
    receipt=dict(status='passed',arm=arm,sources=len(rows),main_sources=len(main_indices),
        scalar_replays=scalar_replays,decoder_replays=len(rows),semantics_recomputed=True,
        population_FID_computed=False,partial=partial)
    write(run/'checks'/f'{arm}-{folder}.json',receipt)
    if not partial:
        live=read(out/'live.json')
        if arm not in live['completed_arms']:live['completed_arms'].append(arm)
        write(out/'live.json',live);aggregate(plan,out)
    return receipt


def aggregate(plan,out):
    live=read(out/'live.json');passes=[read(out/'passes'/(a+'.json')) for a in live['completed_arms']]
    all_rows=[r for p in passes for r in p['rows']];rows=[r for r in all_rows if r['motion_id'] in plan['main_ids']]
    summary=summarize(rows)
    effects=source_effects(rows,[(a,'conditional_text_cfg') for a in live['completed_arms'] if a.startswith(('feedback_','posthoc_'))],
        ['head_acceleration_RMSE_m_s2','head_acceleration_P95_error_m_s2','head_acceleration_frame_failure_fraction',
         'matching_score','jerk_absolute_m_s3','bone_length_temporal_std_mean_m',
         'velocity_channel_residual_RMSE_m_per_frame','GT_contact_horizontal_speed_proxy_m_s'])
    live.update(summary=summary,effects=effects);write(out/'live.json',live)
    compact(out/'results.json',dict(status=live['status'],main_sources=32,extra_previews=4,
        training_seed=plan['training_seed'],sampling_seed=plan['sampling_seed'],summary=summary,effects=effects,
        notes=plan['notes'],no_population_FID=True))
