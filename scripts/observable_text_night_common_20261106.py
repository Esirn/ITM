"""Task identities and offline metrics for the fixed overnight candidate queue."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact
from itm.data.humanml_torch import recover_from_ric_torch
from itm.models.inertial_sampling_feedback_20261105 import representation_metrics
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,acceleration_metrics,PRIMARY_OPERATOR
from transpose_sites_metrics_20261104 import metrics_for
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import summarize,source_effects

PROTOCOL=ROOT/'docs/itm_rework/protocol/observable_text_night_20261106_v1'
RUN=ROOT/'outputs/itm_rework/method/observable_text_night_authorized_20261106_v1'
OUT=ROOT/'outputs/itm_rework/analysis/observable-text-night-20261106-v1'
MODES=('strong','m1','m1_double','m2','m1_m2')


def signature(plan,seed,draw,task,mode):
    payload=[seed,draw,task['motion_id'],task['text_condition_key'],mode,plan['settings'],plan['model_by_seed'][str(seed)]['checkpoint']['sha256']]
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_data(plan):
    ds=read(verify(plan['dataset']));data={}
    for e in plan['examples']:
        with np.load(verify(e['input'])) as z:data[e['motion_id']]={k:z[k].copy() for k in ['motion','gt','imu','reference','timestamps','acceleration','orientation']}
        data[e['motion_id']]['text']=e['caption']
    mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    return data,mean,std,read(verify(plan['calibration']))


def edited_metrics(m,item,cal):
    r=item['orientation'][:,4];a,valid=reconstruct_acceleration(m[:,15],r,item['timestamps'],cal['lever_m'][4],PRIMARY_OPERATOR)
    values,error=acceleration_metrics(a,item['acceleration'][:,4],valid,[cal['thresholds_m_s2'][4]])
    met={'head_acceleration_'+k:values[k] for k in ['RMSE_m_s2','P95_error_m_s2','mean_error_m_s2','evaluation_coverage']}
    met['head_acceleration_frame_failure_fraction']=values['curve'][0]['frame_failure_fraction']
    met['head_acceleration_clip_failure_P95']=values['curve'][0]['clip_failure_P95']
    p=np.asarray(m,dtype=np.float64);relative=p[:,15]-p[:,0]
    met.update(jerk_absolute_m_s3=float(np.linalg.norm(np.diff(p,n=3,axis=0)*20**3,axis=-1).mean()),
        observed_relative_jerk_mean_m_s3=float(np.linalg.norm(np.diff(relative,n=3,axis=0)*20**3,axis=-1).mean()),
        head_world_speed_RMS_m_s=float(np.sqrt(np.square(np.diff(p[:,15],axis=0)*20).sum(-1).mean())),
        all_joint_world_speed_RMS_m_s=float(np.sqrt(np.square(np.diff(p,axis=0)*20).sum(-1).mean())))
    feet=p[:,[7,10,8,11]];contact=feet[:-1,:,1]<.05;speed=np.linalg.norm(np.diff(feet[:,:,[0,2]],axis=0)*20,axis=-1)
    met.update(height_contact_coverage=float(contact.mean()),height_contact_stencils=int(contact.sum()),
        height_contact_horizontal_speed_proxy_m_s=float(speed[contact].mean()) if contact.any() else None,
        floor_penetration_mean_proxy_m=float(np.maximum(-feet[:,:,1],0).mean()))
    curve=dict(predicted_acceleration=a.tolist(),error=error.tolist(),valid=valid.tolist())
    positions=np.zeros((len(m),6,3))
    positions[:,4]=p[:,15]+np.einsum('tij,j->ti',r,cal['lever_m'][4])
    return met,{'head':curve},positions


def finish_job(plan,job,arm,rows,partial=False):
    from evaluate_head_semantics import load_evaluator
    from run_publication_injection_full_v2 import co_embeddings
    from publication_head_full_metrics import retrieval_scores,retrieval_groups,fid_low_rank
    data,mean,std,cal=load_data(plan);by_task={t['task_id']:t for t in job['tasks']};by_row={r['task_id']:r for r in rows}
    tasks=[t for t in job['tasks'] if t['task_id'] in by_row];rows=[by_row[t['task_id']] for t in tasks]
    features=[];out=OUT/job['id'];run=RUN/job['id']
    for task,row in zip(tasks,rows):
        with np.load(verify(row['source'])) as z:f=z['normalized_humanml263'][0,:,0].T.copy();m=z['motion'][0].copy()
        np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),m,atol=2e-5,rtol=0)
        if job['scope'] in ('probe','full','small'):
            met,curves,positions=metrics_for(m,data[task['motion_id']],mean,std,cal,'head')
        else:met,curves,positions=edited_metrics(m,data[task['motion_id']],cal)
        met.update(representation_metrics(torch.from_numpy(f*std+mean)))
        if 'observed_relative_jerk_mean_m_s3' not in met:
            rel=m[:,15].astype(float)-m[:,0];met['observed_relative_jerk_mean_m_s3']=float(np.linalg.norm(np.diff(rel,n=3,axis=0)*20**3,axis=-1).mean())
        trace=row.get('feedback_trace',[]);m2=[t for t in trace if t.get('stage')=='m2']
        met.update(feedback_applied_operations=sum(bool(t['applied']) for t in trace),feedback_operation_attempts=len(trace),
            m2_applied_operations=sum(bool(t['applied']) for t in m2),
            m2_mean_interference_frame_fraction=float(np.mean([t['interference_frame_fraction'] for t in m2])) if m2 else None)
        row['metrics']=met
        compact(out/'cases'/arm/(task['task_id']+'.json'),dict(motion=m.tolist(),metrics=met,sensor_positions=positions.tolist(),
            sensor_curves=curves,feedback_trace=trace,provenance=row))
        features.append(f)
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    class Counter:
        state=dict(semantic_batches=0)
        def check(self):pass
    text,emb=co_embeddings(evaluator,vectorizer,tasks,features,means,Counter());matching=np.linalg.norm(text-emb,axis=-1)
    main_idx=[i for i,t in enumerate(tasks) if t.get('main',True)];ranks={};fid=None
    if not partial:
        assert len(rows)==len(job['tasks'])
        if job['scope'] in ('probe','full','small'):
            tt,ee=text[main_idx],emb[main_idx]
            _,rr=retrieval_scores(tt,ee,retrieval_groups(len(main_idx)))
            ranks={i:int(v) for i,v in zip(main_idx,rr)}
            if job['scope']=='full':
                with np.load(verify(plan['GT_embeddings'])) as z:
                    old_ids=z['ids'].tolist();indices=[old_ids.index(tasks[i]['motion_id']) for i in main_idx]
                    np.testing.assert_allclose(tt,z['text'][indices],atol=2e-5,rtol=0)
                    fid=fid_low_rank(z['GT'][indices],ee)
    for i,(task,row) in enumerate(zip(tasks,rows)):
        row['metrics'].update(matching_score=float(matching[i]),retrieval_rank_32candidate=ranks.get(i),
            **{f'R_precision_top{k}_32candidate':float(ranks[i]<=k) if i in ranks else None for k in [1,2,3]})
        path=out/'cases'/arm/(task['task_id']+'.json');page=read(path);page['metrics']=row['metrics'];page['provenance']=row;compact(path,page)
    folder='partials' if partial else 'passes'
    compact(out/folder/(arm+'.json'),dict(arm=arm,rows=rows,scope=job['scope'],FID_fullbody=fid,partial=partial,
        task_count=len(rows),unique_sources=len({t['motion_id'] for t in tasks})))
    ep=run/'embeddings'/folder/(arm+'.npz');ep.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(ep,text=text,generated=emb,ids=np.array([t['task_id'] for t in tasks]))
    write(run/'checks'/f'{arm}-{folder}.json',dict(status='passed',outputs=len(rows),decoder_replays=len(rows),metrics_and_semantics_recomputed=True,
        GT_contact_and_body_errors_used=job['scope'] in ('probe','full','small'),FID_computed=fid is not None))
    if not partial:
        live=read(out/'live.json')
        if arm not in live['completed_arms']:live['completed_arms'].append(arm)
        groups=[]
        for a in live['completed_arms']:
            pp=read(out/'passes'/(a+'.json'));rr=[r for r in pp['rows'] if by_task[r['task_id']].get('main',True)]
            g=summarize(rr)[0];g['FID_fullbody']=pp['FID_fullbody'];groups.append(g)
        live['summary']=groups;write(out/'live.json',live)
    return rows
