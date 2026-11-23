#!/usr/bin/env python3
"""Train-only operator calibration and fixed32val conditional-acceleration audit."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,acceleration_metrics,OPERATORS,PRIMARY_OPERATOR,THRESHOLDS_M_S2

PROTOCOL=ROOT/'docs/itm_rework/protocol/imu_observation_metrics_20261103_v3'
OUT=ROOT/'outputs/itm_rework/analysis/imu-observation-metrics-20261103-v3'
STAGE=ROOT/'docs/itm_rework/protocol/modality_stage1_20261103_v1/plan.json'
MOUNT=ROOT/'outputs/itm_rework/analysis/modality-stage1-20261103-v1/measurement_audit.json'
ARMS=['GT_roundtrip','null_translation','MDM','absolute','controlnet']


def prepare():
    assert not PROTOCOL.exists() and not OUT.exists()
    s=read(STAGE);ds=read(verify(s['dataset']));train=[e for e in ds['records'] if e['split']=='train'];examples=s['measurement_examples'];ids={e['motion_id'] for e in examples}
    assert len(train)==1280 and len(examples)==32
    assert not {e['source_group_id'] for e in train}&{e['source_group_id'] for e in examples}
    sources={};deps=[artifact(p) for p in [Path(__file__),STAGE,MOUNT,
        ROOT/'scripts/imu_observation_metrics_20261103_v3.py',ROOT/'tests/test_imu_observation_metrics_20261103_v3.py',
        ROOT/'src/itm/demo/static/imu-observation-metrics-20261103-v3.html',ROOT/'src/itm/demo/static/imu-observation-metrics-20261103-v3.js',
        ROOT/'scripts/check_imu_observation_metrics_20261103_v3.cjs']]+[s['dataset'],ds['motion_mean'],ds['motion_std']]
    for arm,name in [('MDM','MDM-0-20261112'),('absolute','absolute-20261012-20261112'),('controlnet','controlnet-20261012-20261112')]:
        group='publication_controlnet_full_authorized_20261016_v1' if arm=='controlnet' else 'publication_head_full_authorized_20261014_v1'
        p=ROOT/f'outputs/itm_rework/method/{group}/{name}/artifacts/pass.json';d=read(p)
        rr=[{k:r[k] for k in ['motion_id','source','metrics','training_seed','sampling_seed','checkpoint']} for r in d['rows'] if r['motion_id'] in ids]
        assert len(rr)==32;sources[arm]=rr;deps.append(artifact(p));deps += [r['source'] for r in rr]
    deps += [e['input'] for e in train+examples];deps=unique_artifacts(deps)
    for a in deps:verify(a)
    notes=[
        'New evaluation research only. No training, no new model sampling, no512test use. Fixed MM32 development panel, one prespecified training seed20261012 and draw20261112; reuse96 model predictions.',
        'Calibrate all four operators on1280 trainGT20 clips before scoring model outputs. Report all operator results. Primary joint_cubic_slerp30 chosen by physical construction before scoring, not chosen by validation/model performance.',
        'Positions use only T output frames at20Hz; input orientations use only T observed matrices. No terminalGT frame, source30Hz pose, per-source shape, fitted root/heading, time warping or oracle trajectory.',
        'Fixed lever from prior mean-shape rest template. Observed rotations enter the sensor-offset translation term; acceleration score is CONDITIONAL translation consistency, not independent fullIMU or orientation accuracy.',
        'Orientation error and fullIMU joint success stay null. Copying observed orientation into evaluation must never yield a claimed zero orientation error.',
        'Boundary3 frames each side excluded for derivative support; report coverage. This implementation rejects missing-frame inputs rather than silently interpolating across gaps. Missing-signal protocols require separate calibration/support rules.',
        'Per-frame vector error, RMSE, P95 and error-rate curves in m/s2. Strict any-frame failure shown separately from P95 sequence failure because noise/duration affects max-based criteria.',
        'Synthetic calibration threshold=99th percentile across train sources of GT-roundtrip P95 error. It is an operator-compatibility reference, not a device-noise or task-acceptable physical tolerance. Never subtract per-valGT errors.',
        'Null-translation diagnostic keeps joint position constant while using the same observed rotation/lever. This is not a learned baseline or a claim that zero acceleration means no movement.',
        'Input-dynamic groups use train-only20th/80th percentiles of raw observed acceleration vectorRMS. Retain low-dynamic group rather than rewarding a stationary output only through aggregate averages.',
        'Old root-relative position remains paired diagnostic. Matching/jerk reused with provenance; no32sourceFID. All numbers remain exploratory single-model/draw evidence until decoder/measurement closure and formal protocol are complete.']
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    write(PROTOCOL/'plan.json',dict(version='imu-observation-metrics-20261103-v3',dataset=s['dataset'],train=train,examples=examples,sources=sources,
        fixed_lever_m=read(MOUNT)['fixed_lever_m'],operators=list(OPERATORS),primary_operator=PRIMARY_OPERATOR,threshold_grid_m_s2=list(THRESHOLDS_M_S2),
        expected_artifacts=deps,notes=notes,budget=dict(cpu_threads=2,absolute_seconds=1800,train_roundtrips=5120,model_prediction_replays=96,
        evaluation_rows=640,new_predictions=0,training_updates=0,first_failure_stop=True,automatic_failure_retry=False)))
    write(OUT/'live.json',dict(status='prepared',phase='prepared',train_sources=0,val_sources=0,model_prediction_replays=0,notes=notes))
    print(json.dumps(dict(status='prepared',train_sources=1280,val_sources=32,model_replays=96)),flush=True)


def run():
    from train_mdm_imu_control import _legacy_compatibility
    plan=read(PROTOCOL/'plan.json');assert read(OUT/'live.json')['status']=='prepared';start=time.monotonic();torch.set_num_threads(2)
    state=dict(status='running',phase='train_calibration',train_sources=0,val_sources=0,model_prediction_replays=0,train_roundtrips=0,decoder_max_abs_m=0.)
    def publish():
        assert time.monotonic()-start<plan['budget']['absolute_seconds'] and not torch.cuda.is_initialized()
        write(OUT/'live.json',dict(**state,elapsed_seconds=time.monotonic()-start,notes=plan['notes'],plan=artifact(PROTOCOL/'plan.json')))
    try:
        for a in plan['expected_artifacts']:verify(a)
        publish();ds=read(verify(plan['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        _legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
        from data_loaders.humanml.scripts.motion_process import recover_from_ric
        def decode_GT(features,target):
            decoded=recover_from_ric(torch.from_numpy((features*std+mean)[None,None]),22).view(-1,22,3).numpy()
            np.testing.assert_allclose(decoded,target,atol=2e-5,rtol=0)
            return decoded
        train_rows=[];train_activity=[]
        for e in plan['train']:
            with np.load(verify(e['input'])) as z:p=decode_GT(z['motion'],z['gt'])[:,15].copy();r=z['orientation'][:,4].copy();a=z['acceleration'][:,4].copy();t=z['timestamps'].copy();mask=z['frame_mask'].copy()
            train_activity.append(float(np.sqrt(np.square(a.astype(float)).sum(-1).mean())))
            for op in OPERATORS:
                predicted,valid=reconstruct_acceleration(p,r,t,plan['fixed_lever_m'],op,mask)
                m,_=acceleration_metrics(predicted,a,valid)
                train_rows.append(dict(motion_id=e['motion_id'],operator=op,metrics=m));state['train_roundtrips']+=1
            state['train_sources']+=1
            if state['train_sources']%128==0:publish()
        calibration={op:dict(train_sources=1280,reference_threshold_m_s2=float(np.quantile([row['metrics']['P95_error_m_s2'] for row in train_rows if row['operator']==op],.99)),
             mean_GT_roundtrip_RMSE_m_s2=float(np.mean([row['metrics']['RMSE_m_s2'] for row in train_rows if row['operator']==op]))) for op in OPERATORS}
        activity_bounds=np.quantile(train_activity,[.2,.8]).tolist()
        write(OUT/'train_calibration.json',dict(status='passed',scope='train only; synthetic operator tolerance, not real-device tolerance',operators=calibration,
            activity_boundaries_m_s2=activity_bounds,rows=train_rows,model_predictions_scored=0))
        state['phase']='val_scoring';publish();rows=[];pages=[]
        for e in plan['examples']:
            mid=e['motion_id']
            with np.load(verify(e['input'])) as z:gt=decode_GT(z['motion'],z['gt']);r=z['orientation'][:,4].copy();a=z['acceleration'][:,4].copy();t=z['timestamps'].copy();mask=z['frame_mask'].copy()
            activity=float(np.sqrt(np.square(a.astype(float)).sum(-1).mean()));group='low' if activity<=activity_bounds[0] else 'high' if activity>=activity_bounds[1] else 'middle'
            motions={'GT_roundtrip':gt};old={};provenance={}
            for arm,source_rows in plan['sources'].items():
                ref=next(row for row in source_rows if row['motion_id']==mid)
                with np.load(verify(ref['source'])) as z:m=z['motion'][0].copy();f=z['normalized_humanml263'][0,:,0].T.copy()
                decoded=recover_from_ric(torch.from_numpy((f*std+mean)[None,None]),22).view(-1,22,3).numpy();delta=float(np.abs(decoded-m).max());assert delta<2e-5
                state['decoder_max_abs_m']=max(state['decoder_max_abs_m'],delta);state['model_prediction_replays']+=1
                motions[arm]=m;old[arm]=ref['metrics'];provenance[arm]=ref['source']
            per_operator={}
            for op in OPERATORS:
                null,valid=reconstruct_acceleration(np.zeros((len(t),3)),r,t,plan['fixed_lever_m'],op,mask)
                one={}
                for arm in ARMS:
                    if arm=='null_translation':predicted=null
                    else:predicted,check=reconstruct_acceleration(motions[arm][:,15],r,t,plan['fixed_lever_m'],op,mask);np.testing.assert_array_equal(valid,check)
                    thresholds=list(THRESHOLDS_M_S2)+[calibration[op]['reference_threshold_m_s2']]
                    metrics,error=acceleration_metrics(predicted,a,valid,thresholds,null_prediction=null)
                    row=dict(motion_id=mid,arm=arm,operator=op,dynamic_group=group,metrics=metrics)
                    rows.append(row);one[arm]=dict(metrics=metrics,predicted_acceleration=predicted.tolist(),error=error.tolist())
                per_operator[op]=dict(valid_frames=valid.tolist(),arms=one)
            page=dict(motion_id=mid,caption=e['text'],frames=len(t),timestamps=t.tolist(),observed_acceleration=a.tolist(),
                observed_acceleration_RMS_m_s2=activity,dynamic_group=group,orientation_scored=False,
                motions={k:v.tolist() for k,v in motions.items()},old_metrics=old,provenance=provenance,operators=per_operator)
            compact(OUT/'cases'/(mid+'.json'),page);pages.append(dict(motion_id=mid,caption=e['text'],frames=len(t),dynamic_group=group,observed_acceleration_RMS_m_s2=activity));state['val_sources']+=1;publish()
        summaries=[]
        for op in OPERATORS:
            for arm in ARMS:
                for group in ['all','low','middle','high']:
                    rr=[row for row in rows if row['operator']==op and row['arm']==arm and (group=='all' or row['dynamic_group']==group)]
                    if not rr:continue
                    means={key:float(np.mean([row['metrics'][key] for row in rr])) for key in ['mean_error_m_s2','RMSE_m_s2','P95_error_m_s2','max_error_m_s2','evaluation_coverage']}
                    curve=[dict(threshold_m_s2=rr[0]['metrics']['curve'][i]['threshold_m_s2'],
                        frame_failure_fraction=float(np.mean([v['metrics']['curve'][i]['frame_failure_fraction'] for v in rr])),
                        clip_failure_P95_fraction=float(np.mean([v['metrics']['curve'][i]['clip_failure_P95'] for v in rr])),
                        clip_failure_any_fraction=float(np.mean([v['metrics']['curve'][i]['clip_failure_any'] for v in rr]))) for i in range(len(rr[0]['metrics']['curve']))]
                    summaries.append(dict(operator=op,arm=arm,dynamic_group=group,sources=len(rr),metrics=means,curve=curve,orientation_error_deg=None,full_IMU_success=None))
        assert state['train_roundtrips']==5120 and state['model_prediction_replays']==96 and len(rows)==640
        result=dict(status='exploratory_conditional_translation_metric',examples=pages,rows=rows,summary=summaries,operators=list(OPERATORS),primary_operator=PRIMARY_OPERATOR,
            arms=ARMS,calibration=calibration,activity_boundaries_m_s2=activity_bounds,notes=plan['notes'],orientation_scored=False,full_IMU_closure_certified=False)
        write(OUT/'results.json',result);state.update(status='completed',phase='completed');publish()
        write(OUT/'numeric_delivery.json',dict(status='passed',results=artifact(OUT/'results.json'),calibration=artifact(OUT/'train_calibration.json'),
            train_sources=1280,val_sources=32,model_prediction_replays=96,measurement_rows=640,decoder_max_abs_m=state['decoder_max_abs_m'],
            new_predictions=0,training_updates=0,CUDA_used=False,orientation_scored=False,full_IMU_closure_certified=False))
        print(json.dumps(state),flush=True)
    except BaseException as exc:
        state.update(status='failed',failure=dict(type=type(exc).__name__,message=str(exc)));write(OUT/'live.json',dict(**state,notes=plan['notes']));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args();globals()[a.action]()
