#!/usr/bin/env python3
"""Read-only development failure census and sensor-operator audit, CPU only."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import summarize,source_effects,unique_artifacts
from modality_stage1_math_20261103 import FLAG_RULES,source_summary,mount_points,vector_rms,second_difference_matrix

PROTOCOL=ROOT/'docs/itm_rework/protocol/modality_stage1_20261103_v1'
OUT=ROOT/'outputs/itm_rework/analysis/modality-stage1-20261103-v1'
CN=ROOT/'docs/itm_rework/protocol/publication_controlnet_full_20261016_v1/plan.json'
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'
POSE=ROOT/'docs/itm_rework/protocol/publication_test_imuposer_20261102_v1/plan.json'


def prepare():
    assert not PROTOCOL.exists() and not OUT.exists()
    cn,mm,pose=map(read,[CN,MM,POSE]);dataset=read(verify(cn['dataset']));by_id={r['motion_id']:r for r in dataset['records']}
    passes=[artifact(ROOT/f"outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/{j['id']}/artifacts/pass.json") for j in cn['jobs']]
    passes += [r['result'] for r in cn['reused_passes'] if r['arm']=='MDM'];assert len(passes)==12
    measured=[by_id[e['motion_id']] for e in mm['examples']]
    deps=[artifact(p) for p in [Path(__file__),CN,MM,POSE,ROOT/'scripts/modality_stage1_math_20261103.py',
        ROOT/'tests/test_modality_stage1_math_20261103.py',ROOT/'src/itm/data/standard_imu.py',
        ROOT/'src/itm/demo/static/modality-stage1-20261103.html',ROOT/'src/itm/demo/static/modality-stage1-20261103.js',
        ROOT/'scripts/check_modality_stage1_20261103.cjs']]+passes+[cn['dataset'],dataset['motion_mean'],dataset['motion_std'],pose['body_asset']]
    for e in cn['examples']:deps.append(e['input'])
    for e in measured:deps += [a for a in e['source_pair_artifacts'] if a['path'].endswith(('source_20hz.npz','source_30hz.npz'))]
    records=[]
    for a in passes:
        d=read(verify(a));assert len(d['rows'])==157;deps.append(d['embeddings'])
        for r in d['rows']:deps.append(r['source'])
        records.append(dict(arm=d['arm'],training_seed=d['training_seed'],sampling_seed=d['sampling_seed'],pass_artifact=a))
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    notes=[
        'Development-only phase1:157 fixedval sources,1413 ControlNet and471 nativeMDM existing predictions. No training, no new generation, no test selection.',
        'Automatic flags are review candidates under predeclared descriptive thresholds, not certified semantic failure, physical IMU error or input contradiction. Inspect all157; ranked cases are failure inspection, not showcase selection.',
        'ControlNet source means average3 training seeds x3 draws; nativeMDM averages3 draws once, never9 independent native outputs. Per-draw comparisons hold noise fixed.',
        '32 measurement sources are the previously frozenMM32 panel, chosen before this audit. Fixed mount lever from neutral mean-shapeSMPL rest pose; no per-source fit, GTroot replacement or GTshape calibration.',
        'GTsource poses/shape/Q used only to quantify operator error. Generated physical sensor closure remains uncertified. Compare headjoint proxy, fixed rigid mount and exact skinnedvertex411 separately.',
        'Different derivative/sample-rate pipelines need not agree even onGT. Compare original30Hz smoothing5 then20Hz bridge with native20Hz smoothing5. Report full frames and interior frames3..T-4.',
        'Acceleration nullspace includes initial position and velocity. Existing data masks, calibration errors, observation ambiguity, logical contradiction and denoiser-direction interference are distinct.',
        'Mismatch alone is not a proven contradictory condition. Caption edits clap/wave/tpose on quiet head are plausible compatible candidates; human review still required.',
        'This audit does not choose a new model, CFG scale or checkpoint. Direction cosines are model-space diagnostics, not a contradiction label.']
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    write(PROTOCOL/'plan.json',dict(version='modality-stage1-20261103-v1',dataset=cn['dataset'],examples=cn['examples'],measurement_examples=measured,
        passes=records,retrieval_groups=cn['retrieval']['groups'],body_asset=pose['body_asset'],official_snapshot=pose['snapshot_directory'],
        expected_artifacts=deps,flag_rules=FLAG_RULES,notes=notes,budget=dict(cpu_threads=2,absolute_seconds=1800,FK_calls=65,
        existing_prediction_replays=1884,new_model_predictions=0,training_updates=0,first_failure_stop=True,automatic_failure_retry=False)))
    write(OUT/'live.json',dict(status='prepared',phase='prepared',sources=0,measurement_sources=0,notes=notes,plan=artifact(PROTOCOL/'plan.json')))
    print(json.dumps(dict(status='prepared',existing_predictions=1884,measurement_sources=32)),flush=True)


def run():
    from publication_robustness import motion_metrics
    from run_publication_robustness import load_item
    from publication_head_full_metrics import retrieval_scores
    from train_mdm_imu_control import _legacy_compatibility
    from itm.models.publication_imuposer import load_official
    from itm.data.standard_imu import synthesize_standard_imu,second_difference,moving_average,resample_standard_imu
    from itm.data.canonical_pair import transform_points
    plan=read(PROTOCOL/'plan.json');assert read(OUT/'live.json')['status']=='prepared';started=time.monotonic();torch.set_num_threads(2)
    state=dict(status='running',phase='failure_census',sources=0,measurement_sources=0,FK_calls=0,prediction_replays=0,metric_replays=0,decoder_max_abs_m=0.)
    def publish():
        assert time.monotonic()-started<plan['budget']['absolute_seconds']
        assert not torch.cuda.is_initialized()
        write(OUT/'live.json',dict(**state,elapsed_seconds=time.monotonic()-started,notes=plan['notes'],plan=artifact(PROTOCOL/'plan.json')))
    try:
        for a in plan['expected_artifacts']:verify(a)
        publish();_legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
        from data_loaders.humanml.scripts.motion_process import recover_from_ric
        ds=read(verify(plan['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        items={e['motion_id']:load_item(e) for e in plan['examples']};rows=[]
        for entry in plan['passes']:
            passed=read(verify(entry['pass_artifact']));source_rows=passed['rows']
            with np.load(verify(passed['embeddings'])) as z:
                ids=z['ids'].tolist();matching,ranks=retrieval_scores(z['text'],z['generated'],plan['retrieval_groups'])
            for r in source_rows:
                mid=r['motion_id'];i=ids.index(mid)
                with np.load(verify(r['source'])) as z:motion=z['motion'][0].copy();f=z['normalized_humanml263'][0,:,0].T.copy()
                decoded=recover_from_ric(torch.from_numpy((f*std+mean)[None,None]),22).view(-1,22,3).numpy()
                err=float(np.abs(decoded-motion).max());assert err<2e-5;state['decoder_max_abs_m']=max(state['decoder_max_abs_m'],err)
                metrics=motion_metrics(motion,items[mid],mean,std)
                metrics.update(matching_score=float(matching[i]),retrieval_rank_32candidate=int(ranks[i]))
                metrics.update({f'R_precision_top{k}_32candidate':int(ranks[i]<=k) for k in [1,2,3]})
                for k,v in metrics.items():
                    if v is None:assert r['metrics'][k] is None
                    else:np.testing.assert_allclose(v,r['metrics'][k],atol=1e-8,rtol=1e-8);state['metric_replays']+=1
                rows.append(dict(arm=r['arm'],training_seed=r['training_seed'],sampling_seed=r['sampling_seed'],motion_id=mid,metrics=metrics,source=r['source']))
                state['prediction_replays']+=1
            publish()
        assert len(rows)==1884 and {r['arm'] for r in rows}=={'MDM','controlnet'}
        sources=source_summary(rows);exs={e['motion_id']:e for e in plan['examples']}
        for mid,s in sources.items():
            s.update(caption=exs[mid]['caption'],frames=exs[mid]['frames'],source_group_id=exs[mid]['source_group_id'])
            compact(OUT/'cases'/(mid+'.json'),dict(source=s,rows=[r for r in rows if r['motion_id']==mid]))
        counts={k:sum(v['flags'][k] for v in sources.values()) for k in next(iter(sources.values()))['flags']}
        ranked={k:[v['motion_id'] for v in sorted(sources.values(),key=lambda s:(-s['control_delta_m'] if k=='local_pair_error_worse' else -s['matching_delta'] if k in ['matching_worse','control_matching_tradeoff'] else s['head_speed_ratio'] if k=='reduced_head_activity' else -s['metrics']['controlnet']['floor_penetration_mean_proxy_m'] if k=='penetration_proxy' else -s['metrics']['controlnet']['jerk_absolute_m_s3']/max(s['metrics']['controlnet']['GT_jerk_absolute_m_s3'],1e-12),s['motion_id'])) if v['flags'][k]][:6] for k in counts}
        effects=source_effects(rows,[('controlnet','MDM')],['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','matching_score','R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m'])
        write(OUT/'failure_census.json',dict(status='passed',sources=list(sources.values()),rows=rows,summary=summarize(rows),flag_counts=counts,ranked_review=ranked,effects=effects,flag_rules=FLAG_RULES,human_semantics_certified=False))
        state.update(phase='measurement_audit',sources=157);publish()
        _,_,body=load_official(plan['official_snapshot'],verify(plan['body_asset']),'cpu')
        def fk(rot,shape,translation):
            assert len(rot)<=300;publish()
            with torch.inference_mode():g,j,v=body.forward_kinematics(torch.from_numpy(rot),torch.from_numpy(shape),torch.from_numpy(translation),calc_mesh=True)
            state['FK_calls']+=1;return g.numpy(),j.numpy(),v.numpy()
        neutral=np.broadcast_to(np.eye(3,dtype=np.float32),(1,24,3,3)).copy()
        g0,j0,v0=fk(neutral,np.zeros(10,np.float32),np.zeros((1,3),np.float32))
        lever=g0[0,15].T@(v0[0,411]-j0[0,15]);measurement_rows=[];page_audits=[]
        for e in plan['measurement_examples']:
            mid=e['motion_id'];n=e['frames'];src={};bodydata={}
            for fps in [20,30]:
                a=next(a for a in e['source_pair_artifacts'] if a['path'].endswith(f'source_{fps}hz.npz'))
                with np.load(verify(a)) as z:src[fps]={k:z[k].copy() for k in z.files}
                s=src[fps];bodydata[fps]=fk(s['local_rotation'],s['shape'],s['translation'])
            Q=np.asarray(e['source_to_canonical_rotation'],dtype=np.float64);origin=np.asarray(e['source_origin'],dtype=np.float64)
            with np.load(verify(e['input'])) as z:observed=z['acceleration'][:n,4].copy();ori=z['orientation'][:n,4].copy();gt=z['gt'].copy()
            variants={};positions={}
            for fps in [20,30]:
                g,j,v=bodydata[fps]
                for name,p in [('exact_mount',v[:,411]),('joint_proxy',j[:,15]),('fixed_mount',mount_points(j[:,15],g[:,15],lever))]:
                    aa=moving_average(second_difference(p[:,None],fps=fps),5)[:,0]
                    aa=np.einsum('ij,tj->ti',Q,aa).astype(np.float32)
                    if fps==30:
                        oo=np.einsum('ij,tjk->tik',Q,g[:,15]).astype(np.float32)
                        aa,_=resample_standard_imu(aa[:,None],oo[:,None],source_fps=30,target_fps=20);aa=aa[:,0]
                    key=name+('_30bridge' if fps==30 else '_20native');variants[key]=aa[:n]
                    if fps==20:positions[key]=transform_points(p[:,None],Q,origin)[:n,0]
            np.testing.assert_allclose(variants['exact_mount_30bridge'],observed,atol=2e-3,rtol=0)
            g20,j20,v20=bodydata[20];np.testing.assert_allclose(transform_points(j20[:,:22],Q,origin)[:n],gt,atol=2e-5,rtol=0)
            actual_lever=np.einsum('tji,tj->ti',g20[:,15],v20[:,411]-j20[:,15])
            scores={}
            for key,acc in variants.items():
                err=acc.astype(np.float64)-observed
                row=dict(motion_id=mid,variant=key,frames=n,vector_RMSE_all_m_s2=vector_rms(err),vector_RMSE_interior_m_s2=vector_rms(err[3:-3]),
                         observed_acceleration_RMS_m_s2=vector_rms(observed),fixed_lever_length_m=float(np.linalg.norm(lever)))
                scores[key]=row;measurement_rows.append(row)
            mount_difference=vector_rms(variants['fixed_mount_30bridge']-variants['exact_mount_30bridge'])
            proxy_difference=vector_rms(variants['joint_proxy_30bridge']-variants['exact_mount_30bridge'])
            fps_difference=vector_rms(variants['exact_mount_20native']-variants['exact_mount_30bridge'])
            audit=dict(motion_id=mid,mount_approximation_RMS_m_s2=mount_difference,joint_proxy_RMS_m_s2=proxy_difference,
                       exact_mount_sampling_operator_RMS_m_s2=fps_difference,
                       fixed_mount_position_mean_error_m=float(np.linalg.norm(positions['fixed_mount_20native']-positions['exact_mount_20native'],axis=-1).mean()),
                       local_lever_difference_RMS_m=vector_rms(actual_lever-lever))
            page_audits.append(audit)
            compact(OUT/'measurement'/(mid+'.json'),dict(motion_id=mid,caption=e['text'],frames=n,motion=gt.tolist(),timestamps=(np.arange(n)/20).tolist(),
                observed=observed.tolist(),orientation=ori.tolist(),positions={k:v.tolist() for k,v in positions.items()},accelerations={k:v.tolist() for k,v in variants.items()},metrics=scores,audit=audit,
                fixed_lever_m=lever.tolist(),scope='GT operator audit; not generated sensor closure'))
            state['measurement_sources']+=1;publish()
        assert state['FK_calls']==65 and state['measurement_sources']==32
        # Double-precision affine gauge check; not a floating-point test of raw float32 caches.
        t=np.arange(101)/20.;d=second_difference_matrix(len(t),20.);p=np.column_stack([np.sin(t),t*t,np.cos(t)])
        affine=np.array([1.,2.,3.])+t[:,None]*np.array([.3,0.,-.2]);gauge_error=float(np.abs(d@(p+affine)-d@p).max())
        assert gauge_error<1e-10
        measurements=dict(status='passed',sources=32,rows=measurement_rows,per_source=page_audits,fixed_lever_m=lever.tolist(),
            summary=[dict(variant=k,sources=32,mean_RMSE_all_m_s2=float(np.mean([r['vector_RMSE_all_m_s2'] for r in measurement_rows if r['variant']==k])),
                          mean_RMSE_interior_m_s2=float(np.mean([r['vector_RMSE_interior_m_s2'] for r in measurement_rows if r['variant']==k]))) for k in variants],
            affine_gauge_max_abs_m_s2=gauge_error,generated_IMU_closure_certified=False)
        write(OUT/'measurement_audit.json',measurements)
        state.update(status='completed',phase='completed');publish()
        write(OUT/'numeric_delivery.json',dict(status='passed',**{k:state[k] for k in ['prediction_replays','metric_replays','decoder_max_abs_m','FK_calls','measurement_sources']},
            failure_census=artifact(OUT/'failure_census.json'),measurement_audit=artifact(OUT/'measurement_audit.json'),CUDA_used=False,training_updates=0,new_predictions=0))
        print(json.dumps(state),flush=True)
    except BaseException as exc:
        state.update(status='failed',failure=dict(type=type(exc).__name__,message=str(exc)));write(OUT/'live.json',dict(**state,notes=plan['notes']));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);a=parser.parse_args();globals()[a.action]()
