#!/usr/bin/env python3
"""Bounded, source-disjoint test preparation; never fit statistics or score models."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import prepare_publication_dataset as development
from build_canonical_b0_panel import MODEL, MDM, IMUPOSER
from itm.data.caption_time import parse_timed_caption, plan_caption_crop
from itm.data.manifest import read_jsonl
from itm.models.mdm_canonical_conditions import load_canonical_cache
from itm.models.mdm_conditions import normalize_imu, sample_imu_at_times
from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_test_20261021_v1'
RUN=ROOT/'outputs/itm_rework/data/publication_test_pairs_20261021_v1'
INPUTS=ROOT/'outputs/itm_rework/data/publication_test_inputs_20261021_v1'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-test-data-20261021-v1'
BASE=ROOT/'outputs/itm_rework/data/publication_inputs_20261014_v1/dataset.json'
OLD=ROOT/'outputs/itm_rework/analysis/publication-test-readiness-20261020-v1/audit.json'
ORIGINS=ROOT/'docs/itm_rework/protocol/source_audit_20260924_v1/source_intervals.jsonl'


def plan():
    if any(p.exists() for p in [PROTOCOL,RUN,INPUTS,ANALYSIS]):raise FileExistsError('Fresh test identity required')
    start=time.monotonic();base=read(BASE);old=read(OLD)
    origins=list(read_jsonl(ORIGINS));by_id={r['motion_id']:r for r in origins}
    groups=defaultdict(set);physical=defaultdict(set)
    for r in origins:
        groups[r['source_group_id']].add(r['split']);physical[str(Path(r['resolved_source_path']).resolve())].add(r['split'])
    dev_groups={r['source_group_id'] for r in base['records']}
    dev_physical={str(Path(c['source']['resolved_source_path']).resolve()) for c in read(verify(base['plan']))['cases']}
    eligible=[];audit=[];cache={};available=0
    for r in old['rows']:
        if time.monotonic()-start>1800:raise TimeoutError('Native audit time budget')
        mid=r['motion_id'];origin=by_id[mid];path=Path(origin['resolved_source_path']).resolve()
        native_available=path.is_file();available+=int(native_available);reason=None;detail=None;native=None
        if groups[r['source_group_id']]!={'test'}:reason='source_split_overlap'
        elif physical[str(path)]!={'test'}:reason='physical_source_alias_split_overlap'
        elif r['source_group_id'] in dev_groups or str(path) in dev_physical:reason='current_development_overlap'
        elif not 40<=r['frames']<=196:reason='not_full_40_to_196_frames'
        elif not native_available:reason='native_source_unavailable'
        else:
            full=[c for c in r['annotations'] if c.get('interval',{}).get('annotation_kind')=='full_clip_sentinel']
            if not full:reason='no_full_caption'
            else:
                caption=min(full,key=lambda c:c['caption_index'])
                candidate=dict(motion_id=mid,split='test',source_group_id=r['source_group_id'],caption_index=caption['caption_index'],
                    caption=caption['caption'],frame_slice=[0,r['frames']],text_artifact=r['caption_artifact'])
                text=verify(candidate['text_artifact'])
                parsed=parse_timed_caption(text.read_text().splitlines()[candidate['caption_index']])
                assert parsed.text==candidate['caption'] and parsed.start==parsed.end==0
                try:
                    if str(path) not in cache:cache[str(path)]=development.native_support(path)
                    native=cache[str(path)];reason,detail=development.time_support(candidate,origin,native)
                except (ValueError,KeyError) as e:reason='native_schema_or_finite_failure';native=dict(error=str(e))
                if reason is None:
                    eligible.append(dict(candidate,**detail,physical_source=str(path),retained=False,
                        semantic_review='pending_review_dataset_annotation',training_admissible=False,formal_test_admitted=False,
                        historical_use=r['prior_processing'],admission_scope='technical_time_support_only_not_semantic_certification'))
        audit.append(dict(motion_id=mid,source_group_id=r['source_group_id'],frames=r['frames'],native_available=native_available,
            native=native,status='eligible' if reason is None else 'rejected',reason=reason))
    development.SEED=20261021
    grouped=defaultdict(list)
    for r in eligible:grouped[r['source_group_id']].append(r)
    one=[min(rows,key=lambda r:development.stable_rank('test',r['source_group_id'],r['motion_id'])) for rows in grouped.values()]
    selected=[];used=set()
    for r in sorted(one,key=lambda r:development.stable_rank('test',r['source_group_id'],r['motion_id'])):
        if len(selected)==512:break
        if r['physical_source'] in used:continue
        selected.append(r);used.add(r['physical_source'])
    selected.sort(key=lambda r:r['motion_id'])
    for r in selected:r['source_artifact']=artifact(r['physical_source'])
    assert len(selected)==len(used)==len({r['source_group_id'] for r in selected})
    PROTOCOL.mkdir(parents=True)
    summary=dict(status='native_technical_selection_completed',native_available=available,original_records=1333,
        preliminary_header_caption_candidates=590,native_arrays_checked=len(cache),eligible_sources=len(grouped),selected_sources=len(selected),
        selection_seed=20261021,rejection_counts=dict(Counter(r['reason'] for r in audit if r['reason'])),
        formal_test_admitted=0,semantic_review_pending=len(selected),FK_calls=0,model_calls=0,training_updates=0,
        elapsed_seconds=time.monotonic()-start,old_readiness_audit=artifact(OLD),rows=audit)
    write(PROTOCOL/'native_audit.json',summary)
    code=[Path(__file__),ROOT/'scripts/prepare_publication_dataset.py',ROOT/'scripts/build_canonical_b0_panel.py',
        ROOT/'scripts/check_canonical_b0_panel.py',ROOT/'scripts/build_standard_imu_cache.py',ROOT/'src/itm/data/canonical_pair.py',
        ROOT/'src/itm/data/standard_imu.py',ROOT/'src/itm/data/amass_bridge.py',ROOT/'src/itm/data/humanml_clock.py',
        ROOT/'src/itm/models/mdm_canonical_conditions.py',ROOT/'src/itm/models/mdm_conditions.py',
        MDM/'data_loaders/humanml/common/skeleton.py',MDM/'data_loaders/humanml/common/quaternion.py',
        MDM/'data_loaders/humanml/utils/paramUtil.py',IMUPOSER/'src/imuposer/smpl/parametricModel.py',
        ROOT/'src/itm/demo/static/test-data-review.html',ROOT/'src/itm/demo/static/test-data-review.js',
        ROOT/'scripts/check_publication_test_data_frontend.cjs']
    result=dict(version='publication-canonical-test-20261021-v1',cases=selected,data_counts=dict(test=len(selected)),
        selection_seed=20261021,base_dataset=artifact(BASE),native_audit=artifact(PROTOCOL/'native_audit.json'),
        selection='One complete original-test clip per source, SHA256(20261021:test:group:motion_id), cap512, physical aliases deduplicated. No generated outputs read.',
        budget=dict(cases=len(selected),CPU_FK_calls=2*len(selected),max_frames_per_call=300,threads=2,absolute_seconds=3600,
            gpu_jobs=0,training_updates=0,model_generations=0,minimum_free_bytes=12*1024**3),
        gates=dict(RIC_roundtrip_max_abs_m=1e-5,rotation_orthogonality_max_abs=2e-5),
        inputs=[artifact(ORIGINS),artifact(OLD),artifact(BASE),artifact(MODEL)],code=[artifact(p) for p in code],
        normalization='Reuse frozen1280-train normalization and MDM motion statistics byte-for-byte; never fit on test.',
        historical_scope='Legacy test was indexed and standard-IMU-preprocessed; model-use non-use and MDM-pretraining-unseen are not certified.',
        semantic_scope='All test captions/actions pending explicit semantic review. Preparation and browser rendering do not admit formal test or cross-subject claims.')
    write(PROTOCOL/'plan.json',result)
    print({k:v for k,v in summary.items() if k not in ['rows','old_readiness_audit']},flush=True)


def inputs_and_export(planpath,verification):
    p=read(planpath);base=read(verify(p['base_dataset']));check=read(verification)
    pairs=list(read_jsonl(verify(check['pairs'])));assert check['passed']==len(p['cases'])==len(pairs)
    cases={r['motion_id']:r for r in p['cases']};numeric={r['motion_id']:r for r in check['cases']}
    mean,std=[np.load(verify(base[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    norm=base['normalization'];INPUTS.mkdir();ANALYSIS.mkdir();records=[];rows=[];max_ortho=0.
    for pair in pairs:
        mid=pair['motion_id'];case=cases[mid];T=pair['motion_frames'];times=np.arange(T,dtype=np.float64)/20
        cache=load_canonical_cache(pair,workspace_root=ROOT)
        caption=parse_timed_caption([s for s in Path(pair['text_path']).read_text().splitlines() if s.strip()][pair['caption_index']])
        crop=plan_caption_crop(caption,T,cache['timestamps']);assert crop['frame_slice']==[0,T]
        a,o=sample_imu_at_times(cache,crop['source_times_seconds'])
        with np.load(Path(pair['imu_path']).parent/'source_20hz.npz') as z:rotation=z['local_rotation'][:-1].copy()
        canonical=rotation.copy();canonical[:,0]=np.asarray(pair['source_to_canonical_rotation'],np.float32)@rotation[:,0]
        gt=np.load(pair['joints_path']).astype(np.float32)
        payload=dict(motion=(np.load(pair['joint_vec_path']).astype(np.float32)-mean)/std,gt=gt,acceleration=a,orientation=o,
            imu=normalize_imu(a,o,norm),reference=normalize_imu(np.zeros_like(a),np.broadcast_to(o[0],o.shape),norm),
            local_rotation=rotation,canonical_local_rotation=canonical,timestamps=times.astype(np.float32),frame_mask=np.ones(T,bool))
        assert payload['imu'].shape==(T,6,12) and gt.shape==(T,22,3) and all(np.isfinite(v).all() for v in payload.values())
        path=INPUTS/'test'/(mid+'.npz');path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**payload)
        # Independent saved-input replay including actual-time interpolation and train normalization.
        with np.load(path) as saved:
            aa,oo=sample_imu_at_times(load_canonical_cache(pair,workspace_root=ROOT),times)
            np.testing.assert_array_equal(saved['acceleration'],aa);np.testing.assert_array_equal(saved['orientation'],oo)
            np.testing.assert_array_equal(saved['imu'],normalize_imu(aa,oo,base['normalization']))
            for key,value in payload.items():np.testing.assert_array_equal(saved[key],value)
        error=float(np.max(np.abs(o.swapaxes(-1,-2)@o-np.eye(3))));assert error<=2e-5;max_ortho=max(max_ortho,error)
        records.append(dict(motion_id=mid,split='test',source_group_id=pair['source_group_id'],frames=T,text=pair['caption'],
            caption_index=pair['caption_index'],input=artifact(path),semantic_review=case['semantic_review'],
            training_admissible=False,benchmark_admissible=False,formal_test_admitted=False,source_pair_artifacts=pair['artifacts']))
        angle=np.rad2deg(np.arccos(np.clip((np.trace(o[:,4]@o[0,4].T,axis1=-2,axis2=-1)-1)/2,-1,1)))
        head=gt[:,15][:,[0,2]];root=gt[:,0][:,[0,2]]
        scores=dict(duration_seconds=T/20,last_frame_seconds=(T-1)/20,
            head_acceleration_rms_m_s2=float(np.sqrt(np.mean(np.sum(a[:,4]**2,axis=-1)))),
            head_acceleration_peak_m_s2=float(np.linalg.norm(a[:,4],axis=-1).max()),head_orientation_excursion_deg=float(angle.max()),
            head_horizontal_path_m=float(np.linalg.norm(np.diff(head,axis=0),axis=-1).sum()),
            head_horizontal_net_displacement_m=float(np.linalg.norm(head[-1]-head[0])),
            root_horizontal_path_m=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum()),
            GT_joint_jerk_mean_m_s3=float(np.linalg.norm(np.diff(gt,n=3,axis=0)*20**3,axis=-1).mean()),
            RIC_roundtrip_max_abs_m=numeric[mid]['RIC_roundtrip_max_abs_m'],common_clock_max_abs_m=numeric[mid]['20hz_30hz_FK_max_abs_m'],
            orientation_orthogonality_max_abs=error)
        info=dict(motion_id=mid,split='test',source_group_id=pair['source_group_id'],subdataset=pair['source_group_id'].split('/')[1],
            caption=pair['caption'],frames=T,retained=False,review_priority=True,semantic_review=case['semantic_review'],
            known_annotation_review_required=False,metrics=scores)
        rows.append(info)
        write(ANALYSIS/(mid+'.json'),dict(**info,fps=20,timestamps=times.astype(np.float32).tolist(),motion=gt.tolist(),
            head_acceleration=a[:,4].tolist(),head_orientation=o[:,4].tolist(),head_orientation_excursion_deg=angle.tolist(),
            provenance=dict(input=records[-1]['input'],pair_source=pair['source_artifact'],caption=pair['original_caption_artifact'],
                caption_index=pair['caption_index'],native_source_fps=case['source_fps'],native_source_slice=case['available_source_slice'])))
    dataset=dict(version='publication-canonical-test-inputs-20261021-v1',records=records,data_counts=p['data_counts'],normalization=norm,
        normalization_reference=p['base_dataset'],motion_mean=base['motion_mean'],motion_std=base['motion_std'],pairs=check['pairs'],
        verification=artifact(verification),plan=artifact(planpath),sensor_configs=base['sensor_configs'],source_group_disjoint=True,
        manual_semantic_admission=False,formal_evaluation_admissible=False,training_admissible=False,
        physical_scope='Offline GT-canonicalized synthetic pairs; no real-device calibration or recovered generated IMU closure.')
    write(INPUTS/'dataset.json',dataset)
    assert read(INPUTS/'dataset.json')['normalization']==read(verify(p['base_dataset']))['normalization']
    verified=dict(status='passed',inputs=len(rows),source_groups=len(rows),train_frames=norm['unique_train_frames'],
        normalized_input_max_difference=0.,max_RIC_roundtrip_m=max(r['metrics']['RIC_roundtrip_max_abs_m'] for r in rows),
        max_common_clock_m=max(r['metrics']['common_clock_max_abs_m'] for r in rows),orientation_orthogonality_max_abs=max_ortho,
        unchanged_train_normalization=True,new_normalization_fit_frames=0,formal_test_admitted=0,
        dataset=artifact(INPUTS/'dataset.json'),saved_pair_verification=artifact(verification),new_model_generations=0,training_updates=0)
    write(ANALYSIS/'input_verification.json',verified)
    from analyze_publication_dataset import describe
    stats={k:describe([r['metrics'][k] for r in rows]) for k in rows[0]['metrics']}
    distribution=[dict(subdataset=s,test=sum(r['subdataset']==s for r in rows)) for s in sorted({r['subdataset'] for r in rows})]
    write(ANALYSIS/'manifest.json',dict(title=f'步骤22 · {len(rows)}个test来源技术准备与标注审阅',cases=rows,
        data_counts=p['data_counts'],subdatasets=len(distribution),semantic_review_pending=len(rows),test_sources=len(rows),
        metrics_by_split=dict(test=stats),distribution=distribution,input_verification=verified,
        notes=['原始AMASS已恢复；按来源哈希选择完整片段，不参考模型生成结果。','六槽位、实际时间戳及完整mask；固定1280train归一化，test拟合帧数0。',
            '全部test标注与动作尚待人工审阅；技术核验／渲染通过不代表正式test准入。','历史test已索引和预处理；不认证模型历史未用、跨受试者或MDM预训练未见。',
            '当前仅GT和合成IMU，不是模型生成结果；编码与时钟误差是数据配对技术指标。'],
        provenance=dict(dataset=artifact(INPUTS/'dataset.json'),plan=artifact(planpath)),manual_semantic_admission=False,model_calls=0))
    write(ANALYSIS/'review_template.json',dict(dataset=artifact(INPUTS/'dataset.json'),records=[dict(motion_id=r['motion_id'],
        source_group_id=r['source_group_id'],caption=r['caption'],behavior='pending',order='pending',hold='pending',note='') for r in rows]))
    with (ANALYSIS/'per_source.csv').open('w',newline='',encoding='utf-8-sig') as f:
        keys=['motion_id','caption','source_group_id','frames']+list(rows[0]['metrics']);writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for r in rows:writer.writerow({**{k:r[k] for k in keys if k in r},**r['metrics']})
    print(verified,flush=True)


def execute():
    if RUN.exists():raise FileExistsError(RUN)
    p=read(PROTOCOL/'plan.json');start=time.monotonic();RUN.mkdir()
    for a in p['inputs']+p['code']:verify(a)
    def run(command,name,limit):
        remaining=p['budget']['absolute_seconds']-(time.monotonic()-start)
        if remaining<=0:raise TimeoutError('Test-preparation total deadline')
        with (RUN/name).open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(limit,remaining))
    try:
        import shutil
        if shutil.disk_usage(ROOT).free<p['budget']['minimum_free_bytes']:raise OSError('Test preparation storage reserve')
        write(RUN/'queue_status.json',dict(status='running',stage='canonical_build',plan=artifact(PROTOCOL/'plan.json')))
        run([sys.executable,str(ROOT/'scripts/build_canonical_b0_panel.py'),'build','--plan',str(PROTOCOL/'plan.json'),'--output',str(RUN/'pairs')],'build.log',2700)
        run([sys.executable,str(ROOT/'scripts/check_canonical_b0_panel.py'),'--pairs',str(RUN/'pairs/built_pairs.jsonl'),'--output',str(RUN/'verification.json')],'verification.log',600)
        run([sys.executable,str(Path(__file__).resolve()),'export'],'export.log',600)
        delivery=ROOT/'outputs/itm_rework/protocol/publication_test_data_delivery_20261021_v1';delivery.mkdir()
        run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_data_frontend.cjs'),str(delivery/'browser')],'browser.log',900)
        write(ANALYSIS/'completion_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'input_verification.json'),
            browser=artifact(delivery/'browser/browser_check.json'),formal_test_admitted=0,semantic_review='pending'))
        write(RUN/'queue_status.json',dict(status='completed',plan=artifact(PROTOCOL/'plan.json'),sources=len(p['cases']),
            CPU_FK_calls=2*len(p['cases']),new_model_generations=0,training_updates=0,elapsed_seconds=time.monotonic()-start))
    except BaseException as e:
        write(RUN/'queue_status.json',dict(status='failed',failure=dict(type=type(e).__name__,message=str(e)),elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['plan','execute','export']);args=parser.parse_args()
    if args.action=='plan':plan()
    elif args.action=='execute':execute()
    else:inputs_and_export(PROTOCOL/'plan.json',RUN/'verification.json')
