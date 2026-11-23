#!/usr/bin/env python3
"""Verify publication development inputs and publish all GT clips for review.

No training, generation, FK, or human semantic certification is performed here.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from itm.data.manifest import read_jsonl
from itm.data.standard_imu import SENSOR_NAMES
from itm.models.mdm_correction import artifact, read, verify
from itm.models.mdm_canonical_conditions import load_canonical_cache
from itm.models.mdm_conditions import normalize_imu, sample_imu_at_times
from run_expanded_canonical_training import ROOT, write


def combine(plan_path, run):
    plan=read(plan_path); status=read(run/'queue_status.json')
    old=read(verify(read(verify(plan['base_dataset']))['verification']))
    new=read(run/'new_pairs_verification.json')
    assert old['passed']==160 and new['passed']==1277
    assert verify(old['pairs'])==verify(plan['base_pairs'])
    assert verify(new['pairs'])==(run/'new_pairs/built_pairs.jsonl').resolve()
    rows=list(read_jsonl(verify(status['combined_pairs'])))
    reports={r['motion_id']:r for r in old['cases']+new['cases']}
    assert len(reports)==len(rows)==1437
    assert set(reports)=={r['motion_id'] for r in rows}
    result=dict(pairs=status['combined_pairs'],cases=[reports[r['motion_id']] for r in rows],
        passed=len(rows),source_groups=len({r['source_group_id'] for r in rows}),
        inherited=read(verify(plan['base_dataset']))['verification'],
        new_verification=artifact(run/'new_pairs_verification.json'),code=artifact(Path(__file__)),
        FK_calls=0,gpu_jobs=0,generated_IMU_closure_certified=False,
        scope='Inherited 160 verified saved pairs unchanged; independently checked all1277 new pairs.')
    target=run/'combined_verification.json'
    if target.exists():raise FileExistsError(target)
    write(target,result)
    print(json.dumps(dict(passed=len(rows),verification=artifact(target))))


def length_bin(frames):
    return '40–79' if frames<80 else '80–119' if frames<120 else '120–159' if frames<160 else '160–196'


def review_subset(records, target=128):
    """At least one per (subdataset, length bin), filled without motion-score selection."""
    strata=defaultdict(list)
    def rank(r):return hashlib.sha256(('20261012:review:'+r['motion_id']).encode()).hexdigest()
    for r in records:
        if r['split']=='train':strata[(r['source_group_id'].split('/')[1],length_bin(r['frames']))].append(r)
    if len(strata)>target:raise ValueError('Review budget too small to cover strata')
    selected={min(rows,key=rank)['motion_id'] for rows in strata.values()}
    for r in sorted((r for r in records if r['split']=='train'),key=rank):
        if len(selected)>=target:break
        selected.add(r['motion_id'])
    return selected, len(strata)


def describe(values):
    values=np.asarray(values,dtype=np.float64)
    return dict(n=len(values),mean=float(values.mean()),minimum=float(values.min()),
        median=float(np.median(values)),p95=float(np.quantile(values,.95)),maximum=float(values.max()))


def analyze(dataset_path, destination):
    if destination.exists():raise FileExistsError(destination)
    dataset=read(dataset_path); plan=read(verify(dataset['plan']))
    checks=read(verify(dataset['verification'])); base=read(verify(plan['base_dataset']))
    mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
    assert dataset['motion_mean']==base['motion_mean'] and dataset['motion_std']==base['motion_std']
    assert dataset['data_counts']==dict(train=1280,val=157)
    assert not dataset['formal_evaluation_admissible'] and not dataset['manual_semantic_admission']
    pairs={r['motion_id']:r for r in read_jsonl(verify(dataset['pairs']))}
    old_records={r['motion_id']:r for r in base['records']}
    cases={r['motion_id']:r for r in plan['cases']}
    numeric={r['motion_id']:r for r in checks['cases']}
    selected, strata=review_subset(dataset['records'])
    train=[]; summaries=[]; artifacts=[]
    rotation_error=0.;norm_error=0.;retained_difference=0.;canonical_root_rotation_error=0.
    destination.mkdir(parents=True)
    for record in dataset['records']:
        mid=record['motion_id'];pair=pairs[mid];case=cases[mid]
        input_path=verify(record['input'])
        # Recheck saved source artifacts; do not re-run inherited FK or encoders.
        for identity in pair['artifacts']+[pair['source_artifact'],pair['original_caption_artifact']]:verify(identity)
        with np.load(input_path,allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
        frames=record['frames'];gt=values['gt'];acc=values['acceleration'];rot=values['orientation']
        assert gt.shape==(frames,22,3) and acc.shape==(frames,6,3) and rot.shape==(frames,6,3,3)
        assert values['motion'].shape==(frames,263) and values['imu'].shape==(frames,6,12)
        assert all(np.isfinite(v).all() for v in values.values())
        assert values['frame_mask'].all()
        times=np.arange(frames,dtype=np.float64)/20
        np.testing.assert_array_equal(values['timestamps'],times.astype(np.float32))
        np.testing.assert_array_equal(gt,np.load(pair['joints_path']).astype(np.float32))
        np.testing.assert_array_equal(values['motion'],(np.load(pair['joint_vec_path']).astype(np.float32)-mean)/std)
        cache=load_canonical_cache(pair,workspace_root=ROOT)
        a,o=sample_imu_at_times(cache,times)
        np.testing.assert_array_equal(acc,a);np.testing.assert_array_equal(rot,o)
        expected=normalize_imu(a,o,dataset['normalization'])
        norm_error=max(norm_error,float(np.max(np.abs(values['imu']-expected))))
        np.testing.assert_array_equal(values['imu'],expected)
        np.testing.assert_array_equal(values['reference'],normalize_imu(np.zeros_like(a),np.broadcast_to(o[0],o.shape),dataset['normalization']))
        error=float(np.max(np.abs(rot.swapaxes(-1,-2)@rot-np.eye(3))))
        rotation_error=max(rotation_error,error)
        assert error<=2e-5
        with np.load(Path(pair['imu_path']).parent/'source_20hz.npz') as source:raw=source['local_rotation'][:-1].copy()
        np.testing.assert_array_equal(values['local_rotation'],raw)
        canonical=raw.copy();canonical[:,0]=np.asarray(pair['source_to_canonical_rotation'],np.float32)@raw[:,0]
        canonical_root_rotation_error=max(canonical_root_rotation_error,float(np.max(np.abs(values['canonical_local_rotation']-canonical))))
        np.testing.assert_array_equal(values['canonical_local_rotation'],canonical)
        if mid in old_records:
            assert record['retained_existing_pair'] and record['split']==old_records[mid]['split']
            with np.load(verify(old_records[mid]['input'])) as old:
                for key in ('motion','gt','acceleration','orientation','timestamps','frame_mask'):
                    retained_difference=max(retained_difference,float(np.max(np.abs(values[key].astype(float)-old[key].astype(float)))))
                    np.testing.assert_array_equal(values[key],old[key])
        if record['split']=='train':train.append(acc.astype(np.float64))
        root=gt[:,0][:,[0,2]]; head=gt[:,15][:,[0,2]]
        relative=rot[:,4]@rot[0,4].T
        angle=np.rad2deg(np.arccos(np.clip((np.trace(relative,axis1=-2,axis2=-1)-1)/2,-1,1)))
        scores=dict(duration_seconds=frames/20,last_frame_seconds=(frames-1)/20,
            head_acceleration_rms_m_s2=float(np.sqrt(np.mean(np.sum(acc[:,4]**2,axis=-1)))),
            head_acceleration_peak_m_s2=float(np.linalg.norm(acc[:,4],axis=-1).max()),
            head_orientation_excursion_deg=float(angle.max()),
            head_horizontal_path_m=float(np.linalg.norm(np.diff(head,axis=0),axis=-1).sum()),
            head_horizontal_net_displacement_m=float(np.linalg.norm(head[-1]-head[0])),
            root_horizontal_path_m=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum()),
            GT_joint_jerk_mean_m_s3=float(np.linalg.norm(np.diff(gt,n=3,axis=0)*20**3,axis=-1).mean()),
            RIC_roundtrip_max_abs_m=numeric[mid]['RIC_roundtrip_max_abs_m'],
            common_clock_max_abs_m=numeric[mid]['20hz_30hz_FK_max_abs_m'],
            orientation_orthogonality_max_abs=error)
        priority=record['split']=='val' or mid in selected
        info=dict(motion_id=mid,split=record['split'],source_group_id=record['source_group_id'],
            subdataset=record['source_group_id'].split('/')[1],caption=record['text'],frames=frames,
            length_bin=length_bin(frames),retained=record['retained_existing_pair'],
            review_priority=priority,semantic_review=record['semantic_review'],
            known_annotation_review_required=record['known_annotation_review_required'],metrics=scores)
        summaries.append(info)
        payload=dict(**info,fps=20,timestamps=values['timestamps'].tolist(),motion=gt.tolist(),
            head_acceleration=acc[:,4].tolist(),head_orientation=rot[:,4].tolist(),
            head_orientation_excursion_deg=angle.tolist(),
            provenance=dict(input=record['input'],pair_source=pair['source_artifact'],
                caption=pair['original_caption_artifact'],caption_index=pair['caption_index'],
                native_source_fps=case['source_fps'],native_source_slice=case['available_source_slice']))
        write(destination/(mid+'.json'),payload)
        artifacts.append(artifact(destination/(mid+'.json')))
    all_train=np.concatenate(train)
    np.testing.assert_array_equal(all_train.mean(0).astype(np.float32),np.asarray(dataset['normalization']['acceleration_mean'],np.float32))
    np.testing.assert_array_equal(np.maximum(all_train.std(0),1e-6).astype(np.float32),np.asarray(dataset['normalization']['acceleration_std'],np.float32))
    assert len(all_train)==dataset['normalization']['unique_train_frames']
    assert len(set(r['source_group_id'] for r in summaries))==1437
    assert len(set(c['physical_source'] for c in plan['cases']))==1437
    group_splits=defaultdict(set); physical_splits=defaultdict(set)
    for c in plan['cases']:
        group_splits[c['source_group_id']].add(c['split']);physical_splits[c['physical_source']].add(c['split'])
    assert all(len(v)==1 for v in list(group_splits.values())+list(physical_splits.values()))
    normalization=[]
    for sensor,name in enumerate(SENSOR_NAMES):
        for axis,axis_name in enumerate('XYZ'):
            normalization.append(dict(sensor=name,axis=axis_name,
                old_mean=base['normalization']['acceleration_mean'][sensor][axis],
                old_std=base['normalization']['acceleration_std'][sensor][axis],
                mean=dataset['normalization']['acceleration_mean'][sensor][axis],
                std=dataset['normalization']['acceleration_std'][sensor][axis]))
    metrics_by_split={split:{k:describe([r['metrics'][k] for r in summaries if r['split']==split])
        for k in summaries[0]['metrics']} for split in ('train','val')}
    distribution=[]
    for name in sorted(set(r['subdataset'] for r in summaries)):
        distribution.append(dict(subdataset=name,**{s:sum(r['subdataset']==name and r['split']==s for r in summaries) for s in ('train','val')}))
    verified=dict(status='passed',inputs=1437,retained_inputs=160,new_inputs=1277,
        source_groups=1437,physical_sources=1437,train_frames=len(all_train),
        retained_physical_and_motion_max_difference=retained_difference,
        normalized_input_max_difference=norm_error,canonical_root_rotation_max_difference=canonical_root_rotation_error,
        orientation_orthogonality_max_abs=rotation_error,
        max_RIC_roundtrip_m=max(r['metrics']['RIC_roundtrip_max_abs_m'] for r in summaries),
        max_common_clock_m=max(r['metrics']['common_clock_max_abs_m'] for r in summaries),
        train_only_normalization=True,source_split_disjoint=True,MDM_normalization_unchanged=True,
        new_FK_calls=0,model_calls=0,training_updates=0,
        dataset=artifact(dataset_path),code=artifact(Path(__file__)))
    write(destination/'input_verification.json',verified)
    write(destination/'rows.json',summaries)
    with (destination/'per_source.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        columns=['motion_id','split','subdataset','caption','frames','semantic_review','review_priority']+list(summaries[0]['metrics'])
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for r in summaries:writer.writerow(dict(**{k:r[k] for k in columns if k in r},**r['metrics']))
    review_records=[dict(motion_id=r['motion_id'],split=r['split'],caption=r['caption'],source_group_id=r['source_group_id'],
        status='pending',behavior=None,order=None,hold_phase=None,note='',existing_status=r['semantic_review'])
        for r in summaries if r['review_priority']]
    write(destination/'review_template.json',dict(dataset=artifact(dataset_path),records=review_records,
        training_strata=strata,training_sources=len(selected),validation_sources=157,
        scope='All val plus deterministic128train covering subdataset×length bins; pending means not reviewed.'))
    selection=read(verify(plan['selection_summary']))
    manifest=dict(id=destination.name,title='步骤 3 · 1280 train／157 val 数据与标注审阅',
        status='complete_technical_delivery',data_counts=dataset['data_counts'],subdatasets=len(distribution),
        retained=160,new=1277,test_sources=0,semantic_review_pending=1437,
        inherited_coarse_review=sum(r['semantic_review']=='original_B0_coarse_review' for r in summaries),
        review_priority_sources=len(review_records),train_review_strata=strata,
        cases=summaries,distribution=distribution,metrics_by_split=metrics_by_split,normalization=normalization,
        input_verification=verified,selection=selection,
        notes=['全部来源使用已有完整区间文本，技术核验通过不代表文本与动作一致。',
            '157 val 全审、128 train 分层抽检已列入优先队列；既有6条粗审仍须本轮确认。',
            '14个AMASS子数据集，来源及物理文件互斥；不等于跨受试者或MDM预训练未见。',
            '未建立test。绝对编码／参照差分须以新归一化分别重训；旧U100不能充当同因素对照。',
            '骨架和头部关节轨迹来自GT；线性加速度来自SMPL安装顶点，关节为轨迹代理。',
            '此步为数据准备，没有生成模型输出；FID、R-precision和控制误差在后续生成对照报告。'],
        provenance=dict(dataset=artifact(dataset_path),plan=dataset['plan'],exporter=artifact(Path(__file__))),
        url='/static/data-review.html',manual_semantic_admission=False,model_calls=0)
    write(destination/'manifest.json',manifest)
    plots(destination,manifest)
    write(destination/'artifact_index.json',[artifact(p) for p in sorted(destination.iterdir())])
    print(json.dumps(verified))


def plots(destination,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(2,2,figsize=(13,8))
    rows=manifest['cases']; names=[r['subdataset'] for r in manifest['distribution']]
    train=[r['train'] for r in manifest['distribution']];val=[r['val'] for r in manifest['distribution']]
    axes[0,0].barh(names,train,label='train1280');axes[0,0].barh(names,val,left=train,label='val157')
    axes[0,0].set_xlabel('Independent source clips');axes[0,0].legend()
    for split in ('train','val'):
        subset=[r for r in rows if r['split']==split]
        axes[0,1].hist([r['frames']/20 for r in subset],bins=np.arange(2,10.1,.5),alpha=.6,label=split)
        axes[1,0].hist([r['metrics']['head_acceleration_rms_m_s2'] for r in subset],bins=40,alpha=.6,label=split)
        axes[1,1].scatter([r['metrics']['head_horizontal_path_m'] for r in subset],
            [r['metrics']['head_orientation_excursion_deg'] for r in subset],s=8,alpha=.4,label=split)
    axes[0,1].set_xlabel('True clip duration (s)');axes[0,1].set_ylabel('Clips');axes[0,1].legend()
    axes[1,0].set_xlabel('Head installation acceleration RMS (m/s²)');axes[1,0].set_ylabel('Clips');axes[1,0].legend()
    axes[1,1].set_xlabel('Head joint horizontal path (m)');axes[1,1].set_ylabel('Orientation excursion (degrees)');axes[1,1].legend()
    fig.suptitle('Source-isolated development data | 1280train +157val | no test / semantic review pending')
    fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(destination/('dataset_distribution.'+suffix),dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('combine');p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p=sub.add_parser('analyze');p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='combine':combine(args.plan.resolve(),args.run.resolve())
    else:analyze(args.dataset.resolve(),args.output.resolve())
