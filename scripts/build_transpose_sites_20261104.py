#!/usr/bin/env python3
"""New placement data from frozen local30Hz SMPL caches, no source reselection."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact
from itm.data.transpose_placement import PLACEMENT_VERSION,NAMES,VERTICES,ROTATION_JOINTS,CONFIGS,UNCHANGED_SLOTS,synthesize
from itm.models.mdm_conditions import sample_imu_at_times,normalize_imu
from itm.models.publication_imuposer import load_official
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,acceleration_metrics,PRIMARY_OPERATOR
from baseline_test_common_20261102 import unique_artifacts

PROTOCOL=ROOT/'docs/itm_rework/protocol/transpose_sites_data_20261104_v1'
OUT=ROOT/'outputs/itm_rework/data/transpose_sites_inputs_20261104_v1'
PUBLIC=ROOT/'outputs/itm_rework/analysis/transpose-sites-20261104-v1'
BASE=ROOT/'outputs/itm_rework/data/publication_inputs_20261014_v1/dataset.json'


def prepare():
    assert not PROTOCOL.exists() and not OUT.exists() and not PUBLIC.exists()
    old=read(BASE);pose=read(ROOT/'docs/itm_rework/protocol/publication_imuposer_formal_20261017_v2/plan.json');records=[]
    deps=[artifact(p) for p in [Path(__file__),BASE,ROOT/'src/itm/data/transpose_placement.py',ROOT/'src/itm/data/standard_imu.py',ROOT/'src/itm/models/mdm_conditions.py',ROOT/'tests/test_transpose_placement_20261104.py',ROOT/'scripts/imu_observation_metrics_20261103_v3.py']]+[pose['body_asset'],pose['snapshot']]
    for r in old['records']:
        source=next(a for a in r['source_pair_artifacts'] if a['path'].endswith('source_30hz.npz'))
        records.append(dict(record=r,source30=source));deps += [r['input'],source]
    assert old['data_counts']==dict(train=1280,val=157)
    for a in deps:verify(a)
    PROTOCOL.mkdir(parents=True);PUBLIC.mkdir(parents=True)
    plan=dict(version=PLACEMENT_VERSION,base_dataset=artifact(BASE),records=records,body_asset=pose['body_asset'],snapshot=pose['snapshot_directory'],
        sites=[dict(slot=i,name=NAMES[i],vertex=VERTICES[i],rotation_joint=ROTATION_JOINTS[i]) for i in range(6)],configs=CONFIGS,
        placement_source='https://github.com/Xinyu-Yi/TransPose/blob/main/preprocess.py#L31-L32',
        unchanged_slots=list(UNCHANGED_SLOTS),changed_slots=[2,3],expected_artifacts=unique_artifacts(deps),
        scope='Placement only; original ITM30Hz smooth5 and world acceleration retained. Old thigh caches untouched. No512test or new sources.',
        budget=dict(absolute_seconds=1800,cpu_threads=2,FK_calls=1438,new_training_updates=0,first_failure_stop=True))
    write(PROTOCOL/'plan.json',plan);write(PUBLIC/'data_status.json',dict(status='prepared',sources=0,plan=artifact(PROTOCOL/'plan.json')))
    print(json.dumps(dict(status='prepared',sources=1437,unchanged_slots=UNCHANGED_SLOTS)),flush=True)


def run():
    plan=read(PROTOCOL/'plan.json');assert read(PUBLIC/'data_status.json')['status']=='prepared' and not OUT.exists();OUT.mkdir(parents=True)
    start=time.monotonic();torch.set_num_threads(2);state=dict(status='running',phase='synthesize_lowerlegs',sources=0,FK_calls=0,legacy_acceleration_max_abs=0.,legacy_rotation_max_abs=0.,source_joint_max_abs=0.)
    def publish():
        assert time.monotonic()-start<1800 and not torch.cuda.is_initialized();write(PUBLIC/'data_status.json',dict(**state,elapsed_seconds=time.monotonic()-start))
    try:
        for a in plan['expected_artifacts']:verify(a)
        base=read(verify(plan['base_dataset']));_,_,body=load_official(plan['snapshot'],verify(plan['body_asset']),'cpu')
        neutral=torch.eye(3).repeat(1,24,1,1)
        with torch.inference_mode():gr,jj,vv=body.forward_kinematics(neutral,calc_mesh=True)
        lever=np.stack([gr[0,j].numpy().T@(vv[0,v].numpy()-jj[0,j].numpy()) for j,v in zip(ROTATION_JOINTS,VERTICES)])
        state['FK_calls']+=1;prepared=[];train_acc=[];changed_activity=[]
        for entry in plan['records']:
            r=entry['record'];mid=r['motion_id'];q=np.array(r['source_to_canonical_rotation']);origin=np.array(r['source_origin'])
            with np.load(verify(r['input'])) as z:old={k:z[k].copy() for k in z.files}
            with np.load(verify(entry['source30'])) as z:source={k:z[k].copy() for k in ['local_rotation','shape','translation','joints']}
            with torch.inference_mode():g,j,v=body.forward_kinematics(*[torch.from_numpy(source[k]) for k in ['local_rotation','shape','translation']],calc_mesh=True)
            state['FK_calls']+=1;delta=float(np.abs(j.numpy()-source['joints']).max());state['source_joint_max_abs']=max(state['source_joint_max_abs'],delta);assert delta<2e-5
            a,o,positions=synthesize(v.numpy(),g.numpy());a=(a.astype(float)@q.T).astype(np.float32);o=(q@o).astype(np.float32);positions=((positions.astype(float)-origin)@q.T).astype(np.float32)
            clock=np.arange(len(a),dtype=np.float64)/30;target=np.arange(r['frames'],dtype=np.float64)/20
            aa,oo=sample_imu_at_times(dict(acceleration=a,orientation=o,timestamps=clock),target)
            da=float(np.abs(aa[:,UNCHANGED_SLOTS]-old['acceleration'][:,UNCHANGED_SLOTS]).max());dr=float(np.abs(oo[:,UNCHANGED_SLOTS]-old['orientation'][:,UNCHANGED_SLOTS]).max())
            state['legacy_acceleration_max_abs']=max(state['legacy_acceleration_max_abs'],da);state['legacy_rotation_max_abs']=max(state['legacy_rotation_max_abs'],dr)
            assert da<5e-4 and dr<2e-5
            # Exact historical head/forearm/pelvis inputs preserve old baseline comparability.
            aa[:,UNCHANGED_SLOTS]=old['acceleration'][:,UNCHANGED_SLOTS];oo[:,UNCHANGED_SLOTS]=old['orientation'][:,UNCHANGED_SLOTS]
            point=np.stack([np.column_stack([np.interp(target,clock,positions[:,slot,k]) for k in range(3)]) for slot in range(6)],axis=1).astype(np.float32)
            if r['split']=='train':train_acc.append(aa.astype(np.float64))
            changed_activity.append(dict(motion_id=mid,split=r['split'],old_thigh_new_lowerleg_acceleration_RMS=float(np.sqrt(np.square(aa[:,2:4].astype(float)-old['acceleration'][:,2:4]).sum(-1).mean()))))
            prepared.append((r,old,aa,oo,point));state['sources']+=1
            if state['sources']%50==0:publish();print('synthesized',state['sources'],'/1437',flush=True)
        values=np.concatenate(train_acc);assert len(values)==143472
        norm=dict(base['normalization']);mean=np.asarray(norm['acceleration_mean'],np.float32);std=np.asarray(norm['acceleration_std'],np.float32)
        mean[2:4]=values[:,2:4].mean(0).astype(np.float32);std[2:4]=np.maximum(values[:,2:4].std(0),1e-6).astype(np.float32)
        norm.update(acceleration_mean=mean.tolist(),acceleration_std=std.tolist(),source='Only lowerleg slots2/3 fitted on143472 frames from1280train; four historical slots retained bitwise.')
        state['phase']='normalize_and_calibrate_train';publish();records=[];calibration=[[] for _ in range(6)]
        for r,old,a,o,points in prepared:
            features=normalize_imu(a,o,norm);reference=normalize_imu(np.zeros_like(a),np.broadcast_to(o[0],o.shape),norm)
            np.testing.assert_array_equal(features[:,UNCHANGED_SLOTS],old['imu'][:,UNCHANGED_SLOTS]);np.testing.assert_array_equal(reference[:,UNCHANGED_SLOTS],old['reference'][:,UNCHANGED_SLOTS])
            payload=dict(old,acceleration=a,orientation=o,imu=features,reference=reference,sensor_positions=points)
            if r['split']=='train':
                for slot,joint in enumerate(ROTATION_JOINTS):
                    pred,valid=reconstruct_acceleration(old['gt'][:,joint],o[:,slot],old['timestamps'],lever[slot],PRIMARY_OPERATOR)
                    met,_=acceleration_metrics(pred,a[:,slot],valid);calibration[slot].append(dict(motion_id=r['motion_id'],**{k:met[k] for k in ['P95_error_m_s2','RMSE_m_s2']}))
            path=OUT/r['split']/(r['motion_id']+'.npz');path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**payload)
            records.append(dict(r,input=artifact(path),legacy_input=r['input'],placement_version=PLACEMENT_VERSION))
        thresholds=[float(np.quantile([r['P95_error_m_s2'] for r in values],.99)) for values in calibration]
        cal=dict(status='passed',train_sources=1280,operator=PRIMARY_OPERATOR,lever_m=lever.tolist(),thresholds_m_s2=thresholds,
            mean_GT_roundtrip_RMSE_m_s2=[float(np.mean([r['RMSE_m_s2'] for r in rr])) for rr in calibration],rows=calibration,independent_orientation_scored=False)
        compact(OUT/'calibration.json',cal)
        ds=dict(base,version=PLACEMENT_VERSION,records=records,normalization=norm,plan=artifact(PROTOCOL/'plan.json'),preparer=artifact(Path(__file__)),
            sensor_configs=CONFIGS,sites=plan['sites'],calibration=artifact(OUT/'calibration.json'),old_thigh_dataset=plan['base_dataset'],all_four_legacy_slots_bitwise_unchanged=True)
        write(OUT/'dataset.json',ds)
        compact(PUBLIC/'data_audit.json',dict(status='passed',sources=1437,data_counts=base['data_counts'],calibration={k:v for k,v in cal.items() if k!='rows'},
            unchanged_slots=list(UNCHANGED_SLOTS),legacy_inputs_bitwise_unchanged=True,changed_activity=changed_activity,checks=state,dataset=artifact(OUT/'dataset.json')))
        # All157 validation sources, exact mounting vertices for frontend review.
        for r,old,a,o,points in prepared:
            if r['split']=='val':compact(PUBLIC/'inputs'/(r['motion_id']+'.json'),dict(motion_id=r['motion_id'],caption=r['text'],frames=r['frames'],timestamps=old['timestamps'].tolist(),motion=old['gt'].tolist(),sensor_positions=points.tolist(),acceleration=a.tolist(),orientation=o.tolist(),sites=plan['sites']))
        assert state['FK_calls']==1438 and state['sources']==1437
        state.update(status='completed',phase='completed',dataset=artifact(OUT/'dataset.json'));publish();print(json.dumps(state),flush=True)
    except BaseException as e:
        state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));write(PUBLIC/'data_status.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args();globals()[a.action]()
