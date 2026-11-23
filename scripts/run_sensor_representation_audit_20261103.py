#!/usr/bin/env python3
"""CPU-only GT signal-chain audit and a leaf-head observability counterexample."""
import json,time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from itm.models.mdm_correction import ROOT,read,verify,artifact
from itm.models.publication_imuposer import load_official
from itm.data.standard_imu import synthesize_standard_imu,resample_standard_imu,SENSOR_VERTEX_INDICES
from itm.data.canonical_pair import transform_points,encode_humanml263
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts

PROTOCOL=ROOT/'docs/itm_rework/protocol/sensor_representation_audit_20261103_v1'
OUT=ROOT/'outputs/itm_rework/analysis/sensor-representation-audit-20261103-v1'
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'
POSE=ROOT/'docs/itm_rework/protocol/publication_test_imuposer_20261102_v1/plan.json'

def angular_error(a,b):
    # atan2 is stable near zero, unlike acos of a rounded trace.
    r=np.asarray(a,dtype=np.float64)@np.asarray(b,dtype=np.float64).swapaxes(-1,-2)
    return np.rad2deg(np.arctan2(np.linalg.norm(np.stack([r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]],-1),axis=-1)/2,(np.trace(r,axis1=-2,axis2=-1)-1)/2))

def main():
    assert not PROTOCOL.exists() and not OUT.exists()
    mm,pose=read(MM),read(POSE);dataset=read(verify(mm['dataset']));by_id={r['motion_id']:r for r in dataset['records']}
    examples=[by_id[e['motion_id']] for e in mm['examples'][:8]]
    deps=[artifact(p) for p in [Path(__file__),MM,POSE,ROOT/'src/itm/data/standard_imu.py',ROOT/'src/itm/data/canonical_pair.py']]+[pose['body_asset']]
    for e in examples:deps+=[e['input']]+[a for a in e['source_pair_artifacts'] if a['path'].endswith(('source_20hz.npz','source_30hz.npz'))]
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    notes=[
        'GT-only mechanism experiment, not a request to review GT semantics. Eight firstID sources from the already frozenMM32 development panel, no selection by output quality.',
        'First re-run cached30Hz SMPL poses/shape/translation through the same sensor mounts and smoothing, then canonicalQ and30->20Hz bridge. Never overwrite caches or train a model.',
        'Then change only localSMPL head joint15: constant+20deg or20deg*sin(2pi*0.5Hz*t) about declared localY. All other rotations, shape, translation, clocks and canonicalQ fixed.',
        'Head is a leaf in the22/24-joint SMPL tree. Changing its own rotation can change head orientation and mounted vertex411 while leaving all22 joint positions and position-derivedHumanML263 unchanged.',
        'HumanML263 IK rotations are derived from bone directions, not the originalSMPL segment orientations. The counterexample tests information loss, not that a particular generated pose failed.',
        'Input acceleration originally synthesized at30Hz then resampled20Hz. The20Hz counterexample compares its own base and altered signals under the identical20Hz operator, not directly against30Hz-derived input.',
        'GT shape/translation/canonicalQ used only for this GT audit. No claim of an admissible predicted-motion decoder using GT shape, root or a fitted per-example transform.',
        'Passing the source signal chain does not certify generated sensor consistency. A failed invertibility check keeps mounted orientation/acceleration scores unsupported; joint proxies remain separate.']
    plan=dict(version='sensor-representation-audit-20261103-v1',examples=examples,expected_artifacts=deps,
        variants=['constant20','sine20_0p5Hz'],leaf_joint=15,head_vertex=411,
        gates=dict(source_acceleration_atol=2e-3,source_orientation_atol=2e-5,paired_acceleration_atol=2e-3,paired_orientation_atol=2e-5,joint_invariance_atol_m=2e-5,feature_invariance_atol=2e-4),
        budget=dict(cpu_threads=2,absolute_seconds=1200,FK_calls=32,source_frames_per_call=300,model_generations=0,training_updates=0,first_failure_stop=True,automatic_failure_retry=False),notes=notes)
    write(PROTOCOL/'plan.json',plan);started=time.monotonic();torch.set_num_threads(2)
    status=dict(status='running',sources=0,FK_calls=0,cuda_used=False)
    write(OUT/'live.json',dict(**status,examples=[dict(motion_id=e['motion_id'],caption=e['text'],frames=e['frames']) for e in examples],notes=notes,summary=[]))
    try:
        _,math,body=load_official(pose['snapshot_directory'],verify(pose['body_asset']),'cpu')
        def fk(rot,shape,translation):
            assert len(rot)<=300 and time.monotonic()-started<1200 and not torch.cuda.is_initialized()
            with torch.inference_mode():g,j,v=body.forward_kinematics(torch.from_numpy(rot),torch.from_numpy(shape),torch.from_numpy(translation),calc_mesh=True)
            status['FK_calls']+=1;return g.numpy(),j.numpy(),v.numpy()
        rows=[]
        for e in examples:
            mid=e['motion_id'];sources={}
            for fps in [20,30]:
                ref=next(a for a in e['source_pair_artifacts'] if a['path'].endswith(f'source_{fps}hz.npz'))
                with np.load(verify(ref)) as z:sources[fps]={k:z[k].copy() for k in z.files}
            with np.load(verify(e['input'])) as z:paired={k:z[k].copy() for k in ['motion','gt','acceleration','orientation']}
            Q=np.asarray(e['source_to_canonical_rotation'],dtype=np.float64);origin=np.asarray(e['source_origin'],dtype=np.float64)
            s=sources[30];g,j,v=fk(s['local_rotation'],s['shape'],s['translation']);imu=synthesize_standard_imu(v,g,fps=30,smooth_window=5)
            da=float(np.abs(imu.acceleration-s['acceleration']).max());do=float(np.abs(imu.orientation-s['orientation']).max())
            assert da<plan['gates']['source_acceleration_atol'] and do<plan['gates']['source_orientation_atol']
            ac=np.einsum('ij,tsj->tsi',Q,imu.acceleration).astype(np.float32);oc=np.einsum('ij,tsjk->tsik',Q,imu.orientation).astype(np.float32)
            a20,o20=resample_standard_imu(ac,oc,source_fps=30,target_fps=20);n=e['frames']
            pa=float(np.abs(a20[:n]-paired['acceleration']).max());po=float(np.abs(o20[:n]-paired['orientation']).max())
            assert pa<plan['gates']['paired_acceleration_atol'] and po<plan['gates']['paired_orientation_atol']
            s=sources[20];g,j,v=fk(s['local_rotation'],s['shape'],s['translation']);base=synthesize_standard_imu(v,g,fps=20,smooth_window=5)
            canonical=transform_points(j[:,:22],Q,origin);features=encode_humanml263(canonical)
            np.testing.assert_allclose(canonical[:n],paired['gt'],atol=2e-5,rtol=0)
            base_head=transform_points(v[:,[411]],Q,origin)[:,0]
            page=dict(motion_id=mid,caption=e['text'],frames=n,timestamps=(np.arange(n)/20).tolist(),
                joint_motion=canonical[:n].tolist(),base_head_mount=base_head[:n].tolist(),
                base_acceleration=np.einsum('ij,tj->ti',Q,base.acceleration[:n,4]).tolist(),
                observed_acceleration=paired['acceleration'][:,4].tolist(),variants=[])
            for variant in plan['variants']:
                times=np.arange(len(s['local_rotation']))/20
                angle=np.full(len(times),20.) if variant=='constant20' else 20*np.sin(2*np.pi*.5*times)
                changed=s['local_rotation'].copy();delta=Rotation.from_rotvec(np.column_stack([angle*0,np.deg2rad(angle),angle*0])).as_matrix().astype(np.float32)
                changed[:,15]=changed[:,15]@delta
                gg,jj,vv=fk(changed,s['shape'],s['translation']);other=synthesize_standard_imu(vv,gg,fps=20,smooth_window=5)
                cp=transform_points(jj[:,:22],Q,origin);ff=encode_humanml263(cp)
                joint_error=float(np.abs(cp-canonical).max());feature_error=float(np.abs(ff-features).max())
                assert joint_error<plan['gates']['joint_invariance_atol_m'] and feature_error<plan['gates']['feature_invariance_atol']
                degrees=angular_error(other.orientation[:n,4],base.orientation[:n,4]);acc_delta=other.acceleration[:n,4].astype(float)-base.acceleration[:n,4]
                row=dict(motion_id=mid,variant=variant,frames=n,source_regeneration_acceleration_max_abs_m_s2=da,source_regeneration_orientation_max_abs=do,
                    paired_bridge_acceleration_max_abs_m_s2=pa,paired_bridge_orientation_max_abs=po,joint_positions_max_abs_m=joint_error,humanml263_max_abs=feature_error,
                    head_orientation_difference_mean_deg=float(degrees.mean()),head_orientation_difference_max_deg=float(degrees.max()),
                    head_acceleration_difference_vector_RMS_m_s2=float(np.sqrt(np.square(acc_delta).sum(-1).mean())),
                    head_mount_position_difference_mean_m=float(np.linalg.norm(vv[:n,411]-v[:n,411],axis=-1).mean()))
                assert row['head_orientation_difference_max_deg']>19.9
                rows.append(row);page['variants'].append(dict(name=variant,metrics=row,head_angle_degrees=degrees.tolist(),
                    head_mount=transform_points(vv[:,[411]],Q,origin)[:n,0].tolist(),acceleration=np.einsum('ij,tj->ti',Q,other.acceleration[:n,4]).tolist()))
            compact(OUT/'cases'/(mid+'.json'),page);status['sources']+=1
            write(OUT/'live.json',dict(**status,examples=read(OUT/'live.json')['examples'],notes=notes,summary=rows))
        assert status['sources']==8 and status['FK_calls']==32 and len(rows)==16
        write(OUT/'results.json',dict(status='passed_information_loss_demonstrated',rows=rows,notes=notes,GT_source_bridge_passed=True,
            generated_IMU_closure_certified=False,humanml263_uniquely_determines_head_orientation=False,training_updates=0))
        status.update(status='completed',elapsed_seconds=time.monotonic()-started);write(OUT/'live.json',dict(**status,examples=read(OUT/'live.json')['examples'],notes=notes,summary=rows))
        write(OUT/'numeric_delivery.json',dict(status='passed',sources=8,counterexamples=16,CPU_FK_calls=32,cuda_used=False,results=artifact(OUT/'results.json'),generated_IMU_closure_certified=False))
        print(json.dumps(status),flush=True)
    except BaseException as exc:
        live=read(OUT/'live.json');live.update(status='failed',failure=dict(type=type(exc).__name__,message=str(exc)));write(OUT/'live.json',live);raise

if __name__=='__main__':main()
