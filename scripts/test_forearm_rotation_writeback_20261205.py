"""Paired HumanML FK test of a minimal-swing arm rotation writeback."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.spatial.transform import Rotation
import check_forearm_fk_20261203 as old
from check_forearm_fk_20261203 import artifact,compact,factorial,hml,prior,read,verify

OUT=old.OUT.parent/'forearm-rotation-writeback-20261205-v1'
ARMS=[18,19,20,21]


def swing(a,b):
    unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
    a=unit(a);b=unit(b)
    cross=np.cross(a,b)
    sine=np.linalg.norm(cross,axis=-1)
    cosine=np.clip((a*b).sum(-1),-1,1)
    axis=unit(cross)
    opposite=(sine<1e-9)&(cosine<0)
    axis[opposite]=unit(np.cross(a[opposite],np.eye(3)[np.argmin(abs(a[opposite]),axis=1)]))
    return Rotation.from_rotvec(axis*np.arctan2(sine,cosine)[:,None]).as_matrix()


def writeback(x,base,target,skel):
    out=x.clone()
    root,_=hml.recover_root_rot_pos(x)
    root_matrix=hml.cont6d_to_matrix(hml.quaternion_to_cont6d(root)).double().numpy()
    rotations=hml.cont6d_to_matrix(x[:,67:193].reshape(-1,21,6)).double().numpy()
    for chain in ([13,16,18,20],[14,17,19,21]):
        orig=root_matrix;parent=root_matrix
        for j in chain[:2]:
            orig=orig@rotations[:,j-1]
        parent=orig
        anchor=base[:,chain[1]].astype(float)
        for j in chain[2:]:
            orig=orig@rotations[:,j-1]
            bone=skel.offset()[j].double().numpy()
            world=swing(orig@bone,target[:,j]-anchor)@orig
            local=parent.transpose(0,2,1)@world
            i=67+6*(j-1)
            out[:,i:i+6]=torch.from_numpy(local[:,:,:2].transpose(0,2,1).reshape(-1,6))
            parent=world
            anchor=anchor+world@bone
    return out


def run():
    p=read(old.OUT/'plan.json')
    plan=dict(ids=p['ids'],review_ids=p['ids'],previous=artifact(old.OUT/'plan.json'),source=artifact(Path(__file__)),
              primary='Compare written rotations against root-only FK: mean left/right input acceleration RMSE; source-paired 95% bootstrap. Report local target residual and whole-body jerk.',
              target='Root-only FK plus the change in pelvis-relative position-decoded elbow/wrist coordinates. Shoulder fixed; project elbow then wrist to the original bone lengths.')
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:raise ValueError('Plan changed')
    compact(OUT/'plan.json',plan)
    pub,_,_,mean,std,_,cal=prior.assets();tasks={t['motion_id']:t for t in pub['examples']}
    skel=hml.Skeleton(torch.from_numpy(hml.t2m_raw_offsets),hml.t2m_kinematic_chain,'cpu')
    skel.get_offsets_joints(torch.from_numpy(np.load(verify(p['bone_template']))[0]).float())
    rows=[];start=monotonic()
    for ref in p['archives']:
        archive=verify(ref);group=read(archive)
        for mid in group['ids']:
            task=tasks[mid];obs=prior.read_item(task);record=read(archive.parent/'records'/(mid+'.json'))
            assert record['input']==task['input']
            with np.load(verify(record['features'])) as z:raw=z['half']
            fb=factorial.study.timing.bilateral.CommonDifferentialFeedback(obs,cal,mean,std,'cuda:0')
            corrected=factorial.correct(raw,fb)
            x,y=[torch.from_numpy(f*std+mean) for f in (raw,corrected)]
            r,c=[hml.recover_from_ric(f,22).numpy() for f in (x,y)]
            baseline=hml.recover_from_rot(y,22,skel).numpy()
            delta=(c-c[:,:1])-(r-r[:,:1])
            target=baseline+delta
            out=writeback(y,baseline,target,skel)
            result=hml.recover_from_rot(out,22,skel).numpy()
            np.testing.assert_allclose(result[:,:18],baseline[:,:18],atol=1e-6)
            identity=hml.recover_from_rot(writeback(y,baseline,baseline,skel),22,skel).numpy()
            np.testing.assert_allclose(identity,baseline,atol=8e-6,rtol=0)
            for j,parent in [(18,16),(19,17),(20,18),(21,19)]:
                np.testing.assert_allclose(np.linalg.norm(result[:,j]-result[:,parent],axis=-1),np.linalg.norm(baseline[:,j]-baseline[:,parent],axis=-1),atol=1e-6)
            motions=dict(raw=hml.recover_from_rot(x,22,skel).numpy(),root=baseline,writeback=result)
            metrics={}
            for tag,m in motions.items():
                v,_=prior.measurement(m,obs,cal)
                residual=(m-m[:,:1])-(target-target[:,:1])
                metrics[tag]=dict(rmse=(v['left_rmse']+v['right_rmse'])/2,jerk=v['jerk'],
                                  residual_cm=float(100*np.linalg.norm(residual[:,ARMS],axis=-1).mean()))
            prev=read(old.OUT/'review'/(mid+'.json'))['metrics']
            for k in ('rmse','jerk'):
                np.testing.assert_allclose(metrics['root'][k],prev['fk_feedback'][k],rtol=1e-5,atol=2e-4)
            dest=OUT/'rotations'/(mid+'.npz');dest.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(dest,local_arm_6d=out[:,67:193].reshape(-1,21,6)[:,np.array(ARMS)-1].numpy(),joints=ARMS)
            compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=obs['gt'].round(4).tolist(),metrics=metrics,motions={k:v.round(4).tolist() for k,v in motions.items()}))
            rows.append(metrics);n=len(rows)
            compact(OUT/'progress.json',dict(done=n,total=157,eta_seconds=round((monotonic()-start)*(157-n)/n)))
    assert n==157
    compact(OUT/'summary.json',dict(n=n,means={m:{k:float(np.mean([v[m][k] for v in rows])) for k in a} for m,a in rows[0].items()},
        writeback_minus_root={k:factorial.interval([v['writeback'][k]-v['root'][k] for v in rows]) for k in rows[0]['root']}))


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():run()
