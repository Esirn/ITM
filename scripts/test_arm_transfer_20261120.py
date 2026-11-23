"""Explicit right-arm task decomposition on decoded joint trajectories."""
import numpy as np
from itm.models.mdm_correction import ROOT,read
from observable_text_night_common_20261106 import edited_metrics,load_data
from run_publication_test_main import compact
from run_paired_challenges_20261120 import BASE

OUT=ROOT/'outputs/itm_rework/analysis/paired-challenges-20261120-v1'
CHAIN=(17,19,21)


def normalized(v):
    norms=np.linalg.norm(v,axis=-1,keepdims=True)
    if norms.min()<1e-6:
        raise ValueError('Degenerate limb or torso frame')
    return v/norms


def torso(m):
    side=normalized(m[:,17]-m[:,16])
    up=m[:,9]-m[:,0]
    up=normalized(up-(up*side).sum(1)[:,None]*side)
    return np.stack((side,up,np.cross(side,up)),axis=2)


def local_directions(m):
    bones=np.diff(m[:,CHAIN],axis=1)
    return normalized(bones)@torso(m)


def transfer(receiver,donor):
    result=receiver.copy()
    lengths=np.linalg.norm(np.diff(receiver[:,CHAIN],axis=1),axis=-1,keepdims=True)
    directions=local_directions(donor)@torso(receiver).transpose(0,2,1)
    for i,(parent,joint) in enumerate(zip(CHAIN,CHAIN[1:])):
        result[:,joint]=result[:,parent]+lengths[:,i]*directions[:,i]
    return result


def run():
    live=read(OUT/'live.json')
    assert live['status']=='completed'
    dataset,_,_,cal=load_data(read(BASE))
    rows=[]
    for t in live['tasks']:
        if t['group']=='native':continue
        mid=t['motion_id'];tid=t['task_id']
        donor=np.array(read(OUT/'strong'/(mid+'_wave.json'))['motion'])
        base=read(OUT/'weak_text'/(tid+'.json'))
        receiver=np.array(base['motion'])
        result=transfer(receiver,donor)
        np.testing.assert_array_equal(result[:,[j for j in range(22) if j not in [19,21]]],receiver[:,[j for j in range(22) if j not in [19,21]]])
        np.testing.assert_allclose(np.linalg.norm(np.diff(result[:,CHAIN],axis=1),axis=-1),np.linalg.norm(np.diff(receiver[:,CHAIN],axis=1),axis=-1),atol=1e-9)
        loc=local_directions(donor)
        error=lambda m:float(np.degrees(np.arccos(np.clip((local_directions(m)*loc).sum(-1),-1,1))).mean())
        metrics,curves,positions=edited_metrics(result,dataset[mid],cal)
        # Body-frame wrist trajectory relative to each motion's own shoulder.
        relative_wrist=lambda m: np.einsum('ti,tij->tj',m[:,21]-m[:,17],torso(m))
        hand_path_error=lambda m:float(np.linalg.norm(relative_wrist(m)-relative_wrist(donor),axis=-1).mean())
        metrics.update(donor_wrist_path_error_m=hand_path_error(result),receiver_wrist_path_error_m=hand_path_error(receiver),
                       wrist_speed=float(np.linalg.norm(np.diff(result[:,21]-result[:,17],axis=0)*20,axis=1).mean()),
                       wrist_above_elbow=float(np.mean(result[:,21,1]>result[:,19,1])),arm_direction_error_deg=error(result),
                       receiver_arm_direction_error_deg=error(receiver))
        assert abs(metrics['head_acceleration_RMSE_m_s2']-base['metrics']['head_acceleration_RMSE_m_s2'])<1e-7
        assert metrics['arm_direction_error_deg']<1e-4
        compact(OUT/'transfer'/(tid+'.json'),dict(motion=result.tolist(),metrics=metrics,sensor_positions=positions.tolist(),sensor_curves=curves,donor=mid+'_wave/strong',receiver=tid+'/weak_text'))
        rows.append(dict(task_id=tid,mid=mid,group=t['group'],arm='transfer',metrics=metrics))
    compact(OUT/'transfer.json',dict(rows=rows,scope='Position-only retargeting of explicitly selected right arm. Two samples per condition, strong wave donor and weak original-text receiver.'))


if __name__=='__main__':run()
