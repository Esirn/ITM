"""Read-only cross-implementation audit of completed feedback groups."""
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact
from itm.models.inertial_observation_control import decode_humanml263_functional,build_conditional_acceleration
from itm.models.inertial_sampling_feedback_20261105 import PARENTS,representation_metrics
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,PRIMARY_OPERATOR
from feedback_probe_analysis_20261105 import load_data
from run_expanded_canonical_training import write


def audit(protocol,out):
    plan=read(protocol/'plan.json');data,mean,std,cal=load_data(plan);rows=[];max_trace=0.;max_bone=0.;max_velocity=0.
    for arm in ('posthoc_translation','feedback_translation','feedback_local'):
        p=out/'passes'/(arm+'.json')
        if not p.exists():continue
        for row in read(p)['rows']:
            mid=row['motion_id'];item=data[mid];r=item['orientation'][:,4];t=item['timestamps'];y=item['acceleration'][:,4]
            with np.load(verify(row['source'])) as z:features=z['normalized_humanml263'][0,:,0].T.copy();motion=z['motion'][0].copy()
            f=torch.from_numpy(features).double()*torch.from_numpy(std).double()+torch.from_numpy(mean).double()
            exact=decode_humanml263_functional(f).numpy()
            acc,valid=reconstruct_acceleration(exact[:,15],r,t,cal['lever_m'][4],PRIMARY_OPERATOR)
            rmse=float(np.sqrt(np.mean(np.sum((acc[valid]-y[valid])**2,axis=-1))))
            error=abs(rmse-row['feedback_trace'][-1]['after_RMSE_m_s2']);max_trace=max(max_trace,error)
            assert error<1e-6,(arm,mid,error)
            actual,_=reconstruct_acceleration(motion[:,15],r,t,cal['lever_m'][4],PRIMARY_OPERATOR)
            scored=float(np.sqrt(np.mean(np.sum((actual[valid]-y[valid])**2,axis=-1))))
            np.testing.assert_allclose(scored,row['metrics']['head_acceleration_RMSE_m_s2'],atol=1e-8,rtol=0)
            op=build_conditional_acceleration(t,r,cal['lever_m'][4]);amplification=float(np.abs(op.matrix[op.valid]).sum(-1).max())*np.sqrt(3)
            for trace in row['feedback_trace']:
                assert trace['displacement_max_m']<=.05000001
                bound=amplification*trace.get('head_displacement_roundtrip_max_error_m',0.)+1e-8
                assert trace['after_RMSE_m_s2']<=trace['before_RMSE_m_s2']+bound
            if arm=='posthoc_translation':
                with np.load(verify(row['derived_from'])) as z:old=z['motion'][0];of=z['normalized_humanml263'][0,:,0].T.copy()
                bone=lambda m:np.linalg.norm(m[:,1:]-m[:,PARENTS[1:]],axis=-1)
                b=float(np.abs(bone(old)-bone(motion)).max());max_bone=max(max_bone,b);assert b<2e-5
                prior=representation_metrics(torch.from_numpy(of*std+mean))
                v=abs(prior['velocity_channel_residual_RMSE_m_per_frame']-row['metrics']['velocity_channel_residual_RMSE_m_per_frame'])
                max_velocity=max(max_velocity,v);assert v<2e-6
                np.testing.assert_allclose(features[:,67:193],of[:,67:193],atol=1e-6,rtol=0)
                np.testing.assert_allclose(features[:,259:],of[:,259:],atol=1e-6,rtol=0)
            rows.append(dict(arm=arm,motion_id=mid,trace_RMSE_abs_error=error))
    return dict(status='passed',outputs=len(rows),completed_groups=sorted({r['arm'] for r in rows}),
        cross_implementation_trace_RMSE_max_abs_error=max_trace,posthoc_bone_length_change_max_m=max_bone,
        posthoc_velocity_residual_change_max_m_per_frame=max_velocity,rows=rows,
        notes=['Double feature decode compared to independent calibratedSciPy operator. Savedfloat32 motion is separately rescored.',
               'No performance threshold, sample deletion, GT trajectory inference or orientation success claim.'])


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,default=ROOT/'docs/itm_rework/protocol/inertial_feedback_probe_20261105_v1')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/itm_rework/analysis/inertial-feedback-probe-20261105-v1')
    p.add_argument('--receipt',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    result=audit(a.protocol,a.out);write(a.receipt,result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
