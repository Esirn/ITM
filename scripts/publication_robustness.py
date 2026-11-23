"""Frozen single-factor stress signals, physical units and paired joint proxies."""
import hashlib
import numpy as np
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from analyze_head_condition_contribution import quality_proxy

VARIANTS=('clean','acc_noise','mount_rotation','middle_gap')


def perturb(item,variant,source_id,normalization):
    if variant not in VARIANTS:raise ValueError(variant)
    imu=np.asarray(item['imu']).copy();n=len(imu);valid=np.ones(n,bool)
    raw=np.asarray(item['acceleration'][:,4],dtype=np.float64).copy()
    rotation=np.asarray(item['orientation'][:,4],dtype=np.float64).copy()
    info=dict(variant=variant,physical_noise_standard_deviation_m_s2=0.,mount_local_y_degrees=0.,missing_frames=0,
        physical_interpretation='Synthetic stress level; not measured device noise or real-device certification')
    if variant=='acc_noise':
        address=hashlib.sha256(('publication-robustness-20261020:acc_noise:'+source_id).encode()).hexdigest()
        rng=np.random.default_rng(int(address[:16],16));noise=rng.standard_normal((n,3))*.1
        sd=np.asarray(normalization['acceleration_std'],dtype=np.float64)[4]
        imu[:,4,:3]=(imu[:,4,:3].astype(np.float64)+noise/sd).astype(np.float32);raw+=noise
        np.testing.assert_allclose((imu[:,4,:3].astype(float)-item['imu'][:,4,:3])*sd,noise,atol=1e-5,rtol=0)
        info.update(physical_noise_standard_deviation_m_s2=.1,noise_address=address,empirical_noise_RMS_m_s2=float(np.sqrt(np.mean(noise**2))),numpy_version=np.__version__)
    if variant=='mount_rotation':
        angle=np.deg2rad(10);c,s=np.cos(angle),np.sin(angle)
        Q=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float64)
        rotation=rotation@Q;imu[:,4,3:]=rotation.reshape(n,9).astype(np.float32)
        info.update(mount_local_y_degrees=10.,convention='R_world_from_sensor @ Q_local_y(+10deg)',
            origin_unchanged=True,world_linear_acceleration_unchanged=True,extrinsic_compensation_applied=False)
    if variant=='middle_gap':
        start,stop=int(np.floor(.4*n)),int(np.floor(.6*n));valid[start:stop]=False
        info.update(missing_frame_slice=[start,stop],missing_frames=stop-start,missing_fraction=float((~valid).mean()),
            timestamps_preserved=True,generation_length_preserved=True)
    np.testing.assert_array_equal(imu[:,[0,1,2,3,5]],item['imu'][:,[0,1,2,3,5]])
    np.testing.assert_allclose(rotation@rotation.transpose(0,2,1),np.broadcast_to(np.eye(3),rotation.shape),atol=1e-5,rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation),1,atol=1e-5,rtol=0)
    result=dict(item,imu=imu,sensor_mask=np.array([False,False,False,False,True,False]),imu_valid=valid)
    return result,dict(info,raw_head_acceleration=raw.tolist(),head_orientation=rotation.tolist(),valid_frames=valid.tolist())


def motion_metrics(motion,item,mean,std):
    values=evaluate_motion(motion,item['gt'],'head');values.update(evaluate_sensor_relative(motion,item['gt'],'head'))
    values={k:v for k,v in values.items() if isinstance(v,(float,int)) and not isinstance(v,bool)}
    contact=np.rint((item['motion']*std+mean)[:,-4:]).astype(bool)
    np.testing.assert_allclose((item['motion']*std+mean)[:,-4:],contact,atol=2e-5,rtol=0)
    values.update(quality_proxy(motion,contact))
    return values
