#!/usr/bin/env python3
"""Bounded CPU-only official IMUPoser interface admission; no training or new data."""
import argparse
import importlib.util
import sys
import time
from pathlib import Path
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,artifact,read,verify
from run_expanded_canonical_training import write


def audit(output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);start=time.monotonic();deadline=start+420;torch.set_num_threads(2)
    official=Path('/home/a200/0relatedworks/IMUPoser/src/imuposer')
    from build_standard_imu_cache import _enable_legacy_chumpy_compatibility
    _enable_legacy_chumpy_compatibility();sys.path.insert(0,str(official.parent))
    from imuposer import math as imu_math
    from imuposer.smpl.parametricModel import ParametricModel
    model_path=official/'smpl/basicmodel_m_lbs_10_207_0_v1.0.0.pkl'
    model=ParametricModel(str(model_path),device=torch.device('cpu'))
    dataset_path=ROOT/'outputs/itm_rework/data/publication_inputs_20261014_v1/dataset.json';dataset=read(dataset_path)
    rows=[];total_frames=0
    with torch.inference_mode():
        for r in dataset['records']:
            if time.monotonic()>deadline:raise TimeoutError('Interface audit420-second budget')
            with np.load(verify(r['input'])) as z:
                rotation=z['canonical_local_rotation'].copy();gt=z['gt'].copy();acc=z['acceleration'][:,4].copy();orientation=z['orientation'][:,4].copy()
            R=torch.from_numpy(rotation);six=imu_math.rotation_matrix_to_r6d(R)
            reconstructed=imu_math.r6d_to_rotation_matrix(six).reshape_as(R)
            rotation_error=float(torch.abs(reconstructed-R).max())
            _,joints=model.forward_kinematics(reconstructed,torch.tensor(r['source_shape_beta'],dtype=torch.float32))
            pred=joints[:,:22]-joints[:,:1];target=torch.from_numpy(gt)-torch.from_numpy(gt)[:,:1]
            error=float(torch.abs(pred-target).max());features=np.concatenate((acc/30.,orientation.reshape(len(acc),9)),axis=-1)
            if error>1e-5 or rotation_error>5e-6 or not np.isfinite(features).all():raise ValueError('Official target/FK admission failed: '+r['motion_id'])
            rows.append(dict(motion_id=r['motion_id'],split=r['split'],frames=len(R),input=r['input'],rotation_6D_roundtrip_max_abs=rotation_error,
                source_shape_root_relative_FK_max_abs_m=error,head_input_shape=list(features.shape)))
            total_frames+=len(R)
    spec=importlib.util.spec_from_file_location('imuposer_official_rnn',official/'models/LSTMs/RNN.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.manual_seed(20261016);network=module.RNN(12,144,512).eval()
    with torch.inference_mode():prediction,lengths,_=network(torch.randn(2,7,12),torch.tensor([7,5]))
    assert tuple(prediction.shape)==(2,7,144) and lengths.tolist()==[7,5] and torch.isfinite(prediction).all()
    assert network.rnn.dropout==0 and network.dropout.p==.2
    write(output/'rows.json',rows)
    write(output/'audit.json',dict(status='passed_cpu_interface_only',dataset=artifact(dataset_path),sources=len(rows),frames=total_frames,
        canonical_rotation6D_max_abs=max(r['rotation_6D_roundtrip_max_abs'] for r in rows),
        root_relative_FK_max_abs_m=max(r['source_shape_root_relative_FK_max_abs_m'] for r in rows),
        exact_official_RNN_parameters=sum(p.numel() for p in network.parameters()),head_input_dim=12,pose_output_dim=144,
        input_dropout=.2,interlayer_LSTM_dropout=0.,training_updates=0,GPU_calls=0,new_data_arrays=0,
        source_shape_used_for_roundtrip=True,GT_translation_used=False,
        official_files=[artifact(official/'models/LSTMs/RNN.py'),artifact(official/'models/LSTMs/IMUPoser_Model.py'),artifact(official/'math/angular.py'),artifact(official/'math/general.py'),artifact(official/'smpl/parametricModel.py'),artifact(model_path)],
        unsupported_without_translation=['global_MPJPE','world_head_error','root_trajectory','standard_fullbody_FID_from_GT_root'],
        remaining=['Independent pinned official-code snapshot and masked training adapter.',
                   'Declare source-shape/anthropometry policy for both predicted and target FK; GT shape does not certify device calibration.',
                   'Training and final evaluation, pose-only/root-relative metrics and frontend; no GT-root completion.'],elapsed_seconds=time.monotonic()-start,code=artifact(Path(__file__))))
    print(read(output/'audit.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.output.resolve())
