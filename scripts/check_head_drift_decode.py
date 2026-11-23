#!/usr/bin/env python3
"""Confirm that the user's translation drift is present in saved predicted root velocities."""
from pathlib import Path
import numpy as np
import torch
from itm.data.humanml_torch import recover_from_ric_torch
from itm.models.mdm_correction import read,artifact,verify
from run_expanded_canonical_training import ROOT,write


def check():
    dest=ROOT/"outputs/itm_rework/analysis/diagnostics/head_drift_001539_20261014_v1/decode_check.json"
    if dest.exists():raise FileExistsError(dest)
    dataset=read(ROOT/"outputs/itm_rework/method/expanded_canonical_inputs_20261009_v1/dataset.json")
    mean,std=[np.load(verify(dataset[key])).astype(np.float32) for key in ("motion_mean","motion_std")]
    rows=read(ROOT/"outputs/itm_rework/protocol/head32_condition_contribution_evaluation_20261014_v2/rows.json")
    results=[]
    for row in rows:
        if row["motion_id"]!="001539" or row["arm"] not in ("original_U100","text_off"):continue
        with np.load(verify(row["source"]),allow_pickle=False) as z:
            feature=z["normalized_humanml263"][0,:,0].T*std+mean
            motion=z["motion"][0].copy()
        decoded=recover_from_ric_torch(torch.from_numpy(feature)).numpy()
        error=float(np.max(abs(decoded-motion)))
        predicted_speed=float(np.linalg.norm(feature[:-1,1:3].astype(np.float64),axis=-1).mean()*20)
        decoded_speed=float(np.linalg.norm(np.diff(decoded[:,0][:,[0,2]].astype(np.float64),axis=0),axis=-1).mean()*20)
        if error>1e-5 or abs(predicted_speed-decoded_speed)>1e-6:raise ValueError("Root feature/decoded motion mismatch")
        results.append(dict(arm=row["arm"],frames=len(motion),root_horizontal_mean_speed_from_raw263_m_s=predicted_speed,
            root_horizontal_mean_speed_from_decoded_path_m_s=decoded_speed,max_decode_difference_m=error,source=row["source"]))
    write(dest,dict(status="passed",results=results,CPU_decode_calls=2,model_forwards=0,new_generations=0,
        explanation="HumanML263 stores predicted root planar displacement per20Hz frame in columns1:3; decoding rotates and accumulates those predicted displacements, not measured IMU acceleration.",
        code=artifact(Path(__file__)),decoder=artifact(ROOT/"src/itm/data/humanml_torch.py")))
    print(read(dest))


if __name__=="__main__":check()
