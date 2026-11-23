#!/usr/bin/env python3
"""Read saved arrays to diagnose the user's 001539 translation question; no model calls."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from itm.models.mdm_correction import artifact, read, verify
from run_expanded_canonical_training import ROOT, write

DEST=ROOT/"outputs/itm_rework/analysis/diagnostics/head_drift_001539_20261014_v1"
LABELS={"GT":"GT 参考","original_U100":"U100 文本＋IMU","imu_off":"U100 关闭 IMU",
        "text_off":"U100 关闭文本","MDM_text_g2.5":"MDM 仅文本",
        "simple_text_imu":"简单 Text＋IMU","simple_imu_only":"简单 IMU-only"}


def metrics(motion,target,arm):
    p,g=np.asarray(motion,dtype=np.float64),np.asarray(target,dtype=np.float64)
    head=p[:,15];root=p[:,0];time=np.arange(len(p))/20
    fit=np.polyfit(time,head[:,[0,2]],1);fitted=time[:,None]*fit[0]+fit[1]
    denominator=np.square(head[:,[0,2]]-head[:,[0,2]].mean(0)).sum()
    acceleration=np.diff(head,n=2,axis=0)*400
    return dict(arm=arm,label=LABELS[arm],
        head_horizontal_path_m=float(np.linalg.norm(np.diff(head[:,[0,2]],axis=0),axis=-1).sum()),
        head_horizontal_net_displacement_m=float(np.linalg.norm((head[-1]-head[0])[[0,2]])),
        root_horizontal_path_m=float(np.linalg.norm(np.diff(root[:,[0,2]],axis=0),axis=-1).sum()),
        root_3D_path_m=float(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum()),
        head_world_position_mean_error_m=float(np.linalg.norm(head-g[:,15],axis=-1).mean()),
        head_world_position_RMSE_m=float(np.sqrt(np.square(head-g[:,15]).sum(-1).mean())),
        head_relative_position_mean_error_m=float(np.linalg.norm((head-root)-(g[:,15]-g[:,0]),axis=-1).mean()),
        root_position_RMSE_m=float(np.sqrt(np.square(root-g[:,0]).sum(-1).mean())),
        head_joint_acceleration_RMS_m_s2=float(np.sqrt(np.square(acceleration).sum(-1).mean())),
        head_linear_fit_velocity_XZ_m_s=fit[0].tolist(),head_linear_fit_speed_m_s=float(np.linalg.norm(fit[0])),
        head_linear_fit_R2=float(1-np.square(head[:,[0,2]]-fitted).sum()/denominator) if denominator else None)


def diagnose():
    if DEST.exists():raise FileExistsError(DEST)
    dataset=read(ROOT/"outputs/itm_rework/method/expanded_canonical_inputs_20261009_v1/dataset.json")
    record=next(r for r in dataset["records"] if r["motion_id"]=="001539")
    if record["source_group_id"]!="AMASS/BMLmovi/Subject_74_F_MoSh/Subject_74_F_2_poses.npz":
        raise ValueError("Source mapping changed")
    with np.load(verify(record["input"]),allow_pickle=False) as z:
        gt=z["gt"].astype(np.float64);acceleration=z["acceleration"].copy();orientation=z["orientation"].copy()
    rows=[r for r in read(ROOT/"outputs/itm_rework/protocol/head32_condition_contribution_evaluation_20261014_v2/rows.json") if r["motion_id"]=="001539"]
    motions={"GT":gt};inputs={};metadata={}
    for row in rows:
        path=verify(row["source"])
        with np.load(path,allow_pickle=False) as z:
            motions[row["arm"]]=z["motion"][0].astype(np.float64)
            if row["arm"] in ("original_U100","text_off"):
                inputs[row["arm"]]=dict(acceleration_equal=np.array_equal(z["acceleration"][0],acceleration),
                    orientation_equal=np.array_equal(z["orientation"][0],orientation),GT_equal=np.array_equal(z["gt"][0],gt))
                metadata[row["arm"]]=read(path.with_suffix(".json"))
    if not all(all(value.values()) for value in inputs.values()):raise ValueError("Input mismatch")
    if metadata["original_U100"]["random_plans"]!=metadata["text_off"]["random_plans"]:
        raise ValueError("Counterfactual noise mismatch")
    order=["GT","original_U100","imu_off","text_off","MDM_text_g2.5","simple_text_imu","simple_imu_only"]
    table=[metrics(motions[arm],gt,arm) for arm in order]
    off=next(r for r in table if r["arm"]=="text_off")
    t=np.arange(len(gt),dtype=np.float64)/20
    velocity=np.array([off["head_linear_fit_velocity_XZ_m_s"][0],0.,off["head_linear_fit_velocity_XZ_m_s"][1]])
    shifted=gt+t[:,None,None]*velocity[None,None,:]
    original_a=np.diff(gt,n=2,axis=0)*400;shifted_a=np.diff(shifted,n=2,axis=0)*400
    difference=float(np.max(abs(original_a-shifted_a)))
    if difference>1e-9:raise ValueError("Galilean acceleration invariance failed")
    head_acc=acceleration[:,4].astype(np.float64)
    rotations=orientation[:,4].astype(np.float64)
    angle=np.arccos(np.clip((np.trace(rotations@rotations[0].T,axis1=1,axis2=2)-1)/2,-1,1))
    report=dict(status="complete_saved_array_diagnostic",date="2026-10-14",motion_id="001539",
        source_group_id=record["source_group_id"],caption=record["text"],frames=68,duration_last_timestamp_seconds=3.35,
        identical_paired_and_textoff_inputs=inputs,same_sampling_noise=True,
        sensor_noise_injection=False,
        sensor_noise_scope="Bound SMPL virtual-IMU pipeline computes finite differences, smoothing, and resampling; no random sensor noise injection. Numerical differentiation errors are not ruled out.",
        sensor_head_acceleration_RMS_m_s2=float(np.sqrt(np.square(head_acc).sum(-1).mean())),
        sensor_head_acceleration_peak_m_s2=float(np.linalg.norm(head_acc,axis=-1).max()),
        sensor_head_orientation_excursion_max_deg=float(np.rad2deg(angle).max()),motion_metrics=table,
        analytic_counterexample=dict(velocity_m_s=velocity.tolist(),additional_net_translation_m=float(np.linalg.norm(velocity*t[-1])),
            all_joint_second_difference_max_abs_m_s2=difference,orientation_unchanged=True,
            label="GT + constant world velocity; analytic transformation, not a model output or an experiment success.",
            proof="Adding v*t to any mounted point leaves acceleration and segment orientation unchanged; initial velocity is not specified by this IMU input."),
        interpretation=["No additional synthetic IMU noise or changed sampling noise explains the paired-vs-text-off difference.",
            "The off-text head translation is predominantly a linear drift; absolute initial velocity/position are not directly observed by the input.",
            "Current diffusion conditioning is learned and soft, not exact integration or strict physical sensor closure.",
            "Generated head-joint acceleration also differs from GT; the output is not proven to be a physically valid constant-velocity alternative.",
            "This one fixed seed cannot identify the unique internal model cause or establish robustness across sampling seeds."],
        frontend_explanation="配对与关闭文本使用相同合成IMU及相同采样噪声，没有注入随机传感器噪声。关闭文本后头部水平净位移约1.93m，GT约0.009m。初速度并非IMU的直接观测量；当前控制是软条件，也未严格保持头部运动细节。该诊断不证明唯一内部原因。",
        scope=dict(model_forwards=0,new_generations=0,training_updates=0,SMPL_FK_calls=0),
        sources=[record["input"],*[r["source"] for r in rows],artifact(ROOT/"src/itm/data/standard_imu.py"),
            artifact(ROOT/"scripts/build_canonical_b0_panel.py"),artifact(ROOT/"scripts/build_standard_imu_cache.py"),artifact(Path(__file__))])
    DEST.mkdir(parents=True)
    write(DEST/"report.json",report)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    labels={"GT":"GT","original_U100":"Text + IMU","text_off":"Text off (same IMU/noise)"}
    colors={"GT":"#70818c","original_U100":"#146f90","text_off":"#7a56a8"}
    for arm in labels:
        head=motions[arm][:,15]
        axes[0,0].plot(head[:,0],head[:,2],label=labels[arm],color=colors[arm])
        axes[0,1].plot(t,np.linalg.norm(head[:,[0,2]]-head[0,[0,2]],axis=-1),label=labels[arm],color=colors[arm])
        axes[1,0].plot(t[1:-1],np.linalg.norm(np.diff(head,n=2,axis=0)*400,axis=-1),label=labels[arm],color=colors[arm])
    axes[0,0].plot(shifted[:,15,0],shifted[:,15,2],"--",color="#dc8040",label="GT + constant v (analytic)")
    axes[0,0].set_aspect("equal",adjustable="datalim");axes[0,0].invert_yaxis()
    axes[0,0].set(xlabel="world X (m)",ylabel="world Z (m), down",title="Head trajectories; world axes, yaw = 0")
    axes[0,1].set(xlabel="time (s)",ylabel="horizontal displacement (m)",title="Net displacement from each head's first frame")
    axes[1,0].set(xlabel="time (s)",ylabel="joint acceleration norm (m/s^2)",title="Head joint proxy; not sensor-vertex closure")
    axes[1,1].plot(t[1:-1],np.linalg.norm(original_a[:,15],axis=-1),label="GT head joint",color="#70818c")
    axes[1,1].plot(t[1:-1],np.linalg.norm(shifted_a[:,15],axis=-1),"--",label="GT + constant v head joint",color="#dc8040")
    axes[1,1].plot(t,np.linalg.norm(head_acc,axis=-1),label="Input head sensor vertex",color="#28885e")
    axes[1,1].set(xlabel="time (s)",ylabel="acceleration norm (m/s^2)",title=f"Constant-velocity invariance: max difference {difference:.2e}")
    for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("001539: translation drift after text removal\nSaved outputs, one seed; no added sensor noise; head-joint diagnostics are proxies",fontsize=12)
    fig.savefig(DEST/"head_drift_diagnostic.png",dpi=160);fig.savefig(DEST/"head_drift_diagnostic.pdf");plt.close(fig)
    write(DEST/"artifact_index.json",[artifact(p) for p in sorted(DEST.iterdir())])
    print(json.dumps(dict(status="complete",sensor_acc_RMS=report["sensor_head_acceleration_RMS_m_s2"],
        head_net_displacement_m={r["arm"]:r["head_horizontal_net_displacement_m"] for r in table},
        constant_velocity_acceleration_max_difference=difference,model_forwards=0)))


if __name__=="__main__":diagnose()
