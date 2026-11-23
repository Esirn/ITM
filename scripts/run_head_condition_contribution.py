#!/usr/bin/env python3
"""Freeze and run the two missing-condition arms on all32 existing head sources."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from itm.models.mdm_correction import artifact, read, verify, encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm_contended_gpu_preflight import preflight_gpu
from run_expanded_canonical_sampling import SamplingGuard
from run_expanded_canonical_training import ROOT, write
from run_mdm_correction_worker import load_model, batch_inputs

BASE = ROOT / "docs/itm_rework/protocol/head_validation32_sampling_20261010_v1/plan.json"
SEMANTICS = ROOT / "docs/itm_rework/protocol/head32_semantics_20261014_v2/plan.json"


def condition_flags(y, condition):
    """Close a condition by explicit presence; retain true length and sensor slots."""
    if condition not in ("imu_off", "text_off"):
        raise ValueError("Only the frozen missing-condition arms are allowed")
    result = dict(y)
    result["text_condition_present"] = torch.full_like(y["text_condition_present"], condition != "text_off")
    result["imu_condition_present"] = torch.full_like(y["imu_condition_present"], condition != "imu_off")
    result["text_embed"] = torch.where(result["text_condition_present"][None, :, None], y["text_embed"], 0)
    # Exercise the trained wrapper's strict gate, rather than bypassing its layers.
    result["backbone_bypass"] = torch.zeros_like(y["imu_condition_present"])
    return result


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    base = read(BASE)
    semantic = read(SEMANTICS)
    dataset = read(verify(base["dataset"]))
    val = sorted((r for r in dataset["records"] if r["split"] == "val"), key=lambda r: r["motion_id"])
    if len(val) != 32 or [r["motion_id"] for r in val] != [r["motion_id"] for r in semantic["examples"]]:
        raise ValueError("Preserve the full32 development population")
    rows = [dict(motion_id=r["motion_id"], split="val", sensor_config="head", condition=condition,
                 frames=r["frames"], text_present=condition != "text_off", imu_present=condition != "imu_off",
                 case_id=f"val-{r['motion_id']}-head-{condition}",
                 noise_group=f"expanded-val-{r['motion_id']}-head", text_scale=2.5, imu_scale=1., joint_scale=1.)
            for r in val for condition in ("imu_off", "text_off")]
    frozen = list(base["expected_artifacts"]) + [artifact(BASE), artifact(SEMANTICS), artifact(Path(__file__)),
                                               artifact(ROOT / "tests/test_head_condition_contribution.py")]
    for item in frozen + base["input_artifacts"] + [base["checkpoint"]]:
        verify(item)
    plan = dict(version="head32-condition-contribution-v1", dataset=base["dataset"], checkpoint=base["checkpoint"],
                common=base["common"], seed=base["seed"], rows=rows, expected_artifacts=frozen,
                input_artifacts=base["input_artifacts"], original_comparison=artifact(SEMANTICS),
                reused_predictions={r["motion_id"]:r["predictions"] for r in semantic["examples"]},
                counts=dict(samples=64, mdm_calls=64000, encoder_calls=64, caption_calls=32, decodes=64),
                absolute_seconds=1800, memory_bytes=8 * 1024**3,
                preferred_gpu_uuid=base["preferred_gpu_uuid"],
                selection="All32 original val sources; no generated-result or semantic-score selection.",
                control="Current joint head+wrists U100 static_delta, all new observations head-only.",
                intervention="Explicit condition presence flags; fixed zero bias; IMU-off uses strict gate without raw-backbone bypass.",
                sampling="Same source-addressed noise, seed20261010, 1000DDPM, text2.5/IMU1/joint1 as saved paired and MDM.",
                scope="Development one training state/K1; no new training, test, mismatch, compatible text editing or conditional Multimodality.")
    output.mkdir(parents=True)
    write(output / "plan.json", plan)
    print(plan["counts"], flush=True)


def worker(plan_path, context_path, output):
    plan, context = read(plan_path), read(context_path)
    guard = SamplingGuard(context)
    handles = None
    try:
        if artifact(plan_path) != context["plan"] or os.environ.get("CUDA_VISIBLE_DEVICES") != context["gpu_uuid"]:
            raise ValueError("Frozen plan and isolated GPU required")
        for item in plan["expected_artifacts"] + plan["input_artifacts"]:
            verify(item)
        torch.set_num_threads(2)
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        dataset = read(verify(plan["dataset"]))
        records = {r["motion_id"]:r for r in dataset["records"]}
        mean, std = [np.load(verify(dataset[k])).astype(np.float32) for k in ("motion_mean", "motion_std")]
        checkpoint = torch.load(verify(plan["checkpoint"]), map_location="cpu", weights_only=True)
        model, diffusion, controlled, encoder, original, handles, backbone = load_model(
            SimpleNamespace(common=plan["common"], mean=mean, std=std), checkpoint, "cuda:0")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.register_forward_pre_hook(lambda module, args: guard.count("mdm_calls", plan["counts"]["mdm_calls"]))
        encoder.register_forward_pre_hook(lambda module, args: guard.count("encoder_calls", plan["counts"]["encoder_calls"]))
        guided = make_text_imu_guidance_model(model, mode="factorized", branch_execution="batched", bypass_encoder=original)
        guided.eval()
        output.mkdir(parents=True, exist_ok=False)
        guard.state["phase"] = "full_DDPM_sampling"
        with torch.no_grad():
            for mid in sorted({r["motion_id"] for r in plan["rows"]}):
                with np.load(verify(records[mid]["input"]), allow_pickle=False) as z:
                    item = {key:z[key].copy() for key in z.files}
                item["text"] = records[mid]["text"]
                item["sensor_mask"] = np.array([False, False, False, False, True, False])
                guard.count("caption_calls", plan["counts"]["caption_calls"])
                text = model.encode_text([item["text"]]).detach()
                for row in (r for r in plan["rows"] if r["motion_id"] == mid):
                    _, y = batch_inputs([item], [row], "cuda:0")
                    y["text_embed"] = text
                    y = condition_flags(y, row["condition"])
                    if row["imu_present"]:
                        y["imu_control"], y["imu_condition_present"] = encode_control(encoder, y, mode="static_delta")
                    else:
                        y["imu_control"] = torch.zeros((1, row["frames"], 512), device="cuda:0")
                    y["imu_control_mode"] = "static_delta"
                    y.pop("imu_reference")
                    y.update(text_scale=2.5, imu_scale=1., joint_scale=1.)
                    features, noise = sample_addressed_ddpm(guided, diffusion, y=y, lengths=y["lengths"],
                        case_ids=[row["noise_group"]], sample_seed=plan["seed"],
                        backbone_id=plan["common"]["backbone"]["sha256"], run_guard=guard)
                    guard.ensure_finite(features, "generated features")
                    joints = backbone.decode_motion(features)
                    guard.ensure_finite(joints, "decoded joints")
                    guard.state["decodes"] += 1
                    final = output / (row["case_id"] + ".npz")
                    np.savez_compressed(final, normalized_humanml263=features.cpu().numpy(), motion=joints.cpu().numpy(),
                        gt=item["gt"][None], frame_mask=y["imu_frame_mask"].cpu().numpy(),
                        acceleration=item["acceleration"][None], orientation=item["orientation"][None])
                    write(final.with_suffix(".json"), dict(row=row, checkpoint=plan["checkpoint"],
                        input=records[mid]["input"], random_plans=noise, final=artifact(final),
                        condition_presence=dict(text=bool(y["text_condition_present"].item()),
                                                imu=bool(y["imu_condition_present"].item())),
                        raw_backbone_bypass=False))
                    guard.state["samples"] += 1
                    guard.persist()
                    print("sampled", guard.state["samples"], "/64", row["case_id"], flush=True)
        for key, value in plan["counts"].items():
            if guard.state[key] != value:
                raise ValueError("Incomplete budget: " + key)
        guard.state.update(status="completed", phase="completed")
        guard.persist()
    except BaseException as error:
        guard.state.update(status="failed", failure=dict(type=type(error).__name__, message=str(error)))
        guard.persist()
        raise
    finally:
        if handles is not None:
            handles.remove()


def execute(plan_path, run):
    plan = read(plan_path)
    if run.exists():
        raise FileExistsError(run)
    for item in plan["expected_artifacts"] + plan["input_artifacts"]:
        verify(item)
    if read(ROOT / "docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json")["authorized"] is not True:
        raise ValueError("Standing GPU authorization required")
    run.mkdir(parents=True)
    start = time.monotonic()
    uuid = plan["preferred_gpu_uuid"]
    context = dict(plan=artifact(plan_path), gpu_uuid=uuid, deadline_monotonic=start+plan["absolute_seconds"],
                   memory_bytes=plan["memory_bytes"], status_path=str(run / "worker_status.json"),
                   authorized_by="user_standing_delegation", planned=plan["counts"])
    write(run / "execution.json", context)
    try:
        with (Path("/tmp") / ("itm-b0-" + uuid + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            def check():
                if time.monotonic() >= context["deadline_monotonic"]:
                    raise TimeoutError("Whole condition-contribution queue deadline")
            preflight_gpu(uuid, evidence_dir=run / "preflight", check=check)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts"),
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                       "--context", str(run/"execution.json"), "--output", str(run/"artifacts")]
            with (run / "worker.log").open("x") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = child.wait(timeout=max(.01, context["deadline_monotonic"]-time.monotonic()))
                except BaseException:
                    child.kill(); child.wait(); raise
            status = read(run / "worker_status.json")
            if code or status["status"] != "completed":
                raise RuntimeError("Condition sampling worker failed: " + str(code))
            write(run/"queue_status.json", dict(status="completed", elapsed_seconds=time.monotonic()-start, worker=status))
    except BaseException as error:
        write(run/"queue_status.json", dict(status="failed", elapsed_seconds=time.monotonic()-start,
              failure=dict(type=type(error).__name__, message=str(error))))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare_parser = actions.add_parser("prepare")
    prepare_parser.add_argument("--output", type=Path, required=True)
    execute_parser = actions.add_parser("execute")
    execute_parser.add_argument("--plan", type=Path, required=True)
    execute_parser.add_argument("--run", type=Path, required=True)
    worker_parser = actions.add_parser("worker")
    for key in ("plan", "context", "output"):
        worker_parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output.resolve())
    elif args.action == "execute":
        execute(args.plan.resolve(), args.run.resolve())
    else:
        worker(args.plan.resolve(), args.context.resolve(), args.output.resolve())
