#!/usr/bin/env python3
"""CPU quantitative analysis of the completed head32 interventions and saved controls."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch

from evaluate_head_semantics import load_evaluator
from itm.metrics.humanml_semantics import evaluator_features, padded_motion, restore_embedding_order
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from itm.models.mdm_correction import artifact, read, verify
from run_expanded_canonical_training import ROOT, write

SEMANTIC_RUN = ROOT / "outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2/artifacts"
CONTROL_RUN = ROOT / "outputs/itm_rework/protocol/head_validation32_evaluation_20261010_v1"


def quality_proxy(motion, gt_contacts):
    """Joint/floor proxies; these are not SMPL sensor closure or contact certification."""
    feet = np.asarray(motion, dtype=np.float64)[:, [7, 10, 8, 11]]
    coverage = gt_contacts[:-1].astype(bool)
    speed = np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0) * 20, axis=-1)
    penetration = np.maximum(-feet[:, :, 1], 0)
    return dict(GT_contact_coverage=float(coverage.mean()), GT_contact_stencils=int(coverage.sum()),
                GT_contact_horizontal_speed_proxy_m_s=float(speed[coverage].mean()) if coverage.any() else None,
                floor_penetration_mean_proxy_m=float(penetration.mean()),
                floor_penetration_max_proxy_m=float(penetration.max()),
                foot_below_floor_5mm_fraction_proxy=float((feet[:, :, 1] < -.005).mean()))


def complete_metric_means(group):
    """Only equal-denominator columns enter the common aggregate; keep missing keys explicit."""
    numeric = [{key for key,value in row["metrics"].items()
                if isinstance(value,(float,int)) and not isinstance(value,bool)} for row in group]
    common = set.intersection(*numeric)
    omitted = set.union(*numeric) - common
    return ({key:float(np.mean([row["metrics"][key] for row in group])) for key in sorted(common)}, sorted(omitted))


def analyze(plan_path, run, output):
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    torch.set_num_threads(2)
    plan, status = read(plan_path), read(run / "queue_status.json")
    if status["status"] != "completed" or any(status["worker"][k] != v for k,v in plan["counts"].items()):
        raise ValueError("Complete frozen64 queue required")
    dataset = read(verify(plan["dataset"]))
    records = {r["motion_id"]:r for r in dataset["records"]}
    semantic_plan = read(verify(plan["original_comparison"]))
    for item in semantic_plan["assets"].values():
        verify(item)
    examples = semantic_plan["examples"]
    ids = [r["motion_id"] for r in examples]
    old_control_rows = read(CONTROL_RUN / "rows.json")
    old_semantic_rows = read(SEMANTIC_RUN / "rows.json")
    control_index = {(r["arm"],r["motion_id"]):r for r in old_control_rows}
    semantic_index = {(r["arm"],r["motion_id"]):r for r in old_semantic_rows}
    sources, generated, reference, contacts = {}, {}, {}, {}
    new_control = []
    gate_differences = []
    for example in examples:
        mid = example["motion_id"]
        with np.load(verify(records[mid]["input"]), allow_pickle=False) as z:
            reference[mid] = z["gt"].copy()
            raw = z["motion"] * np.load(verify(dataset["motion_std"])) + np.load(verify(dataset["motion_mean"]))
            contact = raw[:, -4:]
            if not np.allclose(contact, np.rint(contact), atol=2e-5) or not np.isin(np.rint(contact), [0,1]).all():
                raise ValueError("GT contact feature must be binary")
            contacts[mid] = np.rint(contact).astype(bool)
        sources[mid] = dict(example["predictions"])
        for arm in ("imu_off", "text_off"):
            path = run / "artifacts" / f"val-{mid}-head-{arm}.npz"
            metadata = read(path.with_suffix(".json"))
            if metadata["checkpoint"] != plan["checkpoint"] or metadata["raw_backbone_bypass"]:
                raise ValueError("Model identity or gate changed")
            if metadata["condition_presence"] != dict(text=arm != "text_off", imu=arm != "imu_off"):
                raise ValueError("Condition intervention mismatch")
            sources[mid][arm] = metadata["final"]
            old_path = verify(example["predictions"]["original_U100"])
            old_metadata = read(old_path.with_suffix(".json"))
            if metadata["random_plans"] != old_metadata["random_plans"]:
                raise ValueError("Addressed sample noise changed")
        for arm, source in sources[mid].items():
            with np.load(verify(source), allow_pickle=False) as z:
                if (z["motion"].shape != (1,example["frames"],22,3) or not z["frame_mask"].all()
                        or not np.array_equal(z["gt"][0],reference[mid])):
                    raise ValueError("Full sequence/GT identity mismatch")
                motion = z["motion"][0].copy()
                feature = z["normalized_humanml263"][0,:,0].T.copy()
            generated[(arm,mid)] = dict(motion=motion, feature=feature)
            if arm in ("imu_off", "text_off"):
                metrics = evaluate_motion(motion, reference[mid], "head")
                metrics.update(evaluate_sensor_relative(motion, reference[mid], "head"))
                new_control.append(dict(arm=arm, motion_id=mid, source_group_id=example["source_group_id"],
                    split="val", sensor_config="head", frames=example["frames"], status="valid", source=source, metrics=metrics))
            if time.monotonic()-started > 180:
                raise TimeoutError("CPU input/metric phase budget")
        gate_differences.append(dict(motion_id=mid,
            feature_max_abs=float(np.max(np.abs(generated[("imu_off",mid)]["feature"]-generated[("MDM_text_g2.5",mid)]["feature"]))),
            joint_max_abs_m=float(np.max(np.abs(generated[("imu_off",mid)]["motion"]-generated[("MDM_text_g2.5",mid)]["motion"])))))

    # Same official encoders and FP32 settings; cached text/GT embeddings stay bound.
    torch.set_float32_matmul_precision("highest")
    evaluator, vectorizer = load_evaluator(semantic_plan, torch.device("cpu"))
    caption_lengths = np.array([r["caption_length"] for r in examples], dtype=np.int64)
    lengths = np.array([r["frames"] for r in examples], dtype=np.int64)
    words, positions = [], []
    for row in examples:
        entries = [vectorizer[token] for token in row["tokens"]]
        words.append(np.stack([item[0] for item in entries]).astype(np.float32))
        positions.append(np.stack([item[1] for item in entries]).astype(np.float32))
    words, positions = np.stack(words), np.stack(positions)
    means = [np.load(verify(semantic_plan["assets"][key])).astype(np.float32)
             for key in ("source_mean", "source_std", "evaluator_mean", "evaluator_std")]
    with np.load(SEMANTIC_RUN / "GT_embeddings.npz") as z:
        gt_text, gt_motion = z["text"].copy(), z["motion"].copy()
        if z["motion_ids"].tolist() != ids:
            raise ValueError("GT embedding ID mismatch")
    from data_loaders.humanml.utils.metrics import (calculate_activation_statistics, calculate_frechet_distance,
        calculate_matching_score, calculate_R_precision, calculate_diversity)
    gt_mu, gt_cov = calculate_activation_statistics(gt_motion)
    caption_order = np.argsort(caption_lengths)[::-1].copy()
    motion_order = np.argsort(lengths[caption_order])[::-1].copy()
    output.mkdir(parents=True)
    semantic_aggregates = read(SEMANTIC_RUN / "aggregates.json")
    cpu_parity = []
    for arm in ("imu_off", "text_off"):
        features = np.stack([padded_motion(evaluator_features(generated[(arm,mid)]["feature"], *means), record["frames"])
                             for mid,record in zip(ids,examples)])
        with torch.inference_mode():
            text, motion = evaluator.get_co_embeddings(torch.from_numpy(words[caption_order]),
                torch.from_numpy(positions[caption_order]), torch.from_numpy(caption_lengths[caption_order]),
                torch.from_numpy(features[caption_order]), torch.from_numpy(lengths[caption_order]))
        text, motion = [restore_embedding_order(x.numpy(), caption_order, motion_order) for x in (text,motion)]
        np.testing.assert_allclose(text, gt_text, atol=2e-5, rtol=2e-5)
        cpu_parity.append(dict(arm=arm, text_max_abs=float(np.max(abs(text-gt_text)))))
        mu, cov = calculate_activation_statistics(motion)
        fid = float(calculate_frechet_distance(gt_mu, gt_cov, mu, cov))
        scores = calculate_matching_score(gt_text, motion)
        distances = np.linalg.norm(gt_text.astype(np.float64)[:,None]-motion.astype(np.float64)[None],axis=-1)
        ranks = np.argmax(np.argsort(distances,axis=1)==np.arange(32)[:,None],axis=1)+1
        precision = calculate_R_precision(gt_text,motion,3).mean(0)
        np.testing.assert_allclose(scores,np.diag(distances),atol=5e-6,rtol=5e-6)
        np.testing.assert_array_equal(precision,[(ranks<=k).mean() for k in (1,2,3)])
        np.random.seed(semantic_plan["diversity_seed"])
        diversity = float(calculate_diversity(motion,30))
        if not np.isfinite([fid,diversity,*scores]).all() or fid < -1e-3:
            raise FloatingPointError("Invalid semantic result")
        centered = (motion.astype(np.float64)-motion.mean(0,dtype=np.float64))/np.sqrt(31)
        gt_centered = (gt_motion.astype(np.float64)-gt_motion.mean(0,dtype=np.float64))/np.sqrt(31)
        independent_fid = (np.square(motion.mean(0,dtype=np.float64)-gt_motion.mean(0,dtype=np.float64)).sum()
            + np.square(centered).sum()+np.square(gt_centered).sum()
            - 2*np.linalg.svd(gt_centered @ centered.T,compute_uv=False).sum())
        if abs(independent_fid-fid)>1e-3:
            raise ValueError("Independent FID formula disagreement")
        semantic_aggregates.append(dict(arm=arm,planned_n=32,valid_n=32,matching_score=float(scores.mean()),
            r_precision=precision.tolist(),fid=fid,diversity=diversity,covariance_rank=31,
            independent_low_rank_fid=float(independent_fid),multimodality=None))
        for mid,score,rank in zip(ids,scores,ranks):
            semantic_index[(arm,mid)] = dict(arm=arm,motion_id=mid,matching_score=float(score),matched_motion_rank=int(rank))
        np.savez_compressed(output/(arm+"_embeddings.npz"),motion_ids=np.array(ids),text=gt_text,motion=motion,frames=lengths)

    for row in new_control:
        control_index[(row["arm"],row["motion_id"])] = row
    arms = list(plan["reused_predictions"][ids[0]]) + ["imu_off","text_off"]
    combined = []
    for mid in ids:
        for arm in arms:
            row = dict(control_index[(arm,mid)])
            row["semantic"] = semantic_index[(arm,mid)]
            row["quality_proxies"] = quality_proxy(generated[(arm,mid)]["motion"],contacts[mid])
            combined.append(row)
    aggregates = []
    for arm in arms:
        group = [r for r in combined if r["arm"]==arm]
        metrics, omitted = complete_metric_means(group)
        proxy = {}
        for key in group[0]["quality_proxies"]:
            values = [r["quality_proxies"][key] for r in group if r["quality_proxies"][key] is not None]
            proxy[key] = dict(mean=float(np.mean(values)) if values else None,valid_n=len(values))
        aggregates.append(dict(arm=arm,planned_n=32,valid_n=32,metrics=metrics,omitted_incomplete_metric_keys=omitted,quality_proxies=proxy,
            semantic=next(r for r in semantic_aggregates if r["arm"]==arm)))
    lookup = {r["arm"]:r for r in aggregates}
    contrasts = []
    for control in ("imu_off","text_off"):
        for key in ("observed_relative_position_mean_m","observed_relative_velocity_RMSE_m_s",
                    "root_relative_MPJPE_m","global_MPJPE_m","root_path_RMSE_m","observed_relative_jerk_mean_m_s3"):
            paired = lookup["original_U100"]["metrics"][key]
            other = lookup[control]["metrics"][key]
            differences = [control_index[("original_U100",mid)]["metrics"][key]-control_index[(control,mid)]["metrics"][key] for mid in ids]
            contrasts.append(dict(paired="original_U100",control=control,metric=key,paired_mean=paired,control_mean=other,
                paired_vs_control_percent=100*(paired/other-1) if other else None,
                paired_lower_sources=sum(v<0 for v in differences),valid_n=32))
    write(output/"rows.json",combined)
    write(output/"aggregates.json",aggregates)
    write(output/"contrasts.json",contrasts)
    write(output/"gate_comparison.json",gate_differences)
    write(output/"sources.json",sources)
    write(output/"summary.json",dict(status="complete",methods=6,sources_per_method=32,rows=192,
        new_generations=64,training_updates=0,CPU_semantic_batches=2,CPU_semantic_examples=64,
        evaluator_precision="FP32 CPU for new motion embeddings; bound prior strict-FP32 GT/text reused after text parity gate2e-5.",
        CPU_text_parity=cpu_parity,elapsed_seconds=time.monotonic()-started,
        formal_test=False,sampling_repetitions=1,conditional_multimodality_computed=False,
        contact_status="GT HumanML feature contact and y=0 floor joint proxies only; no action/support/contact certification.",
        airborne_status="not_scored_without_action_review",strict_sensor_closure=False,
        plan=artifact(plan_path),checkpoint=plan["checkpoint"],analyzer=artifact(Path(__file__))))
    print(read(output/"summary.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("plan","run","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    analyze(args.plan.resolve(),args.run.resolve(),args.output.resolve())
