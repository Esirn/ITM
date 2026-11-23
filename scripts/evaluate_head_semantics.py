#!/usr/bin/env python
"""Freeze and execute one bounded semantic evaluation of the cached 32head panel."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from itm.data.caption_time import parse_timed_caption
from itm.metrics.humanml_semantics import (
    all_pair_diversity, evaluator_features, padded_motion,
    restore_embedding_order, retrieval_rows, text_tokens,
)

ROOT = Path(__file__).resolve().parents[1]
MDM = Path("/home/a200/0relatedworks/motion-diffusion-model")
ARMS = ("MDM_text_g2.5", "original_U100", "simple_text_imu", "simple_imu_only")
BASE = ROOT / "outputs/itm_rework/protocol/head_validation32_evaluation_20261010_v1"
DATA = ROOT / "outputs/itm_rework/method/expanded_canonical_inputs_20261009_v1/dataset.json"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def artifact(path):
    path = (ROOT / path).resolve()
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return dict(path=str(path), sha256=value.hexdigest())


def verify(entry):
    actual = artifact(entry["path"])
    if actual["sha256"] != entry["sha256"]:
        raise ValueError("Artifact identity changed: " + entry["path"])
    return Path(actual["path"])


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    dataset, comparison = read(DATA), read(BASE / "rows.json")
    records = {row["motion_id"]: row for row in dataset["records"] if row["split"] == "val"}
    if len(records) != 32 or len({r["source_group_id"] for r in records.values()}) != 32:
        raise ValueError("Exactly 32 unique validation sources required")
    train_groups = {r["source_group_id"] for r in dataset["records"] if r["split"] == "train"}
    if train_groups & {r["source_group_id"] for r in records.values()}:
        raise ValueError("Training/validation source overlap")
    index = {}
    for row in comparison:
        key = (row["arm"], row["motion_id"])
        if (key in index or row["arm"] not in ARMS or row["motion_id"] not in records
                or row["split"] != "val" or row["sensor_config"] != "head" or row["status"] != "valid"):
            raise ValueError("Invalid or duplicate common comparison row")
        index[key] = row
    if set(index) != {(arm, mid) for arm in ARMS for mid in records}:
        raise ValueError("Incomplete four-method population")
    examples = []
    for mid in sorted(records):
        record = records[mid]
        caption_artifacts = [a for a in record["source_pair_artifacts"] if a["path"].endswith("/caption.txt")]
        if len(caption_artifacts) != 1:
            raise ValueError("One bound source caption file required")
        text_path = verify(caption_artifacts[0])
        lines = [line for line in text_path.read_text().splitlines() if line.strip()]
        caption = parse_timed_caption(lines[record["caption_index"]])
        if caption.text != record["text"] or (caption.start, caption.end) != (0., 0.):
            raise ValueError("Selected complete caption differs from training/evaluation")
        tokens, caption_length, original_tokens = text_tokens(caption.tokens)
        examples.append(dict(
            motion_id=mid, source_group_id=record["source_group_id"], frames=record["frames"],
            caption=caption.text, caption_index=record["caption_index"], caption_length=caption_length,
            original_token_count=original_tokens, tokens=tokens, input=record["input"],
            caption_source=caption_artifacts[0],
            predictions={arm: index[arm, mid]["source"] for arm in ARMS},
        ))
    assets = dict(
        checkpoint=artifact(MDM / "t2m/text_mot_match/model/finest.tar"),
        evaluator_mean=artifact(MDM / "t2m/Comp_v6_KLD01/meta/mean.npy"),
        evaluator_std=artifact(MDM / "t2m/Comp_v6_KLD01/meta/std.npy"),
        source_mean=dataset["motion_mean"], source_std=dataset["motion_std"],
        glove_vectors=artifact(MDM / "glove/our_vab_data.npy"),
        glove_words=artifact(MDM / "glove/our_vab_words.pkl"),
        glove_index=artifact(MDM / "glove/our_vab_idx.pkl"),
    )
    code_paths = [
        Path(__file__), ROOT / "src/itm/metrics/humanml_semantics.py",
        ROOT / "src/itm/data/caption_time.py", ROOT / "scripts/itm_contended_gpu_preflight.py",
        MDM / "data_loaders/humanml/networks/evaluator_wrapper.py",
        MDM / "data_loaders/humanml/networks/modules.py",
        MDM / "data_loaders/humanml/utils/word_vectorizer.py",
        MDM / "data_loaders/humanml/utils/metrics.py",
    ]
    plan = dict(
        version="head32-semantic-comparison-v1", date="2026-10-14", mdm_root=str(MDM),
        source_comparison=artifact(BASE / "rows.json"), source_summary=artifact(BASE / "summary.json"),
        dataset=artifact(DATA), checkpoint_identity=read(BASE / "summary.json")["checkpoint"],
        assets=assets, code=[artifact(path) for path in code_paths], examples=examples,
        arms=list(ARMS), population=32, retrieval_candidates=32, max_frames=196, unit_length=4,
        text_maximum=20, diversity_times=30, diversity_seed=20261014,
        numerics=dict(dtype="float32", matmul_allow_tf32=False, cudnn_allow_tf32=False,
                      cudnn_benchmark=False, cudnn_deterministic=True, parity_atol=2e-5, parity_rtol=2e-5),
        counts=dict(coembedding_batches=7, evaluator_examples=162, generated_motions_reused=128,
                    GT_sequences=32, sampling_calls=0, training_updates=0),
        absolute_seconds=600, memory_bytes=8 * 1024**3,
        preferred_gpu_uuid=read(ROOT / "docs/itm_rework/GPU_DEVICE_PREFERENCE_20261008.json")["preferred_gpu_uuid"],
        normalization_scope="MDM source stats -> raw263 -> public T2M Comp_v6_KLD01 meta stats",
        temporal_scope="Full original clip; evaluator-zero right padding to196; official floor(T/4); no random crop/stretch",
        limits=["32 development sources, not test; one training state and K=1.",
                "Rank-deficient 512D covariance: FID is development-only.",
                "Original selected dataset caption; standard evaluator truncates to20 content tokens.",
                "No conditional Multimodality, strict sensor closure or new training."],
    )
    write(output, plan)
    print(dict(plan=str(output), sources=32, predictions=128, evaluator_examples=162), flush=True)


def load_evaluator(plan, device):
    import torch
    sys.path.insert(0, plan["mdm_root"])
    from data_loaders.humanml.networks.evaluator_wrapper import EvaluatorMDMWrapper, build_evaluators
    from data_loaders.humanml.utils.word_vectorizer import POS_enumerator, WordVectorizer
    # Exact official wrapper options, with an absolute asset directory instead of changing cwd.
    options = dict(dataset_name="humanml", device=device, dim_word=300, max_motion_length=196,
                   dim_pos_ohot=len(POS_enumerator), dim_motion_hidden=1024, max_text_len=20,
                   dim_text_hidden=512, dim_coemb_hidden=512, dim_pose=263,
                   dim_movement_enc_hidden=512, dim_movement_latent=512,
                   checkpoints_dir=plan["mdm_root"], unit_length=4)
    wrapper = EvaluatorMDMWrapper.__new__(EvaluatorMDMWrapper)
    wrapper.opt, wrapper.device = options, device
    wrapper.text_encoder, wrapper.motion_encoder, wrapper.movement_encoder = build_evaluators(options)
    for encoder in (wrapper.text_encoder, wrapper.motion_encoder, wrapper.movement_encoder):
        encoder.to(device).eval()
        encoder.requires_grad_(False)
    return wrapper, WordVectorizer(str(Path(plan["mdm_root"]) / "glove"), "our_vab")


def worker(plan_path, context_path, output):
    import torch
    plan, context = read(plan_path), read(context_path)
    state = dict(status="running", phase="input_validation", coembedding_batches=0,
                 evaluator_examples=0, peak_allocated_bytes=0, training_updates=0, sampling_calls=0)
    def check():
        if time.monotonic() >= context["deadline_monotonic"]:
            raise TimeoutError("Whole semantic queue deadline")
        if torch.cuda.is_initialized():
            state["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            if state["peak_allocated_bytes"] > plan["memory_bytes"]:
                raise MemoryError("Semantic evaluator allocator cap")
    def publish():
        write(context["status_path"], state)
    publish()
    try:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = plan["numerics"]["matmul_allow_tf32"]
        torch.backends.cudnn.allow_tf32 = plan["numerics"]["cudnn_allow_tf32"]
        torch.backends.cudnn.benchmark = plan["numerics"]["cudnn_benchmark"]
        torch.backends.cudnn.deterministic = plan["numerics"]["cudnn_deterministic"]
        torch.manual_seed(plan["diversity_seed"])
        state["numerics"] = plan["numerics"]
        device = torch.device("cuda:0")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["preferred_gpu_uuid"] or torch.cuda.device_count() != 1:
            raise ValueError("UUID isolation mismatch")
        output.mkdir(parents=True, exist_ok=False)
        means = [np.load(verify(plan["assets"][key])).astype(np.float32)
                 for key in ("source_mean", "source_std", "evaluator_mean", "evaluator_std")]
        batches = {"GT": []}
        batches.update({arm: [] for arm in ARMS})
        for example in plan["examples"]:
            check()
            with np.load(verify(example["input"]), allow_pickle=False) as source:
                frames = example["frames"]
                gt = source["gt"].copy()
                if source["motion"].shape != (frames, 263):
                    raise ValueError("GT feature length mismatch")
                batches["GT"].append(padded_motion(evaluator_features(source["motion"], *means), frames))
            for arm in ARMS:
                with np.load(verify(example["predictions"][arm]), allow_pickle=False) as predicted:
                    if (predicted["normalized_humanml263"].shape != (1, 263, 1, frames)
                            or predicted["frame_mask"].shape != (1, frames)
                            or not predicted["frame_mask"].all() or not np.array_equal(predicted["gt"][0], gt)):
                        raise ValueError("Prediction/GT/population identity mismatch")
                    normalized = predicted["normalized_humanml263"][0, :, 0].T
                    batches[arm].append(padded_motion(evaluator_features(normalized, *means), frames))
        for key in batches:
            batches[key] = np.stack(batches[key])
        evaluator, vectorizer = load_evaluator(plan, device)
        caption_lengths = np.array([r["caption_length"] for r in plan["examples"]], dtype=np.int64)
        lengths = np.array([r["frames"] for r in plan["examples"]], dtype=np.int64)
        words, positions = [], []
        for example in plan["examples"]:
            entries = [vectorizer[token] for token in example["tokens"]]
            words.append(np.stack([entry[0] for entry in entries]).astype(np.float32))
            positions.append(np.stack([entry[1] for entry in entries]).astype(np.float32))
        words, positions = np.stack(words), np.stack(positions)
        def embed(features, indices):
            check()
            if state["coembedding_batches"] >= plan["counts"]["coembedding_batches"]:
                raise RuntimeError("Embedding call budget")
            caption_order = np.argsort(caption_lengths[indices])[::-1].copy()
            motion_order = np.argsort(lengths[indices][caption_order])[::-1].copy()
            with torch.inference_mode():
                text, motion = evaluator.get_co_embeddings(
                    torch.from_numpy(words[indices][caption_order]),
                    torch.from_numpy(positions[indices][caption_order]),
                    torch.from_numpy(caption_lengths[indices][caption_order]),
                    torch.from_numpy(features[caption_order]),
                    torch.from_numpy(lengths[indices][caption_order]),
                )
            state["coembedding_batches"] += 1
            state["evaluator_examples"] += len(indices)
            text, motion = (restore_embedding_order(x.cpu().numpy(), caption_order, motion_order)
                            for x in (text, motion))
            if text.shape != (len(indices), 512) or motion.shape != text.shape or not np.isfinite(text).all() or not np.isfinite(motion).all():
                raise FloatingPointError("Embedding shape/value")
            check(); publish()
            return text, motion
        state["phase"] = "embedding"; publish()
        embeddings, texts = {}, {}
        for arm, batch in batches.items():
            texts[arm], embeddings[arm] = embed(batch, np.arange(32))
            np.testing.assert_allclose(texts[arm], texts["GT"], rtol=0, atol=1e-7)
            np.savez_compressed(output / (arm.replace(".", "_") + "_embeddings.npz"),
                                motion_ids=np.array([r["motion_id"] for r in plan["examples"]]),
                                text=texts[arm], motion=embeddings[arm], frames=lengths)
            print("embedded", arm, flush=True)
        parity = []
        for index in (0, 31):
            text, motion = embed(batches["GT"][[index]], np.array([index]))
            np.testing.assert_allclose(text[0], texts["GT"][index],
                                       atol=plan["numerics"]["parity_atol"], rtol=plan["numerics"]["parity_rtol"])
            np.testing.assert_allclose(motion[0], embeddings["GT"][index],
                                       atol=plan["numerics"]["parity_atol"], rtol=plan["numerics"]["parity_rtol"])
            parity.append(dict(motion_id=plan["examples"][index]["motion_id"],
                               text_max_abs=float(np.max(abs(text[0]-texts["GT"][index]))),
                               motion_max_abs=float(np.max(abs(motion[0]-embeddings["GT"][index])))))
        from data_loaders.humanml.utils.metrics import (
            calculate_activation_statistics, calculate_frechet_distance,
            calculate_matching_score, calculate_R_precision, calculate_diversity,
        )
        state["phase"] = "metrics"; publish()
        gt_mu, gt_cov = calculate_activation_statistics(embeddings["GT"])
        aggregates, rows = [], []
        for arm, motion in embeddings.items():
            check()
            scores = calculate_matching_score(texts[arm], motion)
            precision_rows = calculate_R_precision(texts[arm], motion, 3)
            alternative_scores, ranks, _ = retrieval_rows(texts[arm], motion)
            np.testing.assert_allclose(scores, alternative_scores, atol=5e-6, rtol=5e-6)
            # Near ties can differ through the official float32 distance formula.
            rank_agreement = np.array_equal(precision_rows, ranks[:, None] <= np.arange(1, 4))
            mu, cov = calculate_activation_statistics(motion)
            fid = float(calculate_frechet_distance(gt_mu, gt_cov, mu, cov))
            if not np.isfinite(fid) or fid < -1e-3:
                raise FloatingPointError("FID outside numeric tolerance")
            np.random.seed(plan["diversity_seed"])
            diversity = float(calculate_diversity(motion, plan["diversity_times"]))
            entry = dict(arm=arm, planned_n=32, valid_n=32,
                         matching_score=float(scores.mean()), r_precision=precision_rows.mean(0).tolist(),
                         fid=fid, diversity=diversity,
                         diversity_all_pairs=all_pair_diversity(motion),
                         covariance_rank=int(np.linalg.matrix_rank(cov)), embedding_dim=512,
                         alternative_retrieval_agrees=rank_agreement, multimodality=None,
                         multimodality_status="not_applicable_GT_or_deterministic" if arm in (
                             "GT", "simple_text_imu", "simple_imu_only") else "not_evaluated_K1")
            aggregates.append(entry)
            for example, score, rank in zip(plan["examples"], scores, ranks):
                rows.append(dict(arm=arm, motion_id=example["motion_id"], matching_score=float(score),
                                 matched_motion_rank=int(rank), source_group_id=example["source_group_id"]))
            print(json.dumps(entry), flush=True)
        for key in ("coembedding_batches", "evaluator_examples"):
            if state[key] != plan["counts"][key]:
                raise ValueError("Incomplete " + key)
        summary = dict(status="complete_head32_semantic_development_comparison",
                       formal_test=False, new_motion_generations=0, training_updates=0,
                       original_predictions_reused=128, methods=4, sources_per_method=32,
                       sampling_repetitions=1, conditional_multimodality_computed=False,
                       physical_contact_certified=False, strict_IMU_consistency_certified=False,
                       gt_single_batch_parity=parity, limitations=plan["limits"],
                       token_truncated_sources=sum(r["original_token_count"]>20 for r in plan["examples"]),
                       checkpoint_identity=plan["checkpoint_identity"])
        for name, value in [("aggregates", aggregates), ("rows", rows), ("summary", summary)]:
            write(output / (name + ".json"), value)
        write(output / "artifact_index.json", [artifact(path) for path in sorted(output.iterdir())])
        state.update(status="completed", phase="completed", semantic_metrics_computed=True)
        publish()
    except BaseException as error:
        state.update(status="failed", failure=dict(type=type(error).__name__, message=str(error)))
        publish()
        raise


def execute(plan_path, run):
    from itm_contended_gpu_preflight import preflight_gpu
    plan = read(plan_path)
    if run.exists():
        raise FileExistsError(run)
    for entry in [plan["source_comparison"], plan["source_summary"], plan["dataset"],
                  *plan["assets"].values(), *plan["code"]]:
        verify(entry)
    if read(ROOT / "docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json").get("authorized") is not True:
        raise ValueError("Standing GPU delegation required")
    run.mkdir(parents=True)
    started = time.monotonic()
    context = dict(plan=artifact(plan_path), deadline_monotonic=started+plan["absolute_seconds"],
                   status_path=str(run/"worker_status.json"), authorization="user_standing_delegation")
    write(run/"execution.json", context)
    try:
        with (Path("/tmp")/("itm-b0-"+plan["preferred_gpu_uuid"]+".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            def check():
                if time.monotonic() >= context["deadline_monotonic"]:
                    raise TimeoutError("Semantic parent deadline")
            preflight_gpu(plan["preferred_gpu_uuid"], evidence_dir=run/"preflight", check=check)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan["preferred_gpu_uuid"],
                       PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts"),
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                       "--context", str(run/"execution.json"), "--output", str(run/"artifacts")]
            with (run/"worker.log").open("x") as log:
                child = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = child.wait(timeout=max(.01,context["deadline_monotonic"]-time.monotonic()))
                except BaseException:
                    child.kill(); child.wait(); raise
            if code or read(run/"worker_status.json")["status"] != "completed":
                raise RuntimeError("Semantic worker failed: "+str(code))
            write(run/"queue_status.json",dict(status="completed",elapsed_seconds=time.monotonic()-started,
                                              worker=read(run/"worker_status.json")))
    except BaseException as error:
        write(run/"queue_status.json",dict(status="failed",elapsed_seconds=time.monotonic()-started,
                                          failure=dict(type=type(error).__name__,message=str(error))))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    sub = actions.add_parser("prepare"); sub.add_argument("--output",type=Path,required=True)
    sub = actions.add_parser("execute"); sub.add_argument("--plan",type=Path,required=True);sub.add_argument("--run",type=Path,required=True)
    sub = actions.add_parser("worker")
    for name in ("plan","context","output"):
        sub.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    if args.action=="prepare": prepare(args.output.resolve())
    elif args.action=="execute": execute(args.plan.resolve(),args.run.resolve())
    else: worker(args.plan.resolve(),args.context.resolve(),args.output.resolve())
