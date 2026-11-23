#!/usr/bin/env python3
"""Audit the frozen head32 semantic delivery without model forwards or GPU use."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/itm_rework/protocol/head32_semantics_20261014_v2"
RUN = ROOT / "outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2"
BUILD = ROOT / "outputs/itm_rework/paper/chinese_head32_semantics_20261014_v1"
OUTPUT = PROTOCOL / "audit.json"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    checks = []

    def check(name, passed, details=None):
        checks.append(dict(check=name, passed=bool(passed), details=details))

    plan = read(PROTOCOL / "plan.json")
    rows = read(RUN / "artifacts/rows.json")
    aggregates = read(RUN / "artifacts/aggregates.json")
    summary = read(RUN / "artifacts/summary.json")
    queue = read(RUN / "queue_status.json")
    ids = [example["motion_id"] for example in plan["examples"]]
    sources = [example["source_group_id"] for example in plan["examples"]]
    dataset = read(plan["dataset"]["path"])
    val = {record["motion_id"]: record for record in dataset["records"] if record["split"] == "val"}
    train_sources = {record["source_group_id"] for record in dataset["records"] if record["split"] == "train"}
    check("population_and_source_isolation", len(ids) == len(set(ids)) == len(set(sources)) == 32
          and set(ids) == set(val) and not train_sources.intersection(sources))
    parent_rows = read(plan["source_comparison"]["path"])
    check("same_population_as_control_table", len(parent_rows) == 128 and all(
        {row["motion_id"] for row in parent_rows if row["arm"] == arm} == set(ids)
        for arm in plan["arms"]))

    bound = [plan["source_comparison"], plan["source_summary"], plan["dataset"],
             *plan["assets"].values(), *plan["code"]]
    for example in plan["examples"]:
        bound.extend([example["input"], example["caption_source"], *example["predictions"].values()])
    changed = [item["path"] for item in bound if sha(ROOT / item["path"]) != item["sha256"]]
    check("frozen_inputs_assets_and_code", not changed, dict(checked=len(bound), changed=changed))

    contracts = []
    for example in plan["examples"]:
        record = val[example["motion_id"]]
        line = (ROOT / example["caption_source"]["path"]).read_text().splitlines()[example["caption_index"]]
        caption, _, start, end = line.split("#")
        valid = (record["source_group_id"] == example["source_group_id"]
                 and record["frames"] == example["frames"]
                 and record["caption_index"] == example["caption_index"]
                 and record["text"] == example["caption"] == caption
                 and float(start) == float(end) == 0)
        with np.load(ROOT / example["input"]["path"], allow_pickle=False) as ground:
            valid &= ground["motion"].shape == (example["frames"], 263)
            for prediction in example["predictions"].values():
                with np.load(ROOT / prediction["path"], allow_pickle=False) as result:
                    valid &= (result["normalized_humanml263"].shape == (1, 263, 1, example["frames"])
                              and result["frame_mask"].shape == (1, example["frames"])
                              and result["frame_mask"].all()
                              and np.array_equal(result["gt"][0], ground["gt"]))
        contracts.append(bool(valid))
    check("caption_length_mask_and_GT_identity", all(contracts), dict(sources=len(contracts), predictions=128))

    reference = np.load(RUN / "artifacts/GT_embeddings.npz")["motion"].astype(np.float64)
    mean_reference = reference.mean(0)
    centered_reference = (reference - mean_reference) / np.sqrt(len(reference) - 1)
    independent = []
    for aggregate in aggregates:
        arm = aggregate["arm"]
        with np.load(RUN / "artifacts" / (arm.replace(".", "_") + "_embeddings.npz")) as embedding:
            text = embedding["text"].astype(np.float64)
            motion = embedding["motion"].astype(np.float64)
            check("embedding_identity:" + arm, embedding["motion_ids"].tolist() == ids
                  and embedding["frames"].tolist() == [r["frames"] for r in plan["examples"]]
                  and text.shape == motion.shape == (32, 512)
                  and np.isfinite(text).all() and np.isfinite(motion).all())
        distance = np.linalg.norm(text[:, None] - motion[None, :], axis=-1)
        order = np.argsort(distance, axis=1, kind="stable")
        ranks = np.argmax(order == np.arange(32)[:, None], axis=1) + 1
        r_precision = [(ranks <= k).mean() for k in (1, 2, 3)]
        score = np.diag(distance)
        arm_rows = [row for row in rows if row["arm"] == arm]
        check("retrieval_and_matching:" + arm,
              [row["motion_id"] for row in arm_rows] == ids
              and [row["source_group_id"] for row in arm_rows] == sources
              and np.array_equal(ranks, [row["matched_motion_rank"] for row in arm_rows])
              and np.allclose(score, [row["matching_score"] for row in arm_rows], atol=5e-6, rtol=5e-6)
              and np.allclose(score.mean(), aggregate["matching_score"], atol=5e-6, rtol=5e-6)
              and np.array_equal(r_precision, aggregate["r_precision"]))
        centered = (motion - motion.mean(0)) / np.sqrt(len(motion) - 1)
        cross = centered_reference @ centered.T
        fid = (np.square(mean_reference - motion.mean(0)).sum()
               + np.square(centered_reference).sum() + np.square(centered).sum()
               - 2 * np.linalg.svd(cross, compute_uv=False).sum())
        check("independent_low_rank_FID:" + arm, abs(fid - aggregate["fid"]) < 1e-3,
              dict(official=aggregate["fid"], independent=float(fid), tolerance=1e-3))
        rng = np.random.RandomState(plan["diversity_seed"])
        first = rng.choice(32, plan["diversity_times"], replace=False)
        second = rng.choice(32, plan["diversity_times"], replace=False)
        diversity = np.linalg.norm(motion[first] - motion[second], axis=1).mean()
        full = np.linalg.norm(motion[:, None] - motion[None, :], axis=-1)[np.triu_indices(32, 1)].mean()
        check("independent_diversity:" + arm,
              np.isclose(diversity, aggregate["diversity"], atol=5e-6, rtol=5e-6)
              and np.isclose(full, aggregate["diversity_all_pairs"], atol=1e-10, rtol=1e-10))
        check("covariance_rank:" + arm, np.linalg.matrix_rank(centered) == aggregate["covariance_rank"] == 31)
        independent.append(dict(arm=arm, matching=float(score.mean()), r_precision=r_precision,
                                fid=float(fid), diversity=float(diversity), diversity_all_pairs=float(full)))

    worker = queue["worker"]
    check("bounded_queue_complete", queue["status"] == worker["status"] == "completed"
          and queue["elapsed_seconds"] < plan["absolute_seconds"]
          and worker["peak_allocated_bytes"] < plan["memory_bytes"]
          and worker["coembedding_batches"] == 7 and worker["evaluator_examples"] == 162
          and worker["numerics"] == plan["numerics"])
    check("scope_and_parity", summary["training_updates"] == summary["new_motion_generations"] == 0
          and summary["original_predictions_reused"] == 128 and summary["sampling_repetitions"] == 1
          and not summary["formal_test"] and not summary["conditional_multimodality_computed"]
          and summary["checkpoint_identity"] == plan["checkpoint_identity"]
          and summary["token_truncated_sources"] == 3
          and max(max(r["text_max_abs"], r["motion_max_abs"]) for r in summary["gt_single_batch_parity"]) < 2e-5)
    resolution = read(PROTOCOL.parent / "head32_semantics_20261014_v1/numeric_failure_resolution.json")
    check("failure_preserved_without_partial_reuse", sha(ROOT / resolution["original_code_snapshot"]) == resolution["sha256"]
          and read(ROOT / "outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v1/queue_status.json")["status"] == "failed"
          and not resolution["tolerance_changed"] and not resolution["partial_outputs_reused"])

    tex_dir = ROOT / "paper/latex-ITM/sec-cn"
    tex_files = sorted(tex_dir.glob("*.tex"))
    tex = "\n".join(path.read_text() for path in tex_files)
    paper_table = (tex_dir / "4_experiments.tex").read_text()
    report_path = ROOT / "docs/itm_rework/protocol/HEAD_VALIDATION32_SEMANTICS_20261014.md"
    report = report_path.read_text()
    names = {"GT": "GT参考", "MDM_text_g2.5": "MDM Text-only", "original_U100": "当前U100",
             "simple_text_imu": "简单Text＋IMU100", "simple_imu_only": "简单IMU-only100"}
    for row in aggregates:
        cells = [f"{v:.6f}" for v in [row["matching_score"], *row["r_precision"], row["fid"], row["diversity"]]]
        check("paper_and_report_semantic_cells:" + row["arm"],
              (names[row["arm"]] + " & " + " & ".join(cells)) in paper_table
              and ("| " + names[row["arm"]] + " | " + " | ".join(cells) + " |") in report)
    control = read(ROOT / "outputs/itm_rework/protocol/head_validation32_evaluation_20261010_v1/aggregates.json")
    fields = ["observed_relative_position_mean_m", "observed_relative_velocity_RMSE_m_s", "root_relative_MPJPE_m",
              "global_MPJPE_m", "root_path_RMSE_m", "observed_relative_jerk_mean_m_s3"]
    for row in control:
        cells = [f"{row['metrics'][key]:.6f}" for key in fields]
        check("control_table_preserved:" + row["arm"], names[row["arm"]] + " & " + " & ".join(cells) in paper_table)
    keys = re.findall(r"@\w+\s*\{([^,]+),", (tex_dir / "references.bib").read_text())
    citations = {key.strip() for match in re.findall(r"\\cite\w*\{([^}]+)\}", tex) for key in match.split(",")}
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex)
    check("latex_references_and_citations", not citations.difference(keys) and set(refs).issubset(labels)
          and len(labels) == len(set(labels)) and len(keys) == len(set(keys)))
    check("six_latex_tables", len(re.findall(r"\\begin\{table\*?\}", tex)) == 6)
    log = (BUILD / "main-cn.log").read_text()
    bad = [line for line in log.splitlines() if re.search(
        r"Undefined control sequence|undefined|Missing character|Overfull|^!|Font shape .* undefined", line)]
    check("xelatex_errors_references_fonts_and_overflow", not bad,
          dict(failures=bad, informational_underfull=[line for line in log.splitlines() if "Underfull" in line]))
    info = subprocess.check_output(["pdfinfo", str(BUILD / "main-cn.pdf")], text=True)
    check("pdf_seven_pages", bool(re.search(r"Pages:\s+7\b", info)))
    fonts = subprocess.check_output(["pdffonts", str(BUILD / "main-cn.pdf")], text=True).splitlines()[2:]
    check("pdf_fonts_embedded", bool(fonts) and all(re.search(r"\s+yes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$", row) for row in fonts), fonts)
    pdf_text = subprocess.check_output(["pdftotext", "-raw", str(BUILD / "main-cn.pdf"), "-"], text=True)
    check("pdf_metric_and_identity_text", all(f"{v:.6f}" in pdf_text for row in aggregates
          for v in [row["matching_score"], *row["r_precision"], row["fid"], row["diversity"]])
          and plan["checkpoint_identity"]["sha256"] in re.sub(r"\s", "", pdf_text))

    docs = [report_path, ROOT / "docs/itm_rework/README.md", ROOT / "paper/latex-ITM/README.md"]
    broken, link_count = [], 0
    for doc in docs:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", doc.read_text()):
            if "://" in target or target.startswith("#"):
                continue
            link_count += 1
            path = (doc.parent / target.split("#")[0]).resolve()
            if not path.exists() and path != OUTPUT:
                broken.append(dict(document=str(doc.relative_to(ROOT)), target=target))
    check("local_document_links", not broken, dict(checked=link_count, broken=broken))
    protected = read(ROOT / "docs/itm_rework/DISCUSSION_PROTOCOL_CHECK_20261012.json")["protected_material"]
    changes = [path for path, expected in protected.items() if sha(ROOT / path) != expected]
    check("historical_protected_material", not changes, dict(checked=len(protected), changed=changes))
    diff = subprocess.run(["git", "diff", "--check"], cwd=ROOT, text=True, capture_output=True)
    check("git_diff_check", diff.returncode == 0, diff.stdout + diff.stderr)

    artifact_paths = [PROTOCOL / "plan.json", Path(__file__), *tex_files, ROOT / "paper/latex-ITM/main-cn.tex",
                      tex_dir / "references.bib", BUILD / "main-cn.pdf", BUILD / "main-cn.log", *docs,
                      RUN / "artifacts/aggregates.json", RUN / "artifacts/rows.json", RUN / "artifacts/summary.json"]
    result = dict(version="head32-semantic-delivery-audit-v1", date="2026-10-14",
                  status="passed" if all(row["passed"] for row in checks) else "failed",
                  checks=checks, counts=dict(total=len(checks), passed=sum(row["passed"] for row in checks),
                                           semantic_table_cells=30, control_table_cells=24),
                  independent_cpu_metrics=independent,
                  visual_review=dict(pages=list(range(1, 8)), inspected_by="primary_agent",
                                     result="readable_tables_and_equations_no_clipping"),
                  execution_scope=dict(model_forwards=0, training_updates=0, new_generations=0),
                  weight_identity_verification="Inherited saved checkpoint identity; no checkpoint load or repeated weight hashing.",
                  artifacts=[dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for path in artifact_paths])
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], counts=result["counts"],
                          failures=[row for row in checks if not row["passed"]], audit=str(OUTPUT)), ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
