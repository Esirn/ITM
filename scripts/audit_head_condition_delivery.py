#!/usr/bin/env python3
"""Verify saved interventions, equal-denominator metrics, and frontend assets on CPU."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"docs/itm_rework/protocol/head32_condition_contribution_20261014_v1"
RUN = ROOT/"outputs/itm_rework/method/head32_condition_contribution_authorized_20261014_v1"
EVAL = ROOT/"outputs/itm_rework/protocol/head32_condition_contribution_evaluation_20261014_v2"
ANALYSIS = ROOT/"outputs/itm_rework/analysis"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    checks=[]
    def check(name,passed,details=None):
        checks.append(dict(check=name,passed=bool(passed),details=details))
    plan,queue,summary=read(PROTOCOL/"plan.json"),read(RUN/"queue_status.json"),read(EVAL/"summary.json")
    check("GPU_queue_complete_and_bounded",queue["status"]=="completed"
          and all(queue["worker"][key]==value for key,value in plan["counts"].items())
          and queue["elapsed_seconds"]<plan["absolute_seconds"]
          and queue["worker"]["peak_allocated_bytes"]<plan["memory_bytes"])
    expected=plan["expected_artifacts"]+plan["input_artifacts"]
    changed=[r["path"] for r in expected if sha(ROOT/r["path"])!=r["sha256"]]
    check("frozen_dependencies_unchanged",not changed,dict(checked=len(expected),changed=changed))
    old_semantic=read(plan["original_comparison"]["path"])
    ids=[r["motion_id"] for r in old_semantic["examples"]]
    rows,aggregates=read(EVAL/"rows.json"),read(EVAL/"aggregates.json")
    arms={r["arm"] for r in aggregates}
    check("common_population",len(rows)==192 and len(arms)==6 and len(ids)==len(set(ids))==32
          and all({r["motion_id"] for r in rows if r["arm"]==arm}==set(ids) for arm in arms))
    differences=[];scalar_count=0;noise_count=0;source_count=0
    lookup={(r["arm"],r["motion_id"]):r for r in rows}
    for row in rows:
        path=ROOT/row["source"]["path"]
        if sha(path)!=row["source"]["sha256"]:
            raise ValueError("Saved prediction changed: "+str(path))
        source_count+=1
        with np.load(path,allow_pickle=False) as z:
            p,g=z["motion"][0].astype(np.float64),z["gt"][0].astype(np.float64)
            if p.shape!=g.shape or p.shape!=(row["frames"],22,3) or not z["frame_mask"].all():
                raise ValueError("Complete-length shape/mask mismatch")
        local_p=p[:,15]-p[:,0];local_g=g[:,15]-g[:,0];error=p-g
        computed={"observed_relative_position_mean_m":np.linalg.norm(local_p-local_g,axis=-1).mean(),
            "observed_relative_velocity_RMSE_m_s":np.sqrt(np.mean(np.sum(np.square(np.diff(local_p-local_g,axis=0)*20),axis=-1))),
            "root_relative_MPJPE_m":np.linalg.norm((p-p[:,0:1])-(g-g[:,0:1]),axis=-1).mean(),
            "global_MPJPE_m":np.linalg.norm(error,axis=-1).mean(),
            "root_path_RMSE_m":np.sqrt(np.mean(np.sum(np.square(error[:,0]),axis=-1))),
            "observed_relative_jerk_mean_m_s3":np.linalg.norm(np.diff(local_p,n=3,axis=0)*8000,axis=-1).mean(),
            "jerk_absolute_m_s3":np.linalg.norm(np.diff(p,n=3,axis=0)*8000,axis=-1).mean()}
        for key,value in computed.items():
            scalar_count+=1
            if not np.isclose(value,row["metrics"][key],rtol=1e-9,atol=1e-9):
                differences.append(dict(arm=row["arm"],motion_id=row["motion_id"],metric=key,computed=float(value),saved=row["metrics"][key]))
        if row["arm"] in ("imu_off","text_off"):
            metadata=read(path.with_suffix(".json"))
            paired=read((ROOT/lookup[("original_U100",row["motion_id"])]["source"]["path"]).with_suffix(".json"))
            if metadata["random_plans"]!=paired["random_plans"] or metadata["raw_backbone_bypass"]:
                raise ValueError("Noise or gate mismatch")
            noise_count+=1
    check("independent_control_formulas",not differences,dict(scalars=scalar_count,differences=differences))
    check("prediction_identity_and_matched_noise",source_count==192 and noise_count==64)
    check("exact_IMU_off_backbone_equivalence",all(r["feature_max_abs"]==r["joint_max_abs_m"]==0 for r in read(EVAL/"gate_comparison.json")))
    for aggregate in aggregates:
        arm=aggregate["arm"]
        group=[r for r in rows if r["arm"]==arm]
        check("equal_denominator_aggregate:"+arm,aggregate["valid_n"]==32 and all(
            np.isclose(np.mean([r["metrics"][key] for r in group]),value,atol=1e-12,rtol=1e-12)
            for key,value in aggregate["metrics"].items()))
    gt=np.load(ROOT/"outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2/artifacts/GT_embeddings.npz")
    semantic_checks=[]
    for arm in ("imu_off","text_off"):
        embedding=np.load(EVAL/(arm+"_embeddings.npz"))
        text,motion=embedding["text"].astype(np.float64),embedding["motion"].astype(np.float64)
        distance=np.linalg.norm(text[:,None]-motion[None],axis=-1)
        ranks=np.argmax(np.argsort(distance,axis=1)==np.arange(32)[:,None],axis=1)+1
        actual=next(r["semantic"] for r in aggregates if r["arm"]==arm)
        a=(motion-motion.mean(0))/np.sqrt(31)
        reference=gt["motion"].astype(np.float64);b=(reference-reference.mean(0))/np.sqrt(31)
        fid=np.square(motion.mean(0)-reference.mean(0)).sum()+np.square(a).sum()+np.square(b).sum()-2*np.linalg.svd(b@a.T,compute_uv=False).sum()
        semantic_checks.append(embedding["motion_ids"].tolist()==ids and np.isclose(distance.diagonal().mean(),actual["matching_score"],atol=5e-6,rtol=5e-6)
            and np.array_equal([(ranks<=k).mean() for k in (1,2,3)],actual["r_precision"])
            and abs(fid-actual["fid"])<1e-3 and np.linalg.matrix_rank(a)==31)
    check("new_semantic_metrics_independent_replay",all(semantic_checks))
    check("scope_and_cpu_text_parity",not summary["formal_test"] and summary["training_updates"]==0
          and summary["new_generations"]==64 and summary["CPU_semantic_examples"]==64
          and max(r["text_max_abs"] for r in summary["CPU_text_parity"])<2e-5)
    index_count=0;svg_count=0;out_of_cell=0
    for folder in sorted(ANALYSIS.glob("head32-*-20261014-v1")):
        manifest=read(folder/"step.json")
        check("frontend_population:"+folder.name,len(manifest["cases"])==32 and manifest["status"]=="complete")
        for item in read(folder/"artifact_index.json")+read(folder/"snapshot_index.json")["assets"]:
            if sha(item["path"])!=item["sha256"]:
                raise ValueError("Exported frontend asset changed")
            index_count+=1
        for case in manifest["cases"]:
            exported=read(folder/(case["motion_id"]+".json"))
            if len(exported["panels"])!=5 or exported["timestamps"]!=list(np.arange(case["frames"],dtype=np.float32)/20):
                raise ValueError("Frontend time/panels changed")
            tree=ET.parse(folder/"snapshots"/(case["motion_id"]+".svg"));svg_count+=1
            rects=[r for r in tree.getroot() if r.tag.endswith("rect") and r.attrib.get("height")=="142"]
            polys=[r for r in tree.getroot() if r.tag.endswith("polyline")]
            for i,rect in enumerate(rects):
                lo=float(rect.attrib["x"]);hi=lo+float(rect.attrib["width"])
                points=[tuple(map(float,v.split(','))) for line in polys[i*5:(i+1)*5] for v in line.attrib["points"].split()]
                if min(v[0] for v in points)<lo or max(v[0] for v in points)>hi:out_of_cell+=1
    check("frontend_asset_identity_and_snapshot_bounds",svg_count==64 and out_of_cell==0,dict(assets=index_count,SVG_sheets=svg_count,out_of_cell=out_of_cell))
    browser=read(ANALYSIS/"frontend_check_20261014_v2/browser_check.json")
    check("real_browser_review",browser["status"]=="passed" and browser["source_pages"]==64
          and browser["all_frame_renders"]==6826 and not browser["console_errors"])
    protected=read(ROOT/"docs/itm_rework/DISCUSSION_PROTOCOL_CHECK_20261012.json")["protected_material"]
    check("historical_material_preserved",all(sha(ROOT/path)==expected for path,expected in protected.items()))
    paper=[r for r in read(ROOT/"docs/itm_rework/protocol/head32_semantics_20261014_v2/audit.json")["artifacts"] if r["path"].startswith("paper/")]
    check("paper_unchanged_this_step",all(sha(ROOT/r["path"])==r["sha256"] for r in paper))
    documents=[ROOT/"docs/itm_rework/EXPERIMENT_WORKFLOW_20261014.md",ROOT/"docs/itm_rework/protocol/HEAD32_CONDITION_CONTRIBUTION_20261014.md",ROOT/"docs/itm_rework/README.md"]
    missing=[]
    for doc in documents:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)",doc.read_text()):
            if "://" not in target and not (doc.parent/target.split("#")[0]).exists():missing.append(target)
    check("local_report_links",not missing,missing)
    result=subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True,text=True)
    check("git_diff_check",result.returncode==0,result.stdout+result.stderr)
    artifacts=[PROTOCOL/"plan.json",EVAL/"summary.json",EVAL/"aggregates.json",EVAL/"rows.json",*documents,Path(__file__),
        ROOT/"scripts/analyze_head_condition_contribution.py",ROOT/"src/itm/demo/static/experiment-review.html",
        ROOT/"src/itm/demo/static/experiment-review.js",ROOT/"src/itm/demo/static/experiment-review.css",
        ANALYSIS/"frontend_check_20261014_v2/browser_check.json"]
    result=dict(date="2026-10-14",status="passed" if all(r["passed"] for r in checks) else "failed",
        checks=checks,counts=dict(total=len(checks),passed=sum(r["passed"] for r in checks),control_scalar_replays=scalar_count),
        execution_scope=dict(model_forwards=0,training_updates=0,new_generation=0),
        artifacts=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in artifacts])
    (PROTOCOL/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(status=result["status"],counts=result["counts"],failures=[r for r in checks if not r["passed"]]),ensure_ascii=False))
    return 0 if result["status"]=="passed" else 1


if __name__=="__main__":
    raise SystemExit(main())
