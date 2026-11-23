#!/usr/bin/env python3
"""Audit the head-view fix and saved-array drift explanation, without new forwards."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"outputs/itm_rework/analysis/diagnostics/head_drift_001539_20261014_v1"
DEST=ROOT/"docs/itm_rework/protocol/head_drift_001539_20261014_v1/audit.json"


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    checks=[]
    def check(name,passed,details=None):checks.append(dict(check=name,passed=bool(passed),details=details))
    report=read(DATA/"report.json");decode=read(DATA/"decode_check.json")
    check("source_and_same_conditions",report["source_group_id"]=="AMASS/BMLmovi/Subject_74_F_MoSh/Subject_74_F_2_poses.npz"
        and all(all(v.values()) for v in report["identical_paired_and_textoff_inputs"].values())
        and report["same_sampling_noise"] and not report["sensor_noise_injection"])
    changed=[r["path"] for r in report["sources"]+read(DATA/"artifact_index.json") if sha(r["path"])!=r["sha256"]]
    check("diagnostic_source_and_asset_fingerprints",not changed,changed)
    check("analytic_invariance_only",report["analytic_counterexample"]["all_joint_second_difference_max_abs_m_s2"]<1e-9
        and report["analytic_counterexample"]["orientation_unchanged"] and all(v==0 for v in report["scope"].values()))
    check("predicted_root_velocity_and_decoding",decode["status"]=="passed" and decode["CPU_decode_calls"]==2
        and decode["model_forwards"]==decode["new_generations"]==0
        and all(r["max_decode_difference_m"]<1e-5 and abs(r["root_horizontal_mean_speed_from_raw263_m_s"]-r["root_horizontal_mean_speed_from_decoded_path_m_s"])<1e-6 for r in decode["results"]))
    browser_path=ROOT/"outputs/itm_rework/analysis/frontend_head_trajectory_check_20261014_v2/browser_check.json"
    browser=read(browser_path)
    check("real_browser_head_view_and_LAN",browser["status"]=="passed" and browser["source_pages"]==64
        and browser["head_trajectory_joint"]==15 and browser["LAN_HTTP_status"]==200
        and browser["top_view_direction_max_error"]<1e-10 and not browser["console_errors"]
        and browser["body_separate_from_inset"]["min"]>94 and browser["body_separate_from_inset"]["max"]<280)
    service=read(ROOT/"outputs/itm_rework/analysis/frontend-service.json")
    check("explicit_LAN_authorization_and_binding",service["host"]=="0.0.0.0" and service["port"]==8001
        and "explicitly allowed LAN" in service["authorization"])
    prior=read(ROOT/"docs/itm_rework/protocol/head32_semantics_20261014_v2/audit.json")
    paper=[r for r in prior["artifacts"] if r["path"].startswith("paper/")]
    check("paper_preserved",all(sha(ROOT/r["path"])==r["sha256"] for r in paper))
    protected=read(ROOT/"docs/itm_rework/DISCUSSION_PROTOCOL_CHECK_20261012.json")["protected_material"]
    check("historical_material_preserved",all(sha(ROOT/path)==expected for path,expected in protected.items()))
    documents=[ROOT/"docs/itm_rework/protocol/HEAD_DRIFT_001539_AND_VIEW_FIX_20261014.md",
        ROOT/"docs/itm_rework/README.md",ROOT/"docs/itm_rework/EXPERIMENT_WORKFLOW_20261014.md"]
    missing=[]
    for doc in documents:
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)",doc.read_text()):
            if "://" not in link:
                target=(doc.parent/link.split("#")[0]).resolve()
                if not target.exists() and target!=DEST:missing.append(link)
    check("local_links_resolve",not missing,missing)
    diff=subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True,text=True)
    check("git_diff_check",diff.returncode==0,diff.stdout+diff.stderr)
    paths=[*documents,Path(__file__),DATA/"report.json",DATA/"decode_check.json",browser_path,
        ROOT/"src/itm/demo/static/experiment-review.html",ROOT/"src/itm/demo/static/experiment-review.js",
        ROOT/"src/itm/demo/static/experiment-review.css",ROOT/"src/itm/demo/static/review-geometry.js",
        ROOT/"tests/test_review_geometry.cjs",ROOT/"scripts/check_head_experiment_frontend.cjs"]
    result=dict(date="2026-10-14",status="passed" if all(r["passed"] for r in checks) else "failed",checks=checks,
        counts=dict(total=len(checks),passed=sum(r["passed"] for r in checks)),
        geometry_tests=dict(observed_result="3 tests passed with node tests/test_review_geometry.cjs",file= str((ROOT/"tests/test_review_geometry.cjs").relative_to(ROOT))),
        execution_scope=dict(model_forwards=0,new_generations=0,training_updates=0,CPU_decode_calls=2),
        artifacts=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in paths])
    DEST.parent.mkdir(parents=True,exist_ok=True);DEST.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(status=result["status"],counts=result["counts"],failures=[r for r in checks if not r["passed"]]),ensure_ascii=False))
    return 0 if result["status"]=="passed" else 1


if __name__=="__main__":raise SystemExit(main())
