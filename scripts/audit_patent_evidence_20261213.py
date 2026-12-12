"""Verify source membership, tabulated results, local links and real sensor timing."""
import json
import re
from pathlib import Path

import numpy as np

from itm.models.mdm_correction import ROOT, artifact, read, verify
from playground.wit_viewer import core

ANALYSIS = ROOT/"outputs/itm_rework/analysis"
DOC = ROOT/"paper/专利/ITeM-专利交底书.md"


def devices():
    output = []
    for folder in sorted(core.DATA_ROOT.iterdir()):
        if folder.name not in core.CONFIGS:
            continue
        record = core.build_record(folder.name)
        data = record["arrays"]
        t = data["timestamps"]
        lo,hi = record["summary"]["baseline_seconds"]
        selected = (t>=lo) & (t<=hi)
        axis = data["sensor_to_world"][selected,:,0]
        tip = 250 * axis
        rms_mm = np.sqrt(np.mean(np.sum((tip-tip.mean(0))**2,axis=1)))
        angle = np.rad2deg(np.arccos(np.clip(axis@axis[0],-1,1)))
        output.append(dict(record=folder.name,rate=record["summary"]["actual_sample_hz"],
                           frames=len(t),gaps=record["summary"]["missing_support_gaps"],
                           baseline=[lo,hi],samples=int(selected.sum()),p95_deg=float(np.quantile(angle,.95)),
                           rms_mm=float(rms_mm),source=artifact(folder/"data_0.bin")))
    assert len(output)==3
    return output


def population():
    plan = read(ANALYSIS/"forearm-half-grid-20261201-v1/plan.json")
    test = read(verify(plan["test_plan"]))
    ds = read(ROOT/"outputs/itm_rework/data/transpose_sites_inputs_20261104_v1/dataset.json")
    groups = {k:[r["source_group_id"] for r in ds["records"] if r["split"]==k] for k in ("train","val")}
    groups["test"] = [r["source_group_id"] for r in test["examples"]]
    assert [len(ids) for ids in groups.values()]==[1280,157,512]
    assert len(set().union(*groups.values()))==1949
    cal=read(verify(plan["calibration"]))
    limits=[]
    for slot in (0,1,4):
        values=cal["rows"][slot]
        assert {r["motion_id"] for r in values}=={r["motion_id"] for r in ds["records"] if r["split"]=="train"}
        limit=float(np.quantile([r["P95_error_m_s2"] for r in values],.99))
        assert limit==cal["thresholds_m_s2"][slot]
        limits.append(limit)
    return dict(unique=[len(x) for x in groups.values()],thresholds=limits)


def review_assets():
    counts = {}
    wrist_shifts = []
    for study, expected in (("forearm-axis",512),("forearm-lever",512),
                            ("forearm-writeback-grid",512),("asymmetric-forearm-leg",32),("forearm-rate",157)):
        folder = ANALYSIS/(study+"-20261213-v1")
        summary = read(folder/"summary.json")
        plan = read(verify(summary["plan"]))
        verify(plan.get("runner") or plan["source"])
        assert len(set(plan["review_ids"])) == summary["n"] == expected
        for mid in plan["review_ids"]:
            row = read(folder/"review"/(mid+".json"))
            assert row["mid"] == mid and set(row["motions"]) == set(row["metrics"])
            motions = np.asarray([row["gt"], *row["motions"].values()])
            assert motions.ndim == 4 and motions.shape[2:] == (22,3) and np.isfinite(motions).all()
            if study == "forearm-axis":
                before = np.asarray(row["motions"]["writeback"])[:,20:22]
                after = np.asarray(row["motions"]["combined"])[:,20:22]
                wrist_shifts.append(np.mean(np.linalg.norm(after-before,axis=-1)>.05))
        counts[study] = expected
    return dict(playbacks=counts, first_cell_fraction_over_5cm=float(np.mean(wrist_shifts)))


def tables():
    document=DOC.read_text()
    links=re.findall(r"\]\(([^)]+)\)",document)
    local=[x for x in links if "://" not in x and not x.startswith("#")]
    for link in local:
        assert (DOC.parent/link.split("#")[0]).exists(),link
    checked=0
    def check(values,precision):
        nonlocal checked
        cells=" | ".join(f"{v:.{digits}f}" for v,digits in zip(values,precision,strict=True))
        assert "| "+cells+" |" in document,cells
        checked+=len(values)
    head=read(ANALYSIS/"patent-head-all-draws-20261126-v1/summary.json")["all157"]
    assert head["n"]==157
    for row in head["means"].values():
        check([row[k] for k in ("head_acceleration_RMSE_m_s2","jerk_absolute_m_s3","matching_score")],[3]*3)
    arms=read(ANALYSIS/"patent-forearm-test-grid-20261127-v1/summary.json")
    assert arms["n"]==512 and arms["weight_draw_cells"]==9
    for method,row in arms["means"].items():
        check([row[k] for k in ("left_rmse","right_rmse","relative_accel_rmse","jerk","matching")]
              +[arms["generation"][method]["FID"]],[3]*6)
    fk=read(ANALYSIS/"forearm-rotation-writeback-20261205-v1/summary.json")
    for row in fk["means"].values():
        check([row[k] for k in ("residual_cm","rmse","jerk")],[3,3,2])
    axis=read(ANALYSIS/"forearm-axis-20261213-v1/summary.json")
    for row in axis["means"].values():
        check([row[k] for k in ("rmse","relative_rmse","wrist_rmse","axis_deg","jerk")],[3,3,3,2,2])
    pair=read(ANALYSIS/"asymmetric-forearm-leg-20261213-v1/summary.json")
    for row in pair["means"].values():
        check([row[k] for k in ("arm","leg","matching","jerk")],[3,3,3,2])
    lever=read(ANALYSIS/"forearm-lever-20261213-v1/summary.json")
    for row in lever["means"].values():
        values=[row[k] for k in ("rmse","relative_rmse","elbow_rmse","wrist_rmse","jerk")]
        check(values,[3,3,3,3,2])
        assert f"| {row['jerk']:.2f} | {row['active']:.2%} |" in document
        checked+=1
    rate=read(ANALYSIS/"forearm-rate-20261213-v1/summary.json")
    for row in rate["means"].values():
        check([row[k] for k in ("rmse","relative_rmse","wrist_rmse","axis_deg","jerk")],[3,3,3,2,2])
    return dict(numbers=checked,local_links=len(local),document=artifact(DOC))


if __name__=="__main__":
    report=dict(splits=population(),devices=devices(),review=review_assets())
    print(json.dumps(report,indent=2))
    report["tables"]=tables()
    print(report["tables"])
    path=ANALYSIS/"patent-audit-20261213-v1"/"audit.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
