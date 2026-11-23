#!/usr/bin/env python3
"""Publish both head32 experiment steps for synchronized motion and numeric review."""
from pathlib import Path
import csv
import json
import numpy as np

from itm.models.mdm_correction import artifact, read, verify
from run_expanded_canonical_training import ROOT, write

EVAL = ROOT / "outputs/itm_rework/protocol/head32_condition_contribution_evaluation_20261014_v2"
PLAN = ROOT / "docs/itm_rework/protocol/head32_condition_contribution_20261014_v1/plan.json"
DEST = ROOT / "outputs/itm_rework/analysis"
LABELS = {"MDM_text_g2.5":"MDM 仅文本", "original_U100":"U100 文本＋IMU", "simple_text_imu":"简单 Text＋IMU",
          "simple_imu_only":"简单 IMU-only", "imu_off":"U100 关闭 IMU", "text_off":"U100 关闭文本", "GT":"GT 参考"}


def export():
    plan = read(PLAN)
    semantic_plan = read(verify(plan["original_comparison"]))
    dataset = read(verify(plan["dataset"]))
    records = {r["motion_id"]:r for r in dataset["records"]}
    rows = read(EVAL/"rows.json")
    aggregates = read(EVAL/"aggregates.json")
    sources = read(EVAL/"sources.json")
    summary = read(EVAL/"summary.json")
    if summary["status"] != "complete" or len(rows)!=192:
        raise ValueError("Complete common analysis required")
    for order, identifier, title, arms in [
        (1,"head32-common-20261014-v1","步骤 1 · 四方法共同对照", list(LABELS)[:4]),
        (2,"head32-conditions-20261014-v1","步骤 2 · 条件贡献：关闭 IMU／文本", ["original_U100","imu_off","text_off","MDM_text_g2.5"])]:
        folder = DEST/identifier
        folder.mkdir(parents=True,exist_ok=False)
        group_rows = [r for r in rows if r["arm"] in arms]
        group_aggregates = [dict(r,label=LABELS[r["arm"]]) for r in aggregates if r["arm"] in arms]
        cases = []
        for example in semantic_plan["examples"]:
            mid = example["motion_id"]
            with np.load(verify(records[mid]["input"]),allow_pickle=False) as z:
                gt,accel,timestamps = z["gt"].copy(),z["acceleration"][:,4].copy(),z["timestamps"].copy()
            panels = [dict(arm="GT",label=LABELS["GT"],kind="ground_truth",motion=gt.tolist())]
            for arm in arms:
                row = next(r for r in group_rows if r["arm"]==arm and r["motion_id"]==mid)
                with np.load(verify(sources[mid][arm]),allow_pickle=False) as z:
                    motion = z["motion"][0].copy()
                panels.append(dict(arm=arm,label=LABELS[arm],kind="generated",motion=motion.tolist(),
                    metrics=row["metrics"],semantic=row["semantic"],quality_proxies=row["quality_proxies"]))
            case = dict(motion_id=mid,caption=example["caption"],source_group_id=example["source_group_id"],
                frames=example["frames"],fps=20,timestamps=timestamps.tolist(),acceleration=accel.tolist(),panels=panels)
            write(folder/(mid+".json"),case)
            cases.append({key:case[key] for key in ("motion_id","caption","source_group_id","frames")})
        write(folder/"rows.json",group_rows)
        write(folder/"aggregates.json",group_aggregates)
        # The flat CSV includes every numeric scalar and explicit missing values.
        flat = []
        for row in group_rows:
            value = {key:row[key] for key in ("arm","motion_id","frames")}
            value.update({key:v for key,v in row["metrics"].items() if isinstance(v,(int,float)) or v is None})
            value.update(row["quality_proxies"])
            value.update({key:row["semantic"][key] for key in ("matching_score","matched_motion_rank")})
            flat.append(value)
        columns = sorted(set().union(*(r.keys() for r in flat)))
        with (folder/"per_source.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(flat)
        manifest = dict(id=identifier,title=title,order=order,status="complete",sources=32,methods=len(arms),
            arms=arms,labels=LABELS,cases=cases,aggregates=group_aggregates,
            notes=["128 train／32 val 开发数据；单训练状态、每条件 K=1，全部来源保留。",
                   "头部关节误差是代理；GT 接触特征与 y=0 地面指标也是代理，尚无严格 IMU／接触认证。",
                   "512 维协方差仅秩 31；FID 为开发诊断。条件 Multimodality 尚未计算。",
                   "骨架各自根 XZ 居中，保留高度与朝向；根轨迹使用共同世界坐标，支持同步播放与旋转。"],
            provenance=dict(plan=artifact(PLAN),evaluation=artifact(EVAL/"summary.json"),
                            aggregates=artifact(EVAL/"aggregates.json"),exporter=artifact(Path(__file__))),
            review_status="pending_human_review",generated_motions=0)
        write(folder/"step.json",manifest)
        write(folder/"artifact_index.json",[artifact(p) for p in sorted(folder.iterdir())])
    print(json.dumps(dict(steps=2,sources_per_step=32,panels=320,new_model_calls=0,url="/static/experiment-review.html")))


if __name__=="__main__":
    export()
