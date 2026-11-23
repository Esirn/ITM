#!/usr/bin/env python3
"""Bounded expansion of the canonical paired data, retaining all delivered sources."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np

from itm.data.caption_time import parse_timed_caption, plan_caption_crop
from itm.data.humanml_clock import PREFIX_TRIM_SECONDS
from itm.data.manifest import read_jsonl
from itm.models.mdm_correction import artifact, read, verify
from run_expanded_canonical_training import ROOT, write
from build_canonical_b0_panel import ORIGINS, CANDIDATES, MODEL, MDM, IMUPOSER

BASE_DATA = ROOT/"outputs/itm_rework/method/expanded_canonical_inputs_20261009_v1/dataset.json"
BASE_PLAN = ROOT/"docs/itm_rework/protocol/expanded_canonical_pilot_20261009_v1/plan.json"
SEED = 20261012


def stable_rank(split, group, motion_id):
    return hashlib.sha256(f"{SEED}:{split}:{group}:{motion_id}".encode()).hexdigest()


def native_support(path):
    """Verify native timing, finite SMPL coordinates and shape; no FK/model calls."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("poses.npy") as poses:
            version=np.lib.format.read_magic(poses)
            if version==(1,0):shape,_,dtype=np.lib.format.read_array_header_1_0(poses)
            elif version==(2,0):shape,_,dtype=np.lib.format.read_array_header_2_0(poses)
            else:raise ValueError("Unsupported pose NPY version")
        with archive.open("mocap_framerate.npy") as stream:
            fps=float(np.lib.format.read_array(stream,allow_pickle=False))
        with archive.open("trans.npy") as translations:
            version=np.lib.format.read_magic(translations)
            if version==(1,0):translation_shape,_,_=np.lib.format.read_array_header_1_0(translations)
            elif version==(2,0):translation_shape,_,_=np.lib.format.read_array_header_2_0(translations)
            else:raise ValueError("Unsupported translation NPY version")
        for name in ("poses.npy","trans.npy","betas.npy"):
            with archive.open(name) as stream:
                value=np.lib.format.read_array(stream,allow_pickle=False)
            if not np.isfinite(value).all():raise ValueError("Nonfinite native source array: "+name)
            if name=="betas.npy" and value.size<10:raise ValueError("Missing source shape parameters")
    if dtype.hasobject or len(shape)!=2 or shape[1]<72 or translation_shape!=(shape[0],3):
        raise ValueError("Native pose/translation schema mismatch")
    return dict(fps=fps,frames=shape[0],finite_source_arrays=True,
                coordinate_contract="AMASS SMPL axis-angle rotations and metric translations; canonical coordinates checked after conversion")


def time_support(candidate, origin, native):
    frames=candidate["frame_slice"][1]
    if candidate["frame_slice"][0]!=0 or not 40<=frames<=196:return "not_full_40_to_196_frames",None
    fps=native["fps"]
    if fps not in (60.,120.):return "nonexact_60_120Hz",None
    prefix=sum(seconds for dataset,seconds in PREFIX_TRIM_SECONDS.items() if dataset in origin["source_group_id"].split("/"))
    start=int((origin["start_frame_20fps"]+prefix*20)*fps/20)
    stop=int((origin["end_frame_20fps"]+prefix*20)*fps/20)
    endpoint=start+frames*int(fps/20)
    if origin["end_frame_20fps"]<0 or start<0 or endpoint>=native["frames"] or stop>native["frames"]+int(fps/20)-1:
        return "required_endpoint_unavailable",None
    if (min(stop,native["frames"])-start)/fps*30>300:return "over_FK_frame_budget",None
    return None,dict(source=origin,source_fps=fps,source_frames=native["frames"],prefix_seconds=prefix,
        requested_source_slice=[start,stop],available_source_slice=[start,min(stop,native["frames"])],
        last_required_20hz_endpoint_source_frame=endpoint,builder_end_frame_20fps=-1 if stop>native["frames"] else origin["end_frame_20fps"]+int(prefix*20),
        terminal_policy="Original endpoint support; no extrapolation, cropping or time stretching.")


def plan(output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    started=time.monotonic()
    originals=list(read_jsonl(ROOT/ORIGINS));candidates=list(read_jsonl(ROOT/CANDIDATES))
    by_id={r["motion_id"]:r for r in originals};splits=defaultdict(set)
    physical_splits=defaultdict(set)
    for row in originals:
        splits[row["source_group_id"]].add(row["split"])
        physical_splits[str(Path(row["resolved_source_path"]).resolve())].add(row["split"])
    base=read(BASE_DATA);old_pairs=list(read_jsonl(verify(base["pairs"])));old_cases={r["motion_id"]:r for r in read(BASE_PLAN)["cases"]}
    retained={(r["split"],r["source_group_id"]):r for r in base["records"]}
    native_cache={};eligible={"train":[],"val":[]};audited=[]
    for index,candidate in enumerate(candidates):
        if time.monotonic()-started>1800:raise TimeoutError("Data audit wall-clock budget")
        if candidate["split"] not in eligible:continue
        origin=by_id[candidate["motion_id"]];physical=str(Path(origin["resolved_source_path"]).resolve())
        reason=None;detail=None;native=None
        if splits[origin["source_group_id"]]!={candidate["split"]}:reason="source_split_overlap"
        elif physical_splits[physical]!={candidate["split"]}:reason="physical_source_alias_split_overlap"
        elif not Path(physical).is_file():reason="native_source_unavailable"
        else:
            try:
                if physical not in native_cache:native_cache[physical]=native_support(physical)
                native=native_cache[physical];reason,detail=time_support(candidate,origin,native)
            except (ValueError,KeyError,zipfile.BadZipFile) as error:
                reason="native_source_schema_or_finite_value_failure"
                native=dict(error=str(error))
        if reason is None:
            retained_record=retained.get((candidate["split"],origin["source_group_id"]))
            if retained_record:
                if retained_record["motion_id"]!=candidate["motion_id"]:
                    raise ValueError("Unexpected replacement of retained clip")
                chosen=dict(old_cases[candidate["motion_id"]])
            else:chosen=dict(candidate,**detail)
            text_path=verify(chosen["text_artifact"])
            caption=parse_timed_caption([s for s in text_path.read_text().splitlines() if s.strip()][chosen["caption_index"]])
            if caption.text!=chosen["caption"] or (caption.start,caption.end)!=(0.,0.):
                reason="caption_or_full_interval_identity_mismatch"
            else:
                chosen.update(source=origin,source_group_id=origin["source_group_id"],physical_source=physical,
                    retained=retained_record is not None,
                    semantic_review=retained_record["semantic_review"] if retained_record else "pending_review_dataset_annotation",
                    known_annotation_review_required=candidate["motion_id"] in {"000010","000123","000015","000133","000510","000134"},
                    admission_scope="numeric_time_support_only_not_semantic_certification")
                eligible[candidate["split"]].append(chosen)
        audited.append(dict(motion_id=candidate["motion_id"],split=candidate["split"],source_group_id=origin["source_group_id"],
            native=native,frames=candidate["frame_slice"][1],status="eligible" if reason is None else "rejected",reason=reason))
        if index%200==0:
            write(output/"audit_progress.json",dict(status="running",audited=len(audited),eligible={s:len(v) for s,v in eligible.items()},elapsed_seconds=time.monotonic()-started))
    selected=[]
    for split,target in (("train",1280),("val",160)):
        rows=eligible[split];old=[r for r in rows if r["retained"]]
        if len(old)!=(128 if split=="train" else 32):raise ValueError("All160 previous sources must be retained")
        grouped=defaultdict(list)
        for row in rows:grouped[row["source_group_id"]].append(row)
        old_groups={r["source_group_id"] for r in old};physical_used={r["physical_source"] for r in old}
        new=[]
        for group,group_rows in grouped.items():
            if group in old_groups:continue
            row=min(group_rows,key=lambda r:stable_rank(split,group,r["motion_id"]))
            new.append(row)
        chosen=list(sorted(old,key=lambda r:r["motion_id"]))
        for row in sorted(new,key=lambda r:stable_rank(split,r["source_group_id"],r["motion_id"])):
            if len(chosen)>=target:break
            if row["physical_source"] in physical_used:continue
            physical_used.add(row["physical_source"]);chosen.append(row)
        selected.extend(chosen)
    counts=Counter(r["split"] for r in selected)
    shortfall=max(0,1280-counts["train"])
    summary=dict(status="train_shortfall_stop" if shortfall else "complete_technical_selection",
        target=dict(train=1280,val_cap=160),selected=dict(counts),train_shortfall=shortfall,
        eligible_rows={s:len(v) for s,v in eligible.items()},eligible_source_groups={s:len({r["source_group_id"] for r in v}) for s,v in eligible.items()},
        rejection_counts=dict(Counter(r["reason"] for r in audited if r["reason"])),
        retained=160,new_pairs=sum(not r["retained"] for r in selected),test_sources_selected=0,
        semantic_review_pending=sum(r["semantic_review"]!="original_B0_coarse_review" for r in selected),
        elapsed_seconds=time.monotonic()-started,model_forwards=0,FK_calls=0)
    write(output/"source_audit.json",audited);write(output/"selection_summary.json",summary)
    if shortfall:
        print(summary);return
    for row in selected:
        if not row["retained"]:row["source_artifact"]=artifact(row["source"]["resolved_source_path"])
        else:verify(row["source_artifact"])
    dependencies=[Path(__file__),ROOT/"scripts/build_canonical_b0_panel.py",ROOT/"scripts/build_standard_imu_cache.py",
        ROOT/"src/itm/data/canonical_pair.py",ROOT/"src/itm/data/standard_imu.py",ROOT/"src/itm/data/amass_bridge.py",
        ROOT/"src/itm/data/humanml_clock.py",MDM/"data_loaders/humanml/common/skeleton.py",
        MDM/"data_loaders/humanml/common/quaternion.py",MDM/"data_loaders/humanml/utils/paramUtil.py",
        IMUPOSER/"src/imuposer/smpl/parametricModel.py"]
    result=dict(version="publication-canonical-data-v1",selection_seed=SEED,cases=selected,
        data_counts=dict(counts),base_dataset=artifact(BASE_DATA),base_pairs=base["pairs"],
        audit=artifact(output/"source_audit.json"),selection_summary=artifact(output/"selection_summary.json"),
        selection="Retain all128 train/32 val; then SHA256(seed,split,source_group_id,motion_id), one full clip per source, no generated-result selection.",
        budget=dict(cases=len(selected),new_pairs=summary["new_pairs"],CPU_FK_calls=2*summary["new_pairs"],max_frames_per_call=300,
                    threads=2,absolute_seconds=3600,gpu_jobs=0,training_updates=0,model_generations=0),
        gates=dict(RIC_roundtrip_max_abs_m=1e-5,rotation_orthogonality_max_abs=2e-5),
        inputs=[artifact(ROOT/ORIGINS),artifact(ROOT/CANDIDATES),artifact(MODEL)],code=[artifact(p) for p in dependencies],
        semantic_scope="Full-interval annotation and time audit; val must be reviewed before formal evaluation; no human certification or test claim.")
    write(output/"plan.json",result)
    write(output/"audit_progress.json",dict(status="completed",audited=len(audited),selected=dict(counts),elapsed_seconds=time.monotonic()-started))
    print(summary,flush=True)


def build(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    if plan["data_counts"]["train"]!=1280:raise ValueError("Train1280 admission required")
    for item in plan["inputs"]+plan["code"]:verify(item)
    run.mkdir(parents=True);started=time.monotonic()
    remaining=dict(plan,cases=[r for r in plan["cases"] if not r["retained"]])
    remaining["budget"]=dict(plan["budget"],cases=len(remaining["cases"]))
    write(run/"new_pairs_plan.json",remaining)
    command=[sys.executable,str(ROOT/"scripts/build_canonical_b0_panel.py"),"build","--plan",str(run/"new_pairs_plan.json"),"--output",str(run/"new_pairs")]
    try:
        env=dict(__import__('os').environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts"))
        with (run/"build.log").open("x") as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:code=child.wait(timeout=plan["budget"]["absolute_seconds"])
            except BaseException:child.kill();child.wait();raise
        if code:raise RuntimeError("Pair builder failed: "+str(code))
        new=list(read_jsonl(run/"new_pairs/built_pairs.jsonl"));old=list(read_jsonl(verify(plan["base_pairs"])))
        if len(new)!=plan["budget"]["new_pairs"] or len(old)!=160:raise ValueError("Incomplete pair population")
        lookup={r["motion_id"]:r for r in old+new}
        combined=[dict(lookup[r["motion_id"]],retained_existing_pair=r["retained"]) for r in plan["cases"]]
        if len({r["source_group_id"] for r in combined})!=len(combined):raise ValueError("Duplicate source group")
        (run/"combined_pairs.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in combined))
        write(run/"queue_status.json",dict(status="completed",plan=artifact(plan_path),new_pairs=len(new),retained_pairs=len(old),
            combined_pairs=artifact(run/"combined_pairs.jsonl"),CPU_FK_calls=2*len(new),elapsed_seconds=time.monotonic()-started,
            training_updates=0,new_model_generations=0))
    except BaseException as error:
        write(run/"queue_status.json",dict(status="failed",elapsed_seconds=time.monotonic()-started,
            failure=dict(type=type(error).__name__,message=str(error))))
        raise
    print(read(run/"queue_status.json"),flush=True)


def inputs(plan_path,run,verification,output):
    if output.exists():raise FileExistsError(output)
    from itm.models.mdm_canonical_conditions import load_canonical_cache
    from itm.models.mdm_conditions import sample_imu_at_times,normalize_imu
    plan,status,check=read(plan_path),read(run/"queue_status.json"),read(verification)
    if status["status"]!="completed" or check["passed"]!=sum(plan["data_counts"].values()):raise ValueError("Every pair must pass numeric verification")
    pair_path=verify(status["combined_pairs"])
    if check["pairs"]!=artifact(pair_path):raise ValueError("Verification identity changed")
    pairs=list(read_jsonl(pair_path));cases={r["motion_id"]:r for r in plan["cases"]}
    prepared=[];train_values=[]
    for row in pairs:
        cache=load_canonical_cache(row,workspace_root=ROOT)
        lines=[s for s in Path(row["text_path"]).read_text().splitlines() if s.strip()]
        caption=parse_timed_caption(lines[row["caption_index"]]);crop=plan_caption_crop(caption,row["motion_frames"],cache["timestamps"])
        a,o=sample_imu_at_times(cache,crop["source_times_seconds"])
        with np.load(Path(row["imu_path"]).parent/"source_20hz.npz",allow_pickle=False) as z:
            rotation=z["local_rotation"][:-1].copy()
        canonical_rotation=rotation.copy();canonical_rotation[:,0]=np.asarray(row["source_to_canonical_rotation"],dtype=np.float32)@rotation[:,0]
        prepared.append((row,a,o,rotation,canonical_rotation))
        if row["split"]=="train":train_values.append(a.astype(np.float64))
    values=np.concatenate(train_values)
    norm=dict(acceleration_mean=values.mean(0).astype(np.float32).tolist(),
        acceleration_std=np.maximum(values.std(0),1e-6).astype(np.float32).tolist(),unique_train_frames=len(values),
        source="1280 unique train clips at actual20Hz times; no val frames or duplicate sensor configurations")
    base=read(verify(plan["base_dataset"]));mean,std=[np.load(verify(base[k])).astype(np.float32) for k in ("motion_mean","motion_std")]
    output.mkdir(parents=True);records=[]
    for row,a,o,rotation,canonical_rotation in prepared:
        mid=row["motion_id"];frames=row["motion_frames"];case=cases[mid]
        path=output/row["split"]/(mid+".npz");path.parent.mkdir(exist_ok=True)
        payload=dict(motion=(np.load(row["joint_vec_path"]).astype(np.float32)-mean)/std,
            gt=np.load(row["joints_path"]).astype(np.float32),acceleration=a,orientation=o,
            imu=normalize_imu(a,o,norm),reference=normalize_imu(np.zeros_like(a),np.broadcast_to(o[0],o.shape),norm),
            local_rotation=rotation,canonical_local_rotation=canonical_rotation,
            timestamps=(np.arange(frames,dtype=np.float64)/20).astype(np.float32),frame_mask=np.ones(frames,dtype=bool))
        if any(not np.isfinite(v).all() for v in payload.values()):raise ValueError("Nonfinite prepared input")
        np.savez_compressed(path,**payload)
        records.append(dict(motion_id=mid,split=row["split"],source_group_id=row["source_group_id"],frames=frames,
            text=row["caption"],caption_index=row["caption_index"],retained_existing_pair=case["retained"],
            semantic_review=case["semantic_review"],known_annotation_review_required=case["known_annotation_review_required"],
            training_admissible=row["split"]=="train",benchmark_admissible=False,input=artifact(path),
            source_pair_artifacts=row["artifacts"],source_to_canonical_rotation=row["source_to_canonical_rotation"],
            source_origin=row["source_origin"],source_shape_beta=row["source_shape_beta"],
            local_rotation_scope="local_rotation preserves source convention; canonical_local_rotation applies Q only to root target, neither is an inference input"))
    result=dict(version="publication-canonical-development-inputs-v1",records=records,data_counts=plan["data_counts"],normalization=norm,
        motion_mean=base["motion_mean"],motion_std=base["motion_std"],pairs=artifact(pair_path),verification=artifact(verification),
        plan=artifact(plan_path),preparer=artifact(Path(__file__)),source_group_disjoint=True,test_inputs_used=False,
        sensor_configs={"head":[4],"wrists":[0,1],"head_wrists":[0,1,4]},physical_scope="offline synthetic GT-canonicalized pairing; no real-device calibration",
        generated_IMU_closure_certified=False,manual_semantic_admission=False,formal_evaluation_admissible=False)
    write(output/"dataset.json",result);print(dict(inputs=len(records),data_counts=plan["data_counts"],unique_train_frames=len(values)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);actions=parser.add_subparsers(dest="action",required=True)
    sub=actions.add_parser("plan");sub.add_argument("--output",type=Path,required=True)
    sub=actions.add_parser("build");sub.add_argument("--plan",type=Path,required=True);sub.add_argument("--run",type=Path,required=True)
    sub=actions.add_parser("inputs")
    for key in ("plan","run","verification","output"):sub.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    if args.action=="plan":plan(args.output.resolve())
    elif args.action=="build":build(args.plan.resolve(),args.run.resolve())
    else:inputs(args.plan.resolve(),args.run.resolve(),args.verification.resolve(),args.output.resolve())
