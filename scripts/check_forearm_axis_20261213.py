"""Test whether the measured forearm axis can protect wrist dynamics after elbow feedback."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import verify_forearm_writeback_grid_20261213 as replication
from verify_forearm_writeback_grid_20261213 import (
    artifact, compact, factorial, grid, hml, prior, read, relative, score, verify, wb,
)

OUT = grid.OUT.parent / "forearm-axis-20261213-v1"
METHODS = ("root", "writeback", "axis_only", "combined", "offset10")


def normalize(v):
    return v / np.linalg.norm(v,axis=-1,keepdims=True)


def prepare():
    original = read(replication.OUT/"plan.json")
    dataset = read(verify(read(prior.PUBLISHED)["dataset"]))
    plan = read(verify(original["archive"]))
    test = read(verify(plan["test_plan"]))
    test_groups = {t["source_group_id"] for t in test["examples"]}
    directions = []
    train = set()
    for task in dataset["records"]:
        if task["split"] != "train":
            continue
        train.add(task["source_group_id"])
        with np.load(verify(task["input"])) as z:
            arm = normalize(z["gt"][:,20:22].astype(float) - z["gt"][:,18:20])
            local = np.einsum("tsji,tsj->tsi",z["orientation"][:,:2],arm)
            directions.append(local.mean(0))
    assert len(train) == len(directions) == 1280 and not train.intersection(test_groups)
    axes = normalize(np.mean(directions,axis=0))
    proposal = dict(previous=artifact(replication.OUT/"plan.json"), previous_summary=artifact(replication.OUT/"summary.json"),
                    source=artifact(Path(__file__)), train=read(prior.PUBLISHED)["dataset"],train_sources=len(train),
                    axes=axes.tolist(), methods=list(METHODS), ids=original["ids"], review_ids=original["ids"],
                    cells=original["cells"],dose="half", primary="combined minus root: GT FK wrist acceleration RMSE and measured RMSE",
                    goal="Both source-paired 95% intervals below 0. Report axis-only, jerk, direction and changed mounting calibration.",
                    stress="Only the final axis projection uses a +10 degree local z rotation on both calibrated directions.",
                    scope="Exploratory follow-up on previously evaluated sources. No force, joint-limit or real-device claim.")
    path = OUT/"plan.json"
    if path.exists():
        assert read(path) == proposal
    else:
        compact(path,proposal)
    print("Calibrated directions",axes)


def align_forearm(features, base, direction, skel):
    # Anchor at the already reachable elbow. Do not reuse the unprojected elbow target.
    target = base.copy()
    length = np.linalg.norm(base[:,20:22]-base[:,18:20],axis=-1,keepdims=True)
    target[:,20:22] = base[:,18:20] + length*direction
    updated = wb.writeback(features,base,target,skel)
    pose = hml.recover_from_rot(updated,22,skel).numpy()
    np.testing.assert_allclose(pose,target,atol=4e-6,rtol=0)
    return pose


def run(gpu):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == replication.GPU_IDS[gpu] and torch.cuda.device_count()==1
    plan = read(OUT/"plan.json")
    verify(plan["source"])
    verify(plan["previous_summary"])
    old = read(verify(plan["previous"]))
    for key in ("runner","writer","decoder","corrector"):
        verify(old[key])
    source = read(verify(old["archive"]))
    tasks = {t["motion_id"]:t for t in read(verify(source["test_plan"]))["examples"]}
    parts = [p for p in source["parts"] if p["stage"]=="test"]
    _, base, _, mean, std, _, cal = prior.assets()
    assert base["calibration"] == source["calibration"]
    skel = hml.Skeleton(torch.from_numpy(hml.t2m_raw_offsets),hml.t2m_kinematic_chain,"cpu")
    skel.get_offsets_joints(torch.from_numpy(np.load(verify(old["bone_template"]))[0]).float())
    axes = np.asarray(plan["axes"])
    perturbed = Rotation.from_euler("z",10,degrees=True).apply(axes)
    ids = plan["ids"][gpu::2]
    start = monotonic()
    fresh = 0
    for n,mid in enumerate(ids,1):
        task = tasks[mid]
        path = OUT/"rows"/(mid+".json")
        if path.exists():
            assert read(path)["source"]==task["source_group_id"]
            verify(read(path)["review"])
            continue
        prior_row = read(replication.OUT/"rows"/(mid+".json"))
        assert prior_row["source"] == task["source_group_id"]
        item = prior.read_item(task)
        directions = [np.einsum("tsij,sj->tsi",item["orientation"][:,:2],v) for v in (axes,perturbed)]
        with np.load(verify(task["input"])) as z:
            reference = hml.recover_from_rot(torch.from_numpy(z["motion"]*std+mean),22,skel).numpy().astype(float)
        fb = factorial.study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,"cuda:0")
        sites = [(s.a.cpu().numpy(),s.b.cpu().numpy(),s.observed.cpu().numpy()) for s in fb.sites]
        cells = {}
        review = OUT/"review"/(mid+".json")
        for part in parts:
            key = part["key"]
            record = read(grid.directory(part)/"records"/(mid+".json"))
            assert (record["mid"],record["input"],record["key"],record["checkpoint"]) == (mid,task["input"],key,part["job"]["checkpoint"])
            with np.load(verify(record["features"])) as z:
                raw = z["half"]
            corrected = factorial.correct(raw,fb)
            x,y = [torch.from_numpy(feat*std+mean) for feat in (raw,corrected)]
            before,after = [hml.recover_from_ric(f,22).numpy() for f in (x,y)]
            root = hml.recover_from_rot(y,22,skel).numpy()
            target = root + (relative(after)-relative(before))
            written = wb.writeback(y,root,target,skel)
            result = hml.recover_from_rot(written,22,skel).numpy()
            clips = dict(root=root,writeback=result,
                         axis_only=align_forearm(y,root,directions[0],skel),
                         combined=align_forearm(written,result,directions[0],skel),
                         offset10=align_forearm(written,result,directions[1],skel))
            values = {m:score(pose,target,sites,reference) for m,pose in clips.items()}
            for m in ("root","writeback"):
                previous = prior_row["cells"][key]["half"][m]
                for k in previous:
                    np.testing.assert_allclose(values[m][k],previous[k],rtol=1e-5,atol=2e-5)
            for m,other in (("combined","writeback"),("offset10","writeback"),("axis_only","root")):
                np.testing.assert_allclose(clips[m][:,:20],clips[other][:,:20],atol=2e-6,rtol=0)
                np.testing.assert_allclose(values[m]["rmse"],values[other]["rmse"],atol=3e-5,rtol=0)
            cells[key]=values
            if part==parts[0]:
                compact(review,dict(mid=mid,caption=task["caption"],gt=reference.round(5).tolist(),metrics=values,
                                    motions={k:v.astype(float).round(5).tolist() for k,v in clips.items()}))
        compact(path,dict(mid=mid,source=task["source_group_id"],review=artifact(review),cells=cells))
        fresh += 1
        eta = round((monotonic()-start)*(len(ids)-n)/fresh)
        compact(OUT/str(gpu)/"progress.json",dict(done=n,total=len(ids),eta_seconds=eta,mid=mid))
        if n==1 or n%32==0:
            print(prior.now().isoformat(),f"GPU {gpu}: {n}/{len(ids)}, ETA {eta}s",flush=True)


def summarize():
    plan = read(OUT/"plan.json")
    rows = [read(OUT/"rows"/(mid+".json")) for mid in plan["ids"]]
    assert len({r["source"] for r in rows}) == 512
    for mid,row in zip(plan["ids"],rows):
        assert mid==row["mid"] and list(row["cells"])==plan["cells"]
        verify(row["review"])
    metrics = list(rows[0]["cells"][plan["cells"][0]]["root"])
    values = np.array([[[[cell[m][k] for k in metrics] for m in METHODS]
                         for cell in row["cells"].values()] for row in rows])
    assert values.shape==(512,9,5,len(metrics)) and np.isfinite(values).all()
    means = {m:dict(zip(metrics,v)) for m,v in zip(METHODS,values.mean((0,1)))}
    effects = {}
    for m in ("root","writeback","axis_only","offset10"):
        diff = values[:,:,METHODS.index("combined")] - values[:,:,METHODS.index(m)]
        effects[m] = {k:dict(**factorial.interval(diff[:,:,j].mean(1)),by_cell=diff[:,:,j].mean(0).tolist())
                      for j,k in enumerate(metrics)}
    passed = all(effects["root"][k]["ci95"][1]<0 for k in ("wrist_rmse","rmse"))
    compact(OUT/"summary.json",dict(plan=artifact(OUT/"plan.json"),n=len(rows),means=means,combined_minus=effects,
                                     both_improved=passed))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","0","1","summarize"])
    action = parser.parse_args().action
    torch.set_num_threads(1)
    if action=="prepare":
        prepare()
    elif action=="summarize":
        summarize()
    else:
        with (OUT/(action+".lock")).open("a") as lock, torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(int(action))
