"""Ablate the rotating mount offset in the solver; hold the scoring site fixed."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import verify_forearm_writeback_grid_20261213 as grid
from check_forearm_axis_20261213 import OUT as AXIS, align_forearm
from verify_forearm_writeback_grid_20261213 import (
    artifact, compact, factorial, hml, prior, read, relative, score, verify, wb,
)

OUT = AXIS.parent/"forearm-lever-20261213-v1"
METHODS = ("base","joint_fixed","joint_refit","mount")


def prepare():
    axis = read(AXIS/"plan.json")
    dataset = read(verify(axis["train"]))
    cal = read(verify(read(prior.BASE)["calibration"]))
    errors = []
    for task in dataset["records"]:
        if task["split"] != "train":
            continue
        obs = prior.read_item(task)
        pair = []
        for side in range(2):
            predicted,valid = prior.reconstruct_acceleration(
                obs["gt"][:,18+side],obs["orientation"][:,side],obs["timestamps"],
                np.zeros(3),prior.PRIMARY_OPERATOR)
            diff = predicted[valid]-obs["acceleration"][valid,side]
            pair.append(float(np.quantile(np.linalg.norm(diff,axis=-1),.95)))
        errors.append(pair)
    assert len(errors)==1280
    plan = dict(source=artifact(Path(__file__)),axis=artifact(AXIS/"plan.json"),ids=axis["ids"],review_ids=axis["ids"],
                cells=axis["cells"],methods=list(METHODS),train_sources=len(errors),
                refit=np.quantile(errors,.99,axis=0).tolist(), fixed=cal["thresholds_m_s2"][:2],
                primary="mount vs joint_fixed and joint_refit on same calibrated installation-point diagnostic.",
                secondary="Wrist and elbow central 0.1 s acceleration vs GT FK without input orientation in scoring; jerk and trigger rate.",
                design="All half-strength. No feedback or limited7, same calibrated axis output in all four cases. Change only solver lever and optionally its threshold.")
    path=OUT/"plan.json"
    if path.exists():
        assert read(path)==plan
    else:
        compact(path,plan)
    print("Same vs recalibrated threshold",plan["fixed"],plan["refit"])


def elbow_rmse(motion,reference):
    diff = motion[:,18:20].astype(float) - reference[:,18:20]
    return grid.vector_rmse((diff[4:]+diff[:-4]-2*diff[2:-2]) / .1**2)


def run(gpu):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==grid.GPU_IDS[gpu] and torch.cuda.device_count()==1
    plan=read(OUT/"plan.json")
    verify(plan["source"])
    axis=read(verify(plan["axis"]))
    verify(axis["source"])
    old=read(verify(axis["previous"]))
    for k in ("runner","writer","decoder","corrector"):
        verify(old[k])
    source=read(verify(old["archive"]))
    test=read(verify(source["test_plan"]))
    tasks={t["motion_id"]:t for t in test["examples"]}
    parts=[p for p in source["parts"] if p["stage"]=="test"]
    _,base,_,mean,std,_,cal=prior.assets()
    assert base["calibration"]==source["calibration"]
    skel=hml.Skeleton(torch.from_numpy(hml.t2m_raw_offsets),hml.t2m_kinematic_chain,"cpu")
    skel.get_offsets_joints(torch.from_numpy(np.load(verify(old["bone_template"]))[0]).float())
    joint=dict(cal,lever_m=np.zeros((2,3)).tolist())
    settings=dict(mount=cal,joint_fixed=joint,joint_refit=dict(joint,thresholds_m_s2=plan["refit"]))
    ids=plan["ids"][gpu::2]
    start=monotonic()
    fresh=0
    for n,mid in enumerate(ids,1):
        task=tasks[mid]
        path=OUT/"rows"/(mid+".json")
        if path.exists():
            assert read(path)["source"]==task["source_group_id"]
            verify(read(path)["review"])
            continue
        item=prior.read_item(task)
        direction=np.einsum("tsij,sj->tsi",item["orientation"][:,:2],np.asarray(axis["axes"]))
        with np.load(verify(task["input"])) as z:
            reference=hml.recover_from_rot(torch.from_numpy(z["motion"]*std+mean),22,skel).numpy().astype(float)
        solvers={k:factorial.study.timing.bilateral.CommonDifferentialFeedback(item,c,mean,std,"cuda:0")
                 for k,c in settings.items()}
        # All candidate scores use the same nonzero mount offset, even in joint-only arms.
        sites=[(s.a.cpu().numpy(),s.b.cpu().numpy(),s.observed.cpu().numpy()) for s in solvers["mount"].sites]
        original=read(AXIS/"rows"/(mid+".json"))
        assert original["source"]==task["source_group_id"]
        cells={}
        review=OUT/"review"/(mid+".json")
        for part in parts:
            key=part["key"]
            r=read(grid.grid.directory(part)/"records"/(mid+".json"))
            assert (r["mid"],r["input"],r["checkpoint"],r["key"])==(mid,task["input"],part["job"]["checkpoint"],key)
            with np.load(verify(r["features"])) as z:
                raw=z["half"]
            x=torch.from_numpy(raw*std+mean)
            before=relative(hml.recover_from_ric(x,22).numpy())
            clips={}
            cell={}
            for method in METHODS:
                if method=="base":
                    written=x
                    result=hml.recover_from_rot(x,22,skel).numpy()
                    active=0.
                else:
                    fb=solvers[method]
                    corrected=factorial.correct(raw,fb)
                    assert len(fb.trace)==7
                    active=float(np.mean([any(entry["active"]) for entry in fb.trace]))
                    y=torch.from_numpy(corrected*std+mean)
                    root=hml.recover_from_rot(y,22,skel).numpy()
                    after=relative(hml.recover_from_ric(y,22).numpy())
                    written=wb.writeback(y,root,root+(after-before),skel)
                    result=hml.recover_from_rot(written,22,skel).numpy()
                pose=align_forearm(written,result,direction,skel)
                v=score(pose,pose,sites,reference)
                del v["residual_cm"]
                v.update(elbow_rmse=elbow_rmse(pose,reference),active=active)
                cell[method]=v
                if part==parts[0]:
                    clips[method]=pose.astype(float).round(5).tolist()
            for k in ("rmse","wrist_rmse","jerk","relative_rmse"):
                np.testing.assert_allclose(cell["mount"][k],original["cells"][key]["combined"][k],rtol=1e-5,atol=2e-5)
            cells[key]=cell
            if part==parts[0]:
                compact(review,dict(mid=mid,caption=task["caption"],gt=reference.round(5).tolist(),metrics=cell,motions=clips))
        compact(path,dict(mid=mid,source=task["source_group_id"],review=artifact(review),cells=cells))
        fresh+=1
        eta=round((monotonic()-start)*(len(ids)-n)/fresh)
        compact(OUT/str(gpu)/"progress.json",dict(done=n,total=len(ids),eta_seconds=eta,mid=mid))
        if n==1 or n%32==0:
            print(prior.now().isoformat(),f"GPU {gpu}: {n}/{len(ids)}, ETA {eta}s",flush=True)


def summarize():
    plan=read(OUT/"plan.json")
    rows=[read(OUT/"rows"/(mid+".json")) for mid in plan["ids"]]
    assert len({r["source"] for r in rows})==512
    for mid,row in zip(plan["ids"],rows):
        assert mid==row["mid"] and list(row["cells"])==plan["cells"]
        verify(row["review"])
    metrics=list(rows[0]["cells"][plan["cells"][0]]["mount"])
    values=np.array([[[[cell[m][k] for k in metrics] for m in METHODS]
                        for cell in row["cells"].values()] for row in rows])
    assert values.shape==(512,9,4,len(metrics)) and np.isfinite(values).all()
    means={m:dict(zip(metrics,v)) for m,v in zip(METHODS,values.mean((0,1)))}
    effects={}
    for j,m in enumerate(METHODS[:-1]):
        diff=values[:,:,-1]-values[:,:,j]
        effects[m]={k:dict(**factorial.interval(diff[:,:,i].mean(1)),by_cell=diff[:,:,i].mean(0).tolist())
                    for i,k in enumerate(metrics)}
    compact(OUT/"summary.json",dict(plan=artifact(OUT/"plan.json"),n=512,means=means,mount_minus=effects))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","0","1","summarize"])
    action=parser.parse_args().action
    torch.set_num_threads(1)
    if action=="prepare":
        prepare()
    elif action=="summarize":
        summarize()
    else:
        with (OUT/(action+".lock")).open("a") as lock, torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(int(action))
