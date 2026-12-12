"""Replay terminal feedback at downsampled observation rates on the 157 development clips."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from check_forearm_axis_20261213 import OUT as AXIS, align_forearm
from verify_forearm_writeback_grid_20261213 import (
    GPU_IDS, artifact, compact, factorial, hml, prior, read, relative, score, verify, wb,
)

OUT = AXIS.parent/"forearm-rate-20261213-v1"


def resample(item,step):
    # Every candidate shares the full support up to the last native 2 Hz observation.
    source = np.arange(0,len(item["timestamps"]),step)
    t = item["timestamps"].astype(float)
    assert source[-1]==len(t)-1
    a = item["acceleration"].copy()
    r = item["orientation"].copy()
    for side in range(2):
        for j in range(3):
            a[:,side,j] = np.interp(t,t[source],item["acceleration"][source,side,j])
        r[:,side] = Slerp(t[source],Rotation.from_matrix(item["orientation"][source,side]))(t).as_matrix()
    return dict(item,acceleration=a,orientation=r)


def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==GPU_IDS[1] and torch.cuda.device_count()==1
    axis=read(AXIS/"plan.json")
    verify(axis["source"])
    frozen=read(verify(axis["previous"]))
    for key in ("corrector","writer","decoder","runner"):
        verify(frozen[key])
    previous=read(wb.old.OUT/"plan.json")
    pub,base,_,mean,std,_,cal=prior.assets()
    tasks={task["motion_id"]:task for task in pub["examples"]}
    assert len({t["source_group_id"] for t in tasks.values()})==157
    assert set(tasks)==set(previous["ids"]) and previous["calibration"]==base["calibration"]
    plan=dict(ids=previous["ids"],review_ids=previous["ids"],fk=artifact(wb.old.OUT/"plan.json"),
              source=artifact(Path(__file__)),axis=artifact(AXIS/"plan.json"),job=previous["job"],
              primary="Paired GT wrist acceleration and original conditional installation point RMSE at 10 and 2 Hz vs 20 Hz.",
              methods=dict(original=1,hz10=2,hz2=10),
              scope="Same archived 20 Hz half-strength generation, crop all arms to the last common 2 Hz instant. Subsample both sensors before terminal feedback and direction projection. Score vs original 20 Hz.")
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==plan
    else:
        compact(OUT/"plan.json",plan)
    skel=hml.Skeleton(torch.from_numpy(hml.t2m_raw_offsets),hml.t2m_kinematic_chain,"cpu")
    skel.get_offsets_joints(torch.from_numpy(np.load(verify(previous["bone_template"]))[0]).float())
    rows=[]
    start=monotonic()
    for ref in previous["archives"]:
        path=verify(ref)
        batch=read(path)
        assert batch["job"]==plan["job"]
        for mid in batch["ids"]:
            task=tasks[mid]
            record=read(path.parent/"records"/(mid+".json"))
            assert record["input"]==task["input"]
            length=1+10*((task["frames"]-1)//10)
            assert length>=11
            item={k:v[:length] for k,v in prior.read_item(task).items()}
            with np.load(verify(task["input"])) as z:
                gt=hml.recover_from_rot(torch.from_numpy(z["motion"][:length]*std+mean),22,skel).numpy().astype(float)
            with np.load(verify(record["features"])) as z:
                raw=z["half"][:length]
            before=relative(hml.recover_from_ric(torch.from_numpy(raw*std+mean),22).numpy())
            metrics={}
            motions={}
            for method,stride in plan["methods"].items():
                obs=item if stride==1 else resample(item,stride)
                fb=factorial.study.timing.bilateral.CommonDifferentialFeedback(obs,cal,mean,std,"cuda:0")
                if stride==1:
                    sites=[(s.a.cpu().numpy(),s.b.cpu().numpy(),s.observed.cpu().numpy()) for s in fb.sites]
                corrected=factorial.correct(raw,fb)
                y=torch.from_numpy(corrected*std+mean)
                root=hml.recover_from_rot(y,22,skel).numpy()
                delta=relative(hml.recover_from_ric(y,22).numpy())-before
                written=wb.writeback(y,root,root+delta,skel)
                result=hml.recover_from_rot(written,22,skel).numpy()
                direction=np.einsum("tsij,sj->tsi",obs["orientation"][:,:2],np.asarray(axis["axes"]))
                pose=align_forearm(written,result,direction,skel)
                v=score(pose,pose,sites,gt)
                del v["residual_cm"]
                metrics[method]=v
                motions[method]=pose.astype(float).round(5).tolist()
            compact(OUT/"review"/(mid+".json"),dict(mid=mid,caption=task["caption"],length=length,
                    original_length=task["frames"],gt=gt.round(5).tolist(),metrics=metrics,motions=motions))
            rows.append(metrics)
            n=len(rows)
            if n%32==0 or n==157:
                print(n,"/157 ETA",round((monotonic()-start)*(157-n)/n),"s",flush=True)
    assert n==157
    means={m:{k:float(np.mean([r[m][k] for r in rows])) for k in v} for m,v in rows[0].items()}
    effects={m:{k:factorial.interval([r[m][k]-r["original"][k] for r in rows]) for k in means[m]}
             for m in ("hz10","hz2")}
    compact(OUT/"summary.json",dict(n=n,plan=artifact(OUT/"plan.json"),means=means,minus20=effects))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["1"])
    parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
