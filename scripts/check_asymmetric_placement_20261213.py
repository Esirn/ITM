"""Held-out mask diagnostic for a six-site ControlNet checkpoint."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from itm.data.transpose_placement import configured
from itm.models.mdm_controlnet_baseline import convert_loaded_model
from itm.models.mdm_correction import ROOT, artifact, encode_control, read, verify
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from mdm_ric_only_runtime import load_ric_model
from run_forearm_injection_factorial_20261130 import evaluation, interval
from run_patent_forearm_overnight import Counter, batch_inputs, co_embeddings, compact
from transpose_sites_metrics_20261104 import metrics_for

OUT = ROOT/"outputs/itm_rework/analysis/asymmetric-forearm-leg-20261213-v1"
MASKS = dict(arm=[0], leg=[3], pair=[0,3], six=list(range(6)))
GPUS = ["GPU-d37bc466-7ddc-4a40-e1e6-952a58d89004", "GPU-43c2f925-db05-c655-bb46-25196d0627d6"]


def prepare():
    archive = ROOT/"docs/itm_rework/protocol/transpose_sites_paper_edit_20261104_v3/plan.json"
    source = read(archive)
    ref = OUT.parent/"transpose-sites-paper-edit-20261104-v3/passes/six.json"
    six = read(ref)
    ids = [ex["motion_id"] for ex in source["examples"][:32]]
    assert len({ex["source_group_id"] for ex in source["examples"][:32]})==32
    assert ids == [r["motion_id"] for r in six["rows"][:32]]
    cache = read(ROOT/"docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json")["text_cache"]
    checkpoint = six["rows"][0]["checkpoint"]
    for item in (checkpoint,cache,source["dataset"],source["calibration"],source["common"]["backbone"]):
        verify(item)
    plan = dict(ids=ids,review_ids=ids,archive=artifact(archive),six_ref=artifact(ref),checkpoint=checkpoint,
                masks=MASKS,cache=cache,source=artifact(Path(__file__)),train_seed=20261012,draw=20261112,
                primary="pair minus leg for left forearm; pair minus arm for right lower leg. Both 95% upper bounds below zero.",
                scope="First 32 validation sources; one six-site weight; 96 new 1000-step DDPM samples. Six-site reference reused.",
                encoder_check="All 64 masks on the first source per GPU. Replace masked slots by NaN and require identical control.")
    path = OUT/"plan.json"
    if path.exists():
        assert read(path)==plan
    else:
        compact(path,plan)


def check_masks(y,encoder):
    masks = torch.tensor([[bool(code & (1<<j)) for j in range(6)] for code in range(64)],device="cuda:0")
    batch = {k:y[k].expand(64,*y[k].shape[1:]) for k in
             ("imu","imu_frame_mask","imu_condition_present","imu_timestamps")}
    control, present = encode_control(encoder,dict(batch,sensor_mask=masks))
    polluted = torch.where(masks[:,None,:,None],batch["imu"],float("nan"))
    other, flags = encode_control(encoder,dict(batch,imu=polluted,sensor_mask=masks))
    torch.testing.assert_close(other,control,atol=0,rtol=0)
    assert torch.equal(present,masks.any(-1)) and torch.equal(present,flags)
    assert torch.count_nonzero(control[0])==0 and torch.isfinite(control).all()
    assert torch.all(control[1:].abs().sum(dim=(1,2))>0)
    return dict(nonempty=63,empty_control_zero=True,masked_nan_invariant=True)


def run(gpu):
    assert torch.cuda.device_count()==1 and os.environ["CUDA_VISIBLE_DEVICES"]==GPUS[gpu]
    plan = read(OUT/"plan.json")
    verify(plan["source"])
    source = read(verify(plan["archive"]))
    refs = {r["motion_id"]:r for r in read(verify(plan["six_ref"]))["rows"]}
    tasks = {t["motion_id"]:t for t in source["examples"]}
    dataset = read(verify(source["dataset"]))
    mean,std = [np.load(verify(dataset[k])).astype(np.float32) for k in ("motion_mean","motion_std")]
    cal = read(verify(source["calibration"]))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    state = torch.load(verify(plan["checkpoint"]),map_location="cpu",weights_only=True)
    assert state["updates"]==8000 and state["sensor_slots"]==MASKS["six"]
    model,diff,_,encoder,original,_,backbone = convert_loaded_model(
        load_ric_model(SimpleNamespace(common=source["common"],mean=mean,std=std),state,"cuda:0"),state)
    guided = make_text_imu_guidance_model(model,mode="factorized",branch_execution="batched",bypass_encoder=original).eval()
    with np.load(verify(plan["cache"])) as z:
        text = dict(zip(z["ids"].tolist(),z["text"]))
    evaluator,vectorizer,means = evaluation(source,mean,std)
    start = monotonic()
    fresh = 0
    ids = plan["ids"][gpu::2]
    for n,mid in enumerate(ids,1):
        ex,ref = tasks[mid],refs[mid]
        assert ref["checkpoint"]==plan["checkpoint"] and ref["sampling_seed"]==plan["draw"]
        with np.load(verify(ex["input"])) as z:
            item = {k:z[k] for k in ("imu","reference","gt","motion","acceleration","orientation","timestamps")}
        item["text"]=ex["caption"]
        sample = configured(item,"six",inference=True)
        _,y = batch_inputs([sample],[dict(text_present=True,imu_present=True)],"cuda:0")
        if n==1:
            compact(OUT/str(gpu)/"masks.json",dict(mid=mid,**check_masks(y,encoder)))
        features, motions, metrics, sources = {}, {}, {}, {}
        for method, slots in MASKS.items():
            if method=="six":
                fp=verify(ref["source"])
            else:
                fp=OUT/"features"/method/(mid+".npz")
                if not fp.exists():
                    mask = torch.zeros_like(y["sensor_mask"])
                    mask[0,slots]=True
                    batch = dict(y,sensor_mask=mask,text_embed=torch.from_numpy(text[mid])[None,None].cuda())
                    batch["imu_control"],batch["imu_condition_present"] = encode_control(encoder,batch)
                    batch.pop("imu")
                    batch.pop("imu_reference")
                    batch.update(imu_control_mode="none",text_scale=2.5,imu_scale=1.,joint_scale=1.,
                                 backbone_bypass=torch.zeros(1,dtype=torch.bool,device="cuda:0"))
                    f,noise=sample_addressed_ddpm(guided,diff,y=batch,lengths=batch["lengths"],
                        case_ids=["publication-head-val-"+mid],sample_seed=plan["draw"],
                        backbone_id=source["common"]["backbone"]["sha256"])
                    assert noise[0]["random_plan_id"]==ref["random_plan_id"] and torch.isfinite(f).all()
                    fp.parent.mkdir(parents=True,exist_ok=True)
                    tmp=fp.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp,normalized_humanml263=f.cpu().numpy(),noise=ref["random_plan_id"],
                                        slots=slots,input_sha=ex["input"]["sha256"],model_sha=plan["checkpoint"]["sha256"])
                    tmp.replace(fp)
                    fresh+=1
            with np.load(fp) as z:
                if method!="six":
                    assert str(z["noise"])==ref["random_plan_id"] and z["slots"].tolist()==slots
                    assert str(z["input_sha"])==ex["input"]["sha256"] and str(z["model_sha"])==plan["checkpoint"]["sha256"]
                features[method]=z["normalized_humanml263"][0,:,0].T
            sources[method]=artifact(fp)
            motion=backbone.decode_motion(torch.from_numpy(features[method].T)[None,:,None].cuda())[0].cpu().numpy()
            met,_,_=metrics_for(motion,item,mean,std,cal,"six")
            metrics[method]=dict(arm=met["left_forearm_acceleration_RMSE_m_s2"],leg=met["right_lower_leg_acceleration_RMSE_m_s2"],
                                 jerk=float(np.linalg.norm(np.diff(motion.astype(float),n=3,axis=0)*20**3,axis=-1).mean()))
            motions[method]=motion.astype(float).round(5).tolist()
        te,me=co_embeddings(evaluator,vectorizer,[ex]*4,list(features.values()),means,Counter())
        for m,match in zip(MASKS,np.linalg.norm(te-me,axis=1)):
            metrics[m]["matching"]=float(match)
        for k,refkey in (("matching","matching_score"),("arm","left_forearm_acceleration_RMSE_m_s2"),
                         ("leg","right_lower_leg_acceleration_RMSE_m_s2")):
            np.testing.assert_allclose(metrics["six"][k],ref["metrics"][refkey],atol=3e-5,rtol=1e-5)
        compact(OUT/"review"/(mid+".json"),dict(mid=mid,caption=ex["caption"],gt=item["gt"].astype(float).round(5).tolist(),
                motions=motions,metrics=metrics,source=ex["source_group_id"],features=sources,noise=ref["random_plan_id"]))
        eta=round((monotonic()-start)*(len(ids)-n)*3/max(1,fresh))
        compact(OUT/str(gpu)/"progress.json",dict(done=n,total=len(ids),eta_seconds=eta,mid=mid))
        print(f"GPU {gpu}: {mid} {n}/{len(ids)}, ETA {eta}s",flush=True)


def summarize():
    plan=read(OUT/"plan.json")
    rows=[read(OUT/"review"/(mid+".json")) for mid in plan["ids"]]
    assert len({r["source"] for r in rows})==32
    for row in rows:
        for ref in row["features"].values():
            verify(ref)
    values=[r["metrics"] for r in rows]
    means={m:{k:float(np.mean([r[m][k] for r in values])) for k in values[0][m]} for m in MASKS}
    effects={m:{k:interval([r["pair"][k]-r[m][k] for r in values]) for k in means[m]} for m in ("arm","leg","six")}
    passed=all(effects[m][k]["ci95"][1]<0 for m,k in [("arm","leg"),("leg","arm")])
    compact(OUT/"summary.json",dict(plan=artifact(OUT/"plan.json"),n=32,means=means,pair_minus=effects,
                                    both_improved=passed,encoder_checks=[read(OUT/str(g)/"masks.json") for g in (0,1)]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","0","1","summarize"])
    action=parser.parse_args().action
    torch.set_num_threads(2)
    if action=="prepare":
        prepare()
    elif action=="summarize":
        summarize()
    else:
        with (OUT/(action+".lock")).open("a") as lock, torch.no_grad():
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(int(action))
