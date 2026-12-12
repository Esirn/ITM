"""Source-paired replication on the frozen 512 × 3 × 3 forearm archives."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_half_grid_20261201 as grid
import test_forearm_rotation_writeback_20261205 as wb
from check_forearm_fk_20261203 import artifact, compact, factorial, hml, prior, read, verify

OUT = grid.OUT.parent / "forearm-writeback-grid-20261213-v1"
DOSES = ("half", "full")
METHODS = ("raw", "root", "writeback", "reverse")
GPU_IDS = ["GPU-d37bc466-7ddc-4a40-e1e6-952a58d89004", "GPU-43c2f925-db05-c655-bb46-25196d0627d6"]


def prepare():
    source = read(grid.OUT / "plan.json")
    parts = [part for part in source["parts"] if part["stage"] == "test"]
    ids = source["ids"]
    test = read(verify(source["test_plan"]))
    development = read(prior.PUBLISHED)
    groups = {t["source_group_id"] for t in test["examples"]}
    assert len(set(ids)) == len(groups) == len(test["examples"]) == 512
    assert set(ids) == {t["motion_id"] for t in test["examples"]}
    assert not groups.intersection(t["source_group_id"] for t in development["examples"])
    assert len(parts) == 9 and {(p["job"]["training_seed"], p["draw"]) for p in parts} == {
        (t, d) for t in range(20261012, 20261015) for d in range(20261112, 20261115)}
    fk = read(wb.old.OUT / "plan.json")
    assert artifact(Path(hml.__file__)) == fk["decoder"]
    assert artifact(Path(factorial.correct.__code__.co_filename)) == fk["corrector"]
    plan = dict(archive=artifact(grid.OUT / "plan.json"), ids=ids, review_ids=ids,
                cells=[p["key"] for p in parts], doses=DOSES, methods=METHODS,
                primary="half: mean left/right conditional acceleration RMSE of written FK minus original terminal FK",
                secondary="full guidance replication; reversed local delta; target distance, jerk, relative acceleration, GT FK wrist and forearm diagnostics",
                paired="Average nine cells per source first. Resample sources 5000 times as in factorial.interval.",
                wrist="World central second difference +/- 2 frames, no observed rotation. Same FK for paired GT.",
                review="First training and sampling seed, half strength, all sources",
                bone_template=fk["bone_template"], decoder=fk["decoder"], corrector=fk["corrector"],
                writer=artifact(Path(wb.__file__)), runner=artifact(Path(__file__)),
                formal_test_admitted=source["formal_test_admitted"])
    path = OUT / "plan.json"
    if path.exists():
        assert read(path) == {**plan, "doses": list(DOSES), "methods": list(METHODS)}
    else:
        compact(path, plan)


def relative(pose):
    return pose - pose[:, :1]


def vector_rmse(x):
    return float(np.sqrt(np.mean((x**2).sum(axis=-1))))


def score(pose, target, sites, reference):
    # Keep scoring outside the update. GT is used only for independent diagnostics.
    errors = [a @ pose[:, 18+i] + bias - observation
              for i, (a, bias, observation) in enumerate(sites)]
    pose = pose.astype(float)
    wrist = pose[:, 20:22] - reference[:, 20:22]
    central = (wrist[4:] + wrist[:-4] - 2*wrist[2:-2]) / .1**2
    def direction(joints):
        arm = joints[:, 20:22] - joints[:, 18:20]
        return arm / np.linalg.norm(arm, axis=-1, keepdims=True)
    dot = np.sum(direction(pose) * direction(reference), axis=-1)
    residual = (relative(pose) - relative(target))[:, wb.ARMS]
    return dict(rmse=float(np.mean([vector_rmse(e) for e in errors])),
                relative_rmse=vector_rmse(errors[0]-errors[1]),
                residual_cm=float(100*np.linalg.norm(residual, axis=-1).mean()),
                jerk=float(np.linalg.norm(np.diff(pose,n=3,axis=0)*20**3, axis=-1).mean()),
                wrist_rmse=vector_rmse(central),
                axis_deg=float(np.rad2deg(np.arccos(np.clip(dot,-1,1))).mean()))


def evaluate(raw, feedback, mean, std, skel, sites, reference, archived):
    corrected = factorial.correct(raw, feedback)
    np.testing.assert_array_equal(raw[:, 67:193], corrected[:, 67:193])
    x, y = [torch.from_numpy(feat * std + mean) for feat in (raw, corrected)]
    before, after = [hml.recover_from_ric(feat, 22).numpy() for feat in (x, y)]
    for i, (a, b, obs) in enumerate(sites):
        reconstructed = vector_rmse(a @ after[:, 18+i] + b - obs)
        np.testing.assert_allclose(reconstructed, archived[("left_rmse", "right_rmse")[i]], atol=2e-4, rtol=2e-5)
    base = hml.recover_from_rot(y, 22, skel).numpy()
    delta = relative(after) - relative(before)
    target = base + delta
    motions = dict(raw=hml.recover_from_rot(x, 22, skel).numpy(), root=base)
    for key, dest in (("writeback", target), ("reverse", base-delta)):
        result = hml.recover_from_rot(wb.writeback(y, base, dest, skel), 22, skel).numpy()
        np.testing.assert_allclose(result[:, :18], base[:, :18], atol=1e-6, rtol=0)
        def lengths(joints):
            return np.linalg.norm(joints[:, 18:22] - joints[:, 16:20], axis=-1)
        np.testing.assert_allclose(lengths(result), lengths(base), atol=2e-6, rtol=0)
        motions[key] = result
    values = {key: score(pose, target, sites, reference) for key, pose in motions.items()}
    return values, motions


def run(gpu):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU_IDS[gpu] and torch.cuda.device_count() == 1
    plan = read(OUT / "plan.json")
    for key in ("writer", "runner", "corrector", "decoder"):
        verify(plan[key])
    source = read(verify(plan["archive"]))
    test = read(verify(source["test_plan"]))
    tasks = {t["motion_id"]:t for t in test["examples"]}
    noise = read(verify(source["full_grid"]))["noise"]
    parts = [p for p in source["parts"] if p["stage"] == "test"]
    _, base, _, mean, std, _, cal = prior.assets()
    assert base["calibration"] == source["calibration"]
    skel = hml.Skeleton(torch.from_numpy(hml.t2m_raw_offsets), hml.t2m_kinematic_chain, "cpu")
    skel.get_offsets_joints(torch.from_numpy(np.load(verify(plan["bone_template"]))[0]).float())
    start = monotonic()
    fresh = 0
    ids = plan["ids"][gpu::2]
    for n, mid in enumerate(ids, 1):
        path = OUT / "rows" / (mid + ".json")
        task = tasks[mid]
        if path.exists():
            row = read(path)
            assert row["mid"] == mid and row["source"] == task["source_group_id"]
            verify(row["review"])
            continue
        item = prior.read_item(task)
        with np.load(verify(task["input"])) as z:
            reference = hml.recover_from_rot(torch.from_numpy(z["motion"]*std + mean), 22, skel).numpy().astype(float)
        feedback = factorial.study.timing.bilateral.CommonDifferentialFeedback(item, cal, mean, std, "cuda:0")
        sites = [(s.a.cpu().numpy(), s.b.cpu().numpy(), s.observed.cpu().numpy()) for s in feedback.sites]
        cells = {}
        review = OUT / "review" / (mid + ".json")
        for part in parts:
            record = read(grid.directory(part) / "records" / (mid + ".json"))
            assert (record["mid"], record["key"], record["checkpoint"], record["input"], record["noise"]) == (
                mid, part["key"], part["job"]["checkpoint"], task["input"], noise[str(part["draw"])][mid])
            cell = {}
            for dose, key, array in [("half", "features", "half"), ("full", "archive", "paired")]:
                with np.load(verify(record[key])) as z:
                    raw = z[array]
                values, clips = evaluate(raw, feedback, mean, std, skel, sites, reference,
                                         record["metrics"][dose+"_feedback"])
                cell[dose] = values
                if part == parts[0] and dose == "half":
                    for label, clip in clips.items():
                        check, _ = prior.measurement(clip,item,cal)
                        np.testing.assert_allclose(values[label]["rmse"], (check["left_rmse"]+check["right_rmse"])/2,
                                                   atol=1e-6,rtol=0)
                    compact(review,dict(mid=mid, caption=task["caption"], gt=reference.round(5).tolist(),
                                        metrics=values, motions={k:v.astype(float).round(5).tolist() for k,v in clips.items()}))
            cells[part["key"]] = cell
        compact(path,dict(mid=mid, source=task["source_group_id"], review=artifact(review), cells=cells))
        fresh += 1
        eta = round((monotonic()-start)*(len(ids)-n)/fresh)
        compact(OUT / str(gpu) / "progress.json",dict(done=n,total=len(ids),eta_seconds=eta,mid=mid))
        if n == 1 or n%10 == 0 or n == len(ids):
            print(prior.now().isoformat(), f"GPU {gpu}: {n}/{len(ids)} sources, ETA {eta}s", flush=True)


def summarize():
    plan = read(OUT / "plan.json")
    rows = [read(OUT / "rows" / (mid+".json")) for mid in plan["ids"]]
    assert len({r["source"] for r in rows}) == 512
    for mid,row in zip(plan["ids"],rows):
        assert mid == row["mid"] and list(row["cells"]) == plan["cells"]
        verify(row["review"])
    metrics = list(rows[0]["cells"][plan["cells"][0]]["half"]["root"])
    report = {}
    for dose in DOSES:
        values = np.array([[[[cell[dose][m][k] for k in metrics] for m in METHODS]
                             for cell in row["cells"].values()] for row in rows])
        assert values.shape == (512,9,4,len(metrics)) and np.isfinite(values).all()
        means = {m:dict(zip(metrics,v)) for m,v in zip(METHODS,values.mean((0,1)))}
        effects = {}
        for name in ("root","reverse"):
            diff = values[:,:,2] - values[:,:,METHODS.index(name)]
            effects[name] = {}
            for j,k in enumerate(metrics):
                change = diff[:,:,j].mean(1)
                effects[name][k] = dict(**factorial.interval(change), by_cell=diff[:,:,j].mean(0).tolist(),
                    lower=int((change < -1e-5).sum()), higher=int((change > 1e-5).sum()))
        report[dose] = dict(means=means,writeback_minus=effects)
    compact(OUT/"summary.json",dict(n=len(rows),cells=plan["cells"],plan=artifact(OUT/"plan.json"),**report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","0","1","summarize"])
    action = parser.parse_args().action
    torch.set_num_threads(1)
    if action == "prepare":
        prepare()
    elif action == "summarize":
        summarize()
    else:
        with (OUT / (action+".lock")).open("a") as lock, torch.inference_mode():
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(int(action))
