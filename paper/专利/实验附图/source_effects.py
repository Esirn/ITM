"""按动作来源复算交底书第六节的误差变化与图 8。在 itm 环境运行。"""
import numpy as np
from render import DATA, read, save, plt

GRID = "patent-forearm-test-grid-20261127-v1"
AXIS = "forearm-axis-20261213-v1"
LEVER = "forearm-lever-20261213-v1"


def paired():
    summary = read(f"{GRID}/summary.json")
    tags = summary["cells"]
    methods = {p.parent.name: read(p) for p in (DATA / GRID).glob("[01]/wrists-*/metrics.json")}
    methods["wrists-20261012-20261112"] = read(f"{GRID}/archive.json")
    assert len(tags) == len(set(tags)) == 9 and set(tags) == set(methods)
    mids = read(f"{AXIS}/plan.json")["ids"]
    assert len(set(mids)) == len(mids) == 512 and all(set(mids) == set(m) for m in methods.values())
    data = {GRID: [[methods[t][m] for t in tags] for m in mids]}
    sources = {}
    for study in (AXIS, LEVER):
        rows = [read(f"{study}/rows/{m}.json") for m in mids]
        assert all(row["mid"] == m and set(row["cells"]) == set(tags) for m, row in zip(mids, rows))
        sources[study] = [row["source"] for row in rows]
        data[study] = [[row["cells"][t] for t in tags] for row in rows]
    assert sources[AXIS] == sources[LEVER] and len(set(sources[AXIS])) == len(mids)

    def values(study, key, metric):
        a = np.array([[c[key][metric] for c in row] for row in data[study]])
        assert a.shape == (512, 9) and np.isfinite(a).all()
        np.testing.assert_allclose(a.mean(), read(f"{study}/summary.json")["means"][key][metric], atol=1e-7)
        return a

    configs = [
        (GRID, "shared", "combined", "relative_accel_rmse", "仅平移 → 组合修正", "左右加速度差"),
        (AXIS, "root", "writeback", "wrist_rmse", "原反馈 → 位置写回", "双腕加速度"),
        (AXIS, "root", "combined", "wrist_rmse", "原反馈 → 肘部写回加方向", "双腕加速度"),
        (AXIS, "axis_only", "combined", "wrist_rmse", "仅方向 → 肘部写回加方向", "双腕加速度"),
        (LEVER, "joint_refit", "mount", "wrist_rmse", "重标肘中心 → 模板安装点", "双腕加速度"),
    ]
    diffs = []
    for study, before, after, metric, label, name in configs:
        d = values(study, after, metric) - values(study, before, metric)
        delta = d.mean(axis=1)
        # 使用报告中三位小数的分辨率合并微小差异，仅用于计数。
        counts = [int(np.sum(mask)) for mask in (delta < -.001, abs(delta) <= .001, delta > .001)]
        assert sum(counts) == len(mids)
        print(label, name, counts, f"均值 {delta.mean():+.3f} 中位数 {np.median(delta):+.3f}",
              f"九组均值范围 {d.mean(0).min():+.3f} 至 {d.mean(0).max():+.3f}")
        diffs.append((label, counts))
    return diffs


def draw(rows):
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    y = np.arange(len(rows))
    start = np.zeros(len(rows))
    for counts, color, hatch, label in zip(np.array([v for _, v in rows]).T,
            ["#15475A", "#ffffff", "#cccccc"], ["", "", "////"],
            ["误差下降", "近似不变", "误差上升"]):
        ax.barh(y, counts, left=start, color=color, edgecolor="#293a43", linewidth=.6,
                height=.61, hatch=hatch, label=label)
        start += counts
    for j, (_, counts) in enumerate(rows):
        ax.text(524, j, " / ".join(map(str, counts)), va="center", fontsize=11)
    ax.text(524, -.78, "降 / 平 / 升", va="center", weight="bold", fontsize=10)
    ax.set_yticks(y, [s for s,_ in rows])
    ax.set_xlim(0, 710)
    ax.set_ylim(len(rows)-.45, -1.25)
    ax.set_xticks([0,128,256,384,512])
    ax.set_xlabel("动作来源数", x=256/710)
    ax.spines["bottom"].set_bounds(0,512)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.legend(ncol=3, frameon=False, loc="center left", bbox_to_anchor=(-.03,.92),
              handlelength=1.6, columnspacing=1.4)
    ax.axhline(.5, color="#71818c", linestyle=":", linewidth=.8)
    save(fig,"图8-逐来源误差变化")


if __name__ == "__main__":
    draw(paired())
