"""从归档结果重新导出交底书图 4–6：使用 itm 环境执行本文件。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2] / "outputs/itm_rework/analysis"
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
# Embed outlines: the installed Noto CJK collection uses CFF, not TrueType.
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "pdf.fonttype": 3,
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    return json.loads((DATA / name).read_text())


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def feedback():
    summary = read("patent-forearm-test-grid-20261127-v1/summary.json")
    assert summary["n"] == 512
    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    metrics = ["left_rmse", "right_rmse", "relative_accel_rmse"]
    for i, (key, label, symbol) in enumerate(zip(
            ["paired", "shared", "local", "combined"],
            ["无反馈", "共同平移", "分别绕肩", "组合修正"], ["o", "s", "^", "D"])):
        y = np.arange(3) + (i - 1.5) * .145
        ax.scatter([summary["means"][key][m] for m in metrics], y, marker=symbol,
                   label=label, s=45, edgecolors="black", linewidth=.7)
    ax.set_yticks(range(3), ["左安装点", "右安装点", "左右加速度差"])
    ax.invert_yaxis()
    ax.set_xlabel("加速度向量 RMSE（m/s²，越小越好）")
    ax.set_title("双前臂反馈自由度对照　｜　512 个测试来源")
    ax.grid(axis="x", alpha=.22)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    save(fig, "图4-双前臂反馈")


def priority():
    summary = read("arm-priority-20261201-v1/summary.json")
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5), layout="constrained")
    for row, (key, task, unit, scale) in enumerate([
            ("count", "反复抬落与一次抬落", "个峰", 1),
            ("height", "举过头与垂于两侧", "百分点", 100)]):
        for ax, metric, title, factor in zip(axes[row], ["separation", "rmse"],
                [f"{task}的行为差（{unit}）", "左右安装点平均 RMSE（m/s²）"], [scale, 1]):
            points = [summary["effects"][key][metric][k] for k in ("text", "fixed", "demo")]
            y = np.array([p["mean"] for p in points]) * factor
            lo, hi = np.array([p["ci95"] for p in points]).T * factor
            ax.errorbar(range(3), y, yerr=[y-lo, hi-y], fmt="o", capsize=4, color="#24485e")
            ax.set_xticks(range(3), ["0.25", "0.50", "1.00"])
            ax.set(xlim=(-.4, 2.4), title=title)
            ax.grid(axis="y", alpha=.22)
            if row == 1:
                ax.set_xlabel("IMU 引导系数")
    fig.suptitle("显式优先级对照　｜　32 个开发来源，误差线为来源重采样 95% 区间")
    save(fig, "图5-显式优先级")


def rotation():
    mid = "000454"  # 沿用原实验报告中的示例。
    original = read(f"forearm-fk-20261203-v2/review/{mid}.json")
    result = read(f"forearm-rotation-writeback-20261205-v1/review/{mid}.json")
    assert original["caption"] == result["caption"]
    def relative(motion):
        xyz = np.asarray(motion)
        return 100 * (xyz - xyz[:, :1])
    base = relative(result["motions"]["root"])
    fixed = relative(result["motions"]["writeback"])
    target = base + relative(original["motions"]["pos_feedback"]) - relative(original["motions"]["pos_raw"])
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.0), layout="constrained", sharex=True, sharey="row")
    for col, (j, title) in enumerate(zip([20, 21], ["左腕", "右腕"])):
        ax = axes[0, col]
        t = np.arange(len(base)) / 20
        for data, label, style, color in [(base, "原反馈", "--", "#888888"),
                (target, "反馈要求的局部目标", "-", "black"),
                (fixed, "旋转写回后", ":", "#17789b")]:
            ax.plot(t, data[:, j, 1], style, color=color, lw=2, label=label)
        ax.set_title(title)
        ax.grid(alpha=.18)
        residual_ax = axes[1, col]
        for data, label, style, color in [(base, "原反馈", "--", "#666666"),
                (fixed, "旋转写回后", ":", "#17789b")]:
            distance = np.linalg.norm(data[:, j] - target[:, j], axis=1)
            residual_ax.plot(t, distance, style, color=color, lw=2, label=label)
        residual_ax.set_xlabel("时间（s）")
        residual_ax.grid(alpha=.18)
    axes[0, 0].set_ylabel("腕相对骨盆的竖直高度（cm）")
    axes[1, 0].set_ylabel("腕到三维目标的距离（cm）")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("旋转解码后的腕部轨迹　｜　开发片段 000454，抬臂后放下")
    save(fig, "图6-旋转写回轨迹")


if __name__ == "__main__":
    feedback()
    priority()
    rotation()
