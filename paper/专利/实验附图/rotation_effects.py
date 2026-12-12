"""图 7。读取逐来源九组结果，复算来源配对区间。"""
import matplotlib.pyplot as plt
import numpy as np

from render import read, save


def paired_fig():
    root = "forearm-axis-20261213-v1"
    plan = read(f"{root}/plan.json")
    rows = [read(f"{root}/rows/{mid}.json") for mid in plan["ids"]]
    assert len({r["source"] for r in rows}) == 512
    methods = ["writeback", "axis_only", "combined", "offset10"]
    labels = ["位置目标写回", "仅校正前臂方向", "肘部写回＋方向", "组合后标定偏转 10°"]
    fig, axes = plt.subplots(1,2,figsize=(8.4,3.3),layout="constrained",sharey=True)
    index = np.random.default_rng(20261130).integers(512,size=(5000,512))
    for ax, metric, title in zip(axes, ["rmse","wrist_rmse"], ["安装点加速度误差变化", "腕关节加速度误差变化"]):
        for j, method in enumerate(methods):
            delta = np.array([[cell[method][metric]-cell["root"][metric]
                               for cell in row["cells"].values()] for row in rows]).mean(1)
            mean = delta.mean()
            lo,hi = np.quantile(delta[index].mean(1),[.025,.975])
            if method == "combined":
                effect=read(f"{root}/summary.json")["combined_minus"]["root"][metric]
                np.testing.assert_allclose([mean,lo,hi],[effect["mean"],*effect["ci95"]],atol=1e-9)
            color = "#135c6c" if method=="combined" else "#343f4a"
            ax.errorbar(mean,j,xerr=[[mean-lo],[hi-mean]],fmt="D" if method=="combined" else "o",
                        color=color,capsize=4,markersize=6)
            ax.annotate(f"{mean:+.3f}" if abs(mean)>.0005 else "0.000",(mean,j),
                        xytext=(0,9),textcoords="offset points",ha="center",fontsize=9,color=color)
        ax.axvline(0,color="#68747b",linestyle="--",linewidth=.9,zorder=0)
        ax.set_xlim((-.25,.06) if metric=="rmse" else (-2.12,.55))
        ax.set_ylim(3.45,-.65)
        ax.set_yticks(range(4),labels)
        ax.set_title(title,pad=9)
        ax.set_xlabel("相对原反馈的 RMSE 差（m/s²）")
        ax.grid(axis="y",alpha=.14)
    fig.suptitle("双前臂旋转输出对照　｜　512 个来源，横线为配对 95% 区间",fontsize=13)
    save(fig,"图7-旋转输出与腕部跟随")


if __name__=="__main__":
    paired_fig()
