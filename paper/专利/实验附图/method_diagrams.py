"""交底书图 1–3。按 S1–S5 绘制用于打印的黑白流程图。"""
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from render import plt, save


def sheet(h):
    fig, ax = plt.subplots(figsize=(7, h * .7))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 10), ylim=(h, 0))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, txt, diamond=False):
    patch = (Polygon([(x-w/2, y), (x, y-h/2), (x+w/2, y), (x, y+h/2)]) if diamond
             else Rectangle((x-w/2, y-h/2), w, h))
    patch.set(facecolor='white', edgecolor='black', lw=1.05)
    ax.add_patch(patch)
    ax.text(x, y, txt, ha='center', va='center', size=12, linespacing=1.25)


def arrow(ax, *pts):
    if len(pts)>2:
        ax.plot(*zip(*pts[:-1]), color='black', lw=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', color='black',
                                 mutation_scale=12, shrinkA=0, shrinkB=0, lw=1))


def inputs():
    fig, ax = sheet(4.8)
    box(ax, 2.7, .48, 5.1, .76, '佩戴集合及惯性示范\n加速度、朝向、时间戳')
    box(ax, 2.7, 1.78, 5.1, .76, '按部位排列并屏蔽缺失槽位\n按物理时间编码')
    box(ax, 7.8, .48, 3.95, .76, '全身动作描述')
    box(ax, 7.8, 1.78, 3.95, .76, '文本编码')
    box(ax, 1.13, 3.1, 1.96, .76, '采样噪声')
    box(ax, 6.3, 3.1, 6.95, .76, '在文本条件去噪网络中逐层注入惯性特征')
    box(ax, 6.3, 4.32, 6.95, .76, '得到全身动作预测，按需校正并输出骨架')
    for x in (2.7,7.8):
        arrow(ax,(x,.86),(x,1.4))
    arrow(ax,(2.7,2.16),(2.7,2.43),(4.1,2.43),(4.1,2.72))
    arrow(ax,(7.8,2.16),(7.8,2.72))
    arrow(ax,(2.11,3.1),(2.825,3.1))
    arrow(ax,(6.3,3.48),(6.3,3.94))
    save(fig,'图1-可组合佩戴与生成')


def measure():
    fig, ax = sheet(6.45)
    box(ax,2.35,.5,4.45,.78,'由中间预测解码\n头关节的世界位置')
    box(ax,7.55,.5,4.6,.78,'输入朝向、安装偏移\n与物理时间戳')
    for x in (2.35,7.55):
        arrow(ax,(x,.89),(x,1.34))
    box(ax,5,1.75,9.75,.82,'合成安装点位置，差分、平滑并对齐采样时刻\n与输入线加速度比较，计算有效帧的残差')
    arrow(ax,(5,2.16),(5,2.52))
    box(ax,5,3.28,7.2,1.52,'残差第 95 百分位\n是否超过容差？',True)
    for x,y,label in [(2.35,1.4,'是'),(7.65,8.6,'否')]:
        edge=.59 if label=='是' else 9.41
        arrow(ax,(y,3.28),(edge,3.28),(edge,4.34),(x,4.34),(x,4.62))
        ax.text(edge+.15 if label=='是' else edge-.46,3.93,label,size=11)
        arrow(ax,(x,5.4),(x,5.81))
    box(ax,2.35,5.01,4.46,.78,'求平滑位移并限幅\n更新位置和速度通道')
    box(ax,7.65,5.01,4.46,.78,'沿用该步预测')
    box(ax,5,6.08,9.76,.54,'代入扩散后验，继续采样')
    save(fig,'图2-安装点反馈')


def distribute():
    fig, ax = sheet(6.18)
    for x,side in ((2.4,'左'),(7.6,'右')):
        box(ax,x,.48,4.6,.76,side+'前臂安装点残差\n超限则求位移，否则取零')
        arrow(ax,(x,.86),(x,1.28))
    box(ax,5,1.59,9.8,.62,'在世界坐标系中分解两侧建议位移')
    for x in (2.4,7.6):
        arrow(ax,(x,1.9),(x,2.28))
    box(ax,2.4,2.67,4.6,.78,'半和决定共同平移\n按全段最大位移限幅')
    box(ax,7.6,2.67,4.6,.78,'半差决定局部目标\n左侧加半差，右侧减半差')
    arrow(ax,(2.4,3.06),(2.4,3.5))
    arrow(ax,(7.6,3.06),(7.6,3.5))
    box(ax,2.4,3.91,4.6,.82,'逐帧扣除已用平移量\n计算剩余可用位移')
    box(ax,7.6,3.91,4.6,.82,'按余额限制绕肩转角\n同侧肘、腕共同旋转')
    arrow(ax,(4.7,3.91),(5.3,3.91))
    arrow(ax,(2.4,4.32),(2.4,4.72))
    arrow(ax,(7.6,4.32),(7.6,4.72))
    box(ax,5,5,9.8,.56,'更新根运动、相应关节位置和速度，核对本次位移')
    arrow(ax,(5,5.28),(5,5.56))
    box(ax,5,5.82,9.8,.52,'采样中继续去噪，或在末端按需写回局部旋转')
    save(fig,'图3-双前臂修正')


if __name__=='__main__':
    inputs()
    measure()
    distribute()
