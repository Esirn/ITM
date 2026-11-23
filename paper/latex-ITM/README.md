# ITM中文IEEE LaTeX稿

2026-10-12已按导师讨论后的方向修订。任务为文本＋单头IMU的全身动作生成，双腕为扩展；主场景是已有穿戴设备控制虚拟角色。正文以实际U100实现和共同32val开发证据为准。

## 阅读与证据

- [统一实验协议与讨论回应](../../docs/itm_rework/DISCUSSION_RESPONSE_AND_PROTOCOL_20261012.md)包含静态信息、强基线、数据扩展、指标与真实设备边界。
- [Method](sec-cn/3_method.tex)描述当前ordered-concat时序编码、物理时间编码、静态参照差分、固定零bias与四分支CFG；绝对编码明确为待验证候选。
- [Experiments](sec-cn/4_experiments.tex)包含四方法共同32val控制与语义表、同8val辅助损失负结果、后续实验矩阵。
- 数值来源为[32val冻结报告](../../docs/itm_rework/protocol/HEAD_VALIDATION32_EVALUATION_20261010.md)及[候选8val报告](../../docs/itm_rework/protocol/HEAD_PRIMARY_CANDIDATE_EVALUATION_20261010.md)，不混合人口。
- 2026-10-14新增[同32val语义与生成质量评价](../../docs/itm_rework/protocol/HEAD_VALIDATION32_SEMANTICS_20261014.md)，复用128条已有动作；未新增训练、采样或数据重建。条件Multimodality、接触、正式test、多种子及新MotionLab共同评价仍未完成。

编译入口为[main-cn.tex](main-cn.tex)，七个中文章节位于sec-cn，文献为[references.bib](sec-cn/references.bib)。本次正文独立修订，不再声称与[历史Markdown草稿](../论文草稿.md)同步。英文sec目录、历史草稿、旧实验产物和Git记录保留原样；旧模型／旧人口成绩不进入当前中文主结果。IEEEtran.cls保留原模板。

2026-10-14使用TeX Live 2026、XeLaTeX／BibTeX／latexmk编译通过。新增语义表后的[当前中文稿PDF](../../outputs/itm_rework/paper/chinese_head32_semantics_20261014_v1/main-cn.pdf)为7页、6张表；[实验验收记录](../../docs/itm_rework/protocol/head32_semantics_20261014_v2/audit.json)与[初次TeX环境验收](../../docs/itm_rework/PAPER_TEX_BUILD_CHECK_20261014.json)分别保留。

## Windows／TeXstudio与Overleaf

使用UTF-8、XeLaTeX及BibTeX。TeXstudio打开main-cn.tex；Overleaf将整个latex-ITM目录上传，主文件选择main-cn.tex，编译器选择XeLaTeX。

在latex-ITM目录依次运行：

    xelatex main-cn.tex
    bibtex main-cn
    xelatex main-cn.tex
    xelatex main-cn.tex

也可运行：

    latexmk -xelatex main-cn.tex

需ctex、fandol、TeX Gyre Termes、IEEEtran（含IEEEtran.bst）、booktabs、tabularx、seqsplit、xurl、hyperref。Fandol与Termes按TeX字体文件加载，不依赖系统字体名注册。子文件不可单独编译。

本机可在latex-ITM目录将中间文件输出到独立目录：

    latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -latexoption=-no-shell-escape -outdir=../../outputs/itm_rework/paper/chinese_head32_semantics_20261014_v1 main-cn.tex

## 当前编辑与验收范围

- 七个章节统一任务、实际方法、当前结果与待执行设计；当前共6张可编辑表格。
- 旧Stage模型、大规模旧划分和旧语义成绩退出主结果叙述；历史负结果在原报告、旧草稿及Git保留。
- 补充视频运动恢复、AMASS及SMPL来源，MotionLab文献更新为正式ICCV2025记录。
- 2026-10-12的[静态验收记录](../../docs/itm_rework/DISCUSSION_PROTOCOL_CHECK_20261012.json)保存当日检查明细与文件指纹，作为历史记录保留。
- 新增语义表后实际编译通过，未定义引用、缺字、字体形状替代和Overfull溢出均为0。初次6页字体／版面验收保留，当前7页与新增语义表另行检查。
- 初次TeX环境检查调整了字体加载、长URL换行和CFG公式分行；本轮另外补入共同语义实验及其证据边界。当前日志有显式重定义CJK字体提示，以及两处普通Underfull留白提示；没有Overfull溢出，逐页检查未发现裁切。
- 作者、单位、目标期刊与最终图件尚待补充；这是内部中文研究稿。
