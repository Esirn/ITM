# 实验阶段收尾与下一会话交接

2026-10-12。当前阶段收尾，等待用户在新会话提供导师讨论后的方向，继续实验与论文修改。本次没有启动训练、采样或模型前向，没有修改论文正文或历史冻结协议。

## 当前停在哪里

主任务仍是**文本＋单个头部IMU→全身动作**；双腕作为扩展。工程原型和小规模开发对照已经完整运行，投稿证据尚未补齐。阶段工作模型保留扩展原U100，而不是早期三来源旧U/F，也不是本轮头部辅助损失候选。

| 项目 | 已完成 | 结论／边界 |
| --- | --- | --- |
| 配对数据 | 128 train＋32 val，13个AMASS子数据集；来源文件隔离 | 合成IMU；非正式test；154条新增文本未人工全审 |
| 当前方法 | 冻结MDM/CLIP＋IMU时序编码器＋静态参照编码差＋逐层适配器 | 当前checkpoint仍是head＋wrists联合训练；模块贡献未完成训练消融 |
| 当前共同主表 | MDM、原U100、简单文本＋IMU、简单IMU-only，各32个head来源 | 128完整输出；单种子/K=1；简单IMU-only不是官方IMUPoser |
| head辅助损失候选 | 完整100epoch训练及11条head生成，同8val比较 | 不采用；位置改善5.21%，速度增加1.78%，global增加31.87% |
| 汇报与解释 | PPT/PDF、讲稿、Figure1提示词、离线动作页、QA | QA已解释静态参照、CFG和数据桥，第8页备注已补详细讲解 |

原U100在同32head val上，相对MDM的头部位置误差下降19.02%、速度下降10.93%、全身相对姿态下降12.65%；头部jerk却增加73.29%。相对两个简单基线仍有位置、姿态或质量代价，不能声称全面优越。局部监督候选8val与主表32val分别保留，不拼表。

弓步未认证修复；用户对旧出拳转身／右腿后举的正面观感来自非盲训练参考，不能转成验证成绩。静态参照差分不是设备标定；离线数据桥的坐标映射使用源动作GT，尚不具备真实耳机在线校准的证据。基金摘要仅作参考背景，不据此把本文改写为全部基金研究目标。

## 收尾核验

[本次核验记录](SESSION_CLOSEOUT_CHECK_20261012.json)核对了：

- 最近六个已知队列均为终态：五个completed，一个历史预检failed；没有恢复或覆盖失败记录。completed队列里残留的`active_case`只是最后处理的实例，不表示仍在运行。
- 只读宿主机进程检查未发现工作目录在本仓库下的已知ITM Python训练／采样worker或uvicorn进程。本次没有停止或干预其他进程。
- 原U100及未采用候选两份权重SHA正确；160份训练／验证输入与142份不重复预测文件SHA正确。
- 两组对照的来源集合／分母一致，120个聚合标量与已保存逐来源行重放一致。没有重解码、重算整套运动指标或重复运行全量软件测试。

## 新会话最小阅读顺序

1. 本文，明确当前方案与已完成范围。
2. [32head共同主表](protocol/HEAD_VALIDATION32_EVALUATION_20261010.md)。
3. [PPT问答](../PPT-20261010/QA.md)，尤其第6、7、8页，避免混淆参考差分、设备校准、计数与实验优越性。
4. 按导师的新方向，再读[官方head基线接口](HEAD_IMUPOSER_INTERFACE_ADDENDUM_20261010.md)、[语义评测资产准备](HEAD_SEMANTIC_EVALUATOR_READINESS_20261010.md)和[候选取舍](protocol/HEAD_PRIMARY_CANDIDATE_EVALUATION_20261010.md)。

[CURRENT_STATE.md](CURRENT_STATE.md)保留2026-10-10实验交付状态，内容和来源哈希不改；其中实验交付时的Git描述是历史状态。当前分支已合并为master。旧长提示词可从Git历史恢复，新的[NEW_SESSION_PROMPT.md](NEW_SESSION_PROMPT.md)作为接管入口。

## 继续工作必需的本地产物

| 内容 | 路径／身份 |
| --- | --- |
| 当前工作权重 | `outputs/itm_rework/method/expanded_canonical_training_authorized_20261009_v2/artifacts/expanded_U.pt` |
| 工作权重SHA-256 | `be0d7fe7fb92e792ba36bdfe016e4a31f390583b987c5d4148cf5547a3518e11` |
| 未采用候选 | `outputs/itm_rework/method/head_primary_training_authorized_20261010_v2/artifacts/expanded_U.pt`，SHA以`77e97455`开头 |
| 共同输入索引 | `outputs/itm_rework/method/expanded_canonical_inputs_20261009_v1/dataset.json` |
| 32head结果 | `outputs/itm_rework/protocol/head_validation32_evaluation_20261010_v1/`中的`aggregates.json`、`rows.json`、`summary.json` |
| 候选8val结果 | `outputs/itm_rework/protocol/head_primary_evaluation_20261010_v1/` |
| MDM基座 | `outputs/mdm/checkpoints_extracted/humanml_trans_enc_512/model000475000.pt` |
| 原始身体／外部代码 | `/home/a200/0relatedworks/IMUPoser`、`/home/a200/0relatedworks/motion-diffusion-model`及已绑定AMASS来源 |
| Python | `/home/a200/miniconda3/envs/itm/bin/python`；运行入口通常用`PYTHONPATH=src:scripts`、`OMP_NUM_THREADS=2` |

权重、数据、完整实验outputs仍在本地并被Git忽略。Git提交与SHA记录不是大产物备份；新会话在同一仓库可直接复用，换机器则必须另行准备这些资产。前端不作为实验前置条件，动作审阅可用[离线HTML](../PPT-20261010/visualizations/offline_review.html)。

## 后续缺口与讨论后的优先级

导师讨论内容尚未在本会话提供，**不推测其决定**。此前建议是官方IMUPoser head适配与共同对照、文本语义／联合条件贡献、核心结构重训消融，随后扩大数据、正式test与多种子。这是讨论前的建议，不是新会话必须机械执行的旧排程。

新会话应先按用户提供的导师意见确认任务边界、保留模块、最低对比／消融矩阵及论文主张，再按完整可审阅交付推进。可以维护实验与论文两侧；不再让旧“03独立论文会话”分工阻挡本次用户授权的论文修改。现有`paper/latex-ITM/sec-cn/*.tex`含旧措辞，使用时核对，不直接照搬未验证成绩。可以先写确定的方法与实验设置，把待验证结论明确占位，避免每轮都大范围改正文。

不因接管而重跑已完成的候选、旧均值探针、单弓步诊断或全量预检；只有新问题确实需要时才新增实验。负结果与冻结身份完整保留，新方案用新计划和新输出目录。

用户长期GPU自主授权继续有效，首选物理cuda:1；无需再次逐次手动批准，也不要求GPU完全空闲。新队列仍需核对实际设备、可用资源、独立身份、预算与首故障停止，不干预他人进程。旧沙箱看不到GPU设备属于执行环境限制，不能当成方法无效或未经授权的证据。
