# 单头绝对编码／参照差分：训练队列与首批结果

2026-10-14。用户查看数据后反馈“数据看起来都没问题”，并明确要求继续实验。本轮记录为整体查看反馈和继续开发训练授权；不代写1437条人工语义审阅。论文及历史权重保持原样。

[训练前端](http://10.21.22.119:8001/static/training-review.html)每10秒检查新增结果，展示三个训练种子的固定验证曲线、每800updates的完整固定条件生成、共同视角的GT／两臂／MDM动画、头部轨迹、IMU输入、逐来源指标及8时刻快照。用户无需额外操作，队列按冻结预算连续执行。

## 冻结的比较

[运行计划](publication_head_reference_ablation_20261014_v1/plan.json)固定1280train／157val，新IMU归一化只使用1280train唯一帧。两个模型均head-only，保留ordered-concat、512维2层8头时序编码、真实物理时间、8层适配器及严格缺失门控；冻结同一MDM／CLIP。绝对编码为E(I)，差分为E(I)−E(I_ref)。静态有效观测不作为缺失；I_ref仍为物理加速度0与初始朝向。

两臂适配器bias都固定零，均有8705024个可训练参数。每个种子重新初始化编码器，种子内两臂张量完全一致，种子间初始化不同；不复用旧U100参数。实例顺序、扩散时间步、噪声、encoder dropout及0.1文本／IMU关闭计划均由冻结寻址表共享。

- 训练种子20261012／20261013／20261014，每臂固定8000updates、128000head实例曝光，即100epoch上限。
- AdamW lr5×10⁻⁵、weight_decay0.01、betas0.9／0.999、eps10⁻⁸；每次16个完整片段等权梯度累积，gradient clip1.0，无填充MDM attention。
- 目标仅为263维均匀扩散x0去噪MSE；不增加已否决的头部辅助损失，不直接优化FID／R-precision。
- 同预算指相同更新和实例曝光；差分每个观测编码两次，编码前向开销另列，不称为相同FLOPs或墙钟成本。
- 首选物理cuda:1，UUID隔离、项目锁、3次资源预检；每种子对7200秒／8GiB上限，全队列21600秒，首故障停止，不自动故障重试或恢复。

相同种子的两臂交替更新；每800updates先核验冻结参数及零bias，再保存两臂checkpoint、验证与生成结果。正式共同比较固定最终8000updates权重；曲线、预览或某列指标不授予挑最好checkpoint的权限。100epoch是开发上限，不是最优轮次结论。

## 固定验证与生成范围

去噪验证为128个分层train和全部157val，每个来源固定t=100／400／700／900及同一噪声，共1140个条件／模型／检查点。文本、IMU均开启，逐片段等权计算FP32预测的双精度MSE。它检查训练进展及过拟合，不替代完整DDPM生成质量。

固定生成来源为001539（看手表）、002137（双臂动作顺序）、014437（下蹲后前跳）、012696（右腿踢击），全部属于val，且在生成前选择。每个检查点每臂各4个完整1000DDPM样本，采样种子20261112、textCFG2.5／IMU1／joint1保持一致；三个训练种子也用同一预览噪声。MDM仅文本基准4条在初始零控制状态生成后复用。计划总计240条训练预览＋4条MDM基准，不将复用次数当成新独立样本。

这4来源报告控制误差、Matching、jerk及GT接触／地面代理及有效分母。**不计算FID、R-precision或条件Multimodality**；完整全来源3次采样重复属于下一项有界评价，不把这4条预览冒充正式主表。来源隔离不是跨受试者或MDM预训练未见，GT坐标映射不是设备标定。

## 首个种子的已核验结果

以下冻结记录对应20261012种子的初始、800和1600updates，后续状态看实时前端。它们不是三种子最终结果。

| 更新／臂 | 绝对 train MSE | 差分 train MSE | 绝对 val MSE | 差分 val MSE |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.054667 | 0.054667 | 0.058267 | 0.058267 |
| 800 | 0.050022 | 0.051266 | 0.053093 | 0.054581 |
| 1600 | 0.049608 | 0.050648 | 0.052386 | 0.053512 |

| 更新／臂 | 编码 | 头部相对位置 m ↓ | 头部相对速度 m/s ↓ | 头部相对jerk m/s³ ↓ | Matching ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 800 | 绝对 | 0.156532 | 0.297331 | 23.715092 | 2.111293 |
| 800 | 差分 | 0.160939 | 0.445888 | 38.686444 | 1.792386 |
| 1600 | 绝对 | 0.133761 | 0.289283 | 27.519405 | 3.037010 |
| 1600 | 差分 | 0.167989 | 0.336361 | 25.444935 | 3.024604 |
| 共享基准 | MDM仅文本 | 0.187028 | 0.501950 | 35.328072 | 2.439627 |

早期绝对编码的头部位置／速度较低，差分在800updates的Matching更好；1600updates时两臂Matching均差于MDM，而绝对编码位置继续降低。去噪验证、局部控制与生成语义的变化并不同步，尚不能决定候选胜出或提前停止。

001539的800updates末帧截图中，GT双臂已较低，生成骨架仍有一臂弯曲／外展。绝对编码Matching为1.1463、差分2.3182、MDM2.4329，但其根轨迹RMSE为0.0934m，差分0.0259m、MDM0.0271m。较好的文本嵌入分数和局部误差不能认证完整手臂阶段或世界位移正确；动画和逐来源表保留这个例子。

## 文本接口限制

[原生文本范围审计](../../../outputs/itm_rework/analysis/publication-head-reference-20261014-v1/native_text_scope.json)仅调用CPU tokenizer，生成模型前向为0。冻结官方MDM在HumanML设置中采用22个CLIP上下文token（20个内容BPE token），评测器另保留最多20个内容词。两者不是同一计数规则。

002137完整文本包含30个CLIP内容BPE token，实际只保留前20个，对应“a man puts his right arm out in front of him then brings it back down repeats with left hand”。末尾右臂侧伸没有进入条件；评测器的29个内容词也被截断。其余3个固定来源的原生CLIP文本未截断。前端展示实际条件文本，不把未进入模型的末尾方向当成已提供的语义。本轮保持冻结基座接口和两臂一致，不在训练中途改token上限。

[全部1437来源的原生文本审计](../../../outputs/itm_rework/analysis/publication-head-reference-20261014-v1/native_text_dataset_scope.json)显示195／1280train及21／157val超过20个内容BPE token；分别最长65和42个。原文与有效文本逐来源保存，未改caption、剔除样本或新增模型前向。后续全来源评价也应披露这项输入范围。

## 核验与自动收尾

6项CPU测试通过：head-only与逐epoch曝光、共享随机计划、训练准入／来源隔离、固定验证来源、两臂固定零bias及优化器排除、相同初始化与同信号差分／缺失门控。

[首批独立数值审计](../../../outputs/itm_rework/protocol/publication_head_reference_first_checkpoint_audit_20261014_v1/audit.json)核对3个公开检查点、20个唯一生成数组及868个控制／质量标量，Matching用相同官方CPU评测器重算，最大差异0。两臂已保存训练日志中的噪声SHA逐实例一致。训练队列状态会继续变化，[不可变审计时快照](../../../outputs/itm_rework/protocol/publication_head_reference_first_checkpoint_audit_20261014_v1/delivery_record.json)保留审计时指纹。

[首批真实Chromium检查](../../../outputs/itm_rework/analysis/publication-head-training-browser-20261014-v1/browser_check.json)遍历初始及800updates的8页，716个完整帧、2148个面板帧；播放、末帧、同步旋转、世界位移、有限数值及文本截断提示通过。头部俯视方向误差6.94×10⁻¹⁸，骨架与轨迹小图分区，局域网HTTP200，控制台异常0；没有新增人工语义审阅。

[新增检查点浏览器复核](../../../outputs/itm_rework/analysis/publication-head-training-browser-20261014-v2/browser_check.json)已扩展到初始／800／1600／2400updates，共16页、1432完整帧、5012面板帧，全部通过。

独立[完成核验进程](../../../outputs/itm_rework/analysis/publication-head-reference-20261014-v1/completion_observer.json)已启动，等待训练完成后自动复核全部33个检查点、训练日志配对噪声、冻结身份、零bias、生成与前端数组、Matching和全部指标，产生三训练种子汇总、PNG／PDF曲线及最终浏览器检查。该进程不训练、不采样、不修改训练队列。失败会记录到前端与日志，保留已完成分母，不默默重试。

训练完成产物预定在`outputs/itm_rework/protocol/publication_head_reference_training_evaluation_20261014_v1/`，目录出现前不声称完成；最终汇总会自动接入同一前端。队列：[状态](../../../outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1/queue_status.json)；[实时公开检查点与数值](../../../outputs/itm_rework/analysis/publication-head-reference-20261014-v1/live.json)。
