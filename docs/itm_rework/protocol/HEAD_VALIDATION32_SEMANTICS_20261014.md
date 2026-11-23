# 同32head来源的共同语义与生成质量评价

2026-10-14。完成GT参考与四方法的共同开发评价，复用全部128条已有动作，不新增训练或动作采样。当前权重仍为参照差分U100，未采用绝对编码候选。

## 结果与含义

Matching越低越好，R-precision越高越好；FID在本32来源上仅作开发诊断；Diversity应结合GT理解。四方法与原控制主表使用完全相同32个head来源、实际caption和真实长度，单训练状态、K=1。

| 方法 | Matching ↓ | R@1 ↑ | R@2 ↑ | R@3 ↑ | FID（开发）↓ | Diversity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GT参考 | 2.980844 | 0.531250 | 0.687500 | 0.812500 | -0.000033 | 9.366314 |
| MDM Text-only | 3.289291 | 0.375000 | 0.687500 | 0.812500 | 2.116496 | 9.843902 |
| 当前U100 | 3.481824 | 0.406250 | 0.656250 | 0.781250 | 1.868805 | 8.761566 |
| 简单Text＋IMU100 | 4.929580 | 0.125000 | 0.468750 | 0.562500 | 6.549885 | 7.067053 |
| 简单IMU-only100 | 7.184926 | 0.187500 | 0.187500 | 0.281250 | 13.872434 | 7.969491 |

原U相对MDM：Matching Score＋5.85%，15／32来源的配对距离更低；R@1＋3.125个百分点，即多1／32个查询成功，R@2与R@3各−3.125个百分点；FID−11.70%，Diversity−10.99%。检索和文本匹配没有一致收益，不能称为语义全面改善或显著保持。

原U的Matching与FID数值均好于两个简单回归基线，但它使用MDM／CLIP外部预训练先验；该差异不构成对时序编码、适配器或文本条件的单模块因果认证。简单Text＋IMU相对IMU-only改善Matching与R@2／R@3，R@1并未改善，也不能仅选一个阈值下结论。

结合[原32val控制主表](HEAD_VALIDATION32_EVALUATION_20261010.md)：原U对MDM的头部位置−19.02%、速度−10.93%，头部jerk却＋73.29%；对简单IMU-only的头部位置＋34.09%，但语义嵌入更接近对应文本。局部配对精度、文本语义、嵌入分布及平滑性必须分别报告。新的结果支持推进强基线与条件贡献，尚不支持全面优越性、脚触地或真实设备部署。

## 固定评价接口

- 使用本机官方HumanML movement／text／motion encoders和公开finest.tar，checkpoint内部epoch为28。GloVe与POS来自同一本机官方WordVectorizer，全部资产与代码SHA绑定在[新计划](head32_semantics_20261014_v2/plan.json)。
- 生成器Mean／Std先还原raw263，再转换到公开T2M包Comp_v6_KLD01的meta Mean／Std。这两组统计并不相同，不重复归一化，也不使用val重新拟合。
- 使用每来源实际选定的caption_index，不默认第一个caption；保留原word/POS token，按官方规则加入sos／eos、最多20个正文token并补齐22个token。32个来源中有3条文本被标准token上限截短，应注意被截掉的细粒度语义不能由此指标单独认证。
- 保留完整40–196帧原片段，在评测器空间右补数值0至196帧，长度按官方floor(T/4)传入卷积／GRU，不随机裁段、拉伸时间或删除末尾来源。此完整片段适配不是官方随机裁片的全HumanML benchmark协议。
- 输入先按文本长度排序以满足text GRU，再由官方wrapper按动作长度排序；两次排序之后恢复原motion_id顺序。R-precision的候选池就是共同32个来源，各方法完全一致。
- Diversity沿用官方30对随机抽样，种子20261014，各方法共享同一组索引；另保存全部496个无重复来源对的确定性距离均值，名称为diversity_all_pairs，不与标准Diversity混用。
- 当前K=1，条件Multimodality未计算；确定性方法与GT的该列标不适用。没有新训练种子、采样重复、正式test、严格传感器闭环或接触认证。

512维嵌入只含32个来源，所有经验协方差秩均为31。FID不用于宣称正式分布优越，结果不与完整HumanML文献表混排。GT对自身FID为−0.000033495，是矩阵平方根的数值误差，保留原值，不事后截为0。GT Matching为2.980844、R@1为0.53125，说明本开发配对可获得有效检索信号，但不是评测器对所有身体部位语义的充分验证。

## 核验、执行与失败保留

新增4项CPU测试覆盖标准化转换、完整长度与补零、双排序ID还原、caption token规则和错配检索；全部通过。正式评测采用严格FP32，禁用matmul／cuDNN TF32，固定cuDNN配置；GT两条单例与完整批次的最大文本差异2.98×10⁻⁷、动作差异3.58×10⁻⁷，未改变2×10⁻⁵核验容差。四方法及GT的检索计数均与独立直接距离计算一致。

首轮v1在GT单例／批量一致性处按首故障停止：文本差异约3.53×10⁻⁵，161个评测实例，无指标发布。保留[失败状态](../../../outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v1/queue_status.json)、代码快照及[排查记录](head32_semantics_20261014_v1/numeric_failure_resolution.json)。有界CPU诊断在34个评测实例上通过同容差，发现旧GPU批次相对CPU的文本／动作偏差最高约1.04×10⁻⁴／2.17×10⁻⁴，默认cuDNN TF32开启。新v2明确固定精度后完整重算，不拼接失败输出，不更换数据、权重或容差。

[完成队列](../../../outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2/queue_status.json)在物理cuda:1执行，3次free≥4096MiB预检、UUID独占项目锁、600秒墙钟与8GiB allocator上限；7次coembedding批次、162个评测实例全部完成，墙钟7.304秒，峰值236.149MiB。没有干预其他进程，没有初始化MDM／CLIP生成器或重新解码全部运动指标。

数据源：[聚合表](../../../outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2/artifacts/aggregates.json)、[逐来源行](../../../outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2/artifacts/rows.json)、[范围与GT核验](../../../outputs/itm_rework/protocol/head32_semantics_authorized_20261014_v2/artifacts/summary.json)。各方法的ID绑定嵌入NPZ同目录保留，支持CPU复核指标，不需要重复模型前向。

[独立验收记录](head32_semantics_20261014_v2/audit.json)使用保存的嵌入在CPU复算检索、Matching与多样性，并以32维交叉矩阵的奇异值独立核验FID；同时检查来源身份、输入指纹、论文表格、引用、链接及七页PDF。复核入口为[审核脚本](../../../scripts/audit_head_semantics.py)，不调用模型前向。

## 下一项交付

准备1280train、最多160val的新同源配对数据，保留已有归属与缓存，并完成文本审阅状态登记。按[统一协议](../DISCUSSION_RESPONSE_AND_PROTOCOL_20261012.md)冻结head-only绝对编码／参照差分同预算重训；正式test在模型与指标冻结后使用。当前32val语义结果作为开发证据独立保留，不提升为正式test或扩展数据成绩。
