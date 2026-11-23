# 官方IMUPoser正式结果与MotionLab成对验证

2026-10-17。IMUPoser三种子正式训练、471条最终预测及交付核验均已完成。本轮接续现代基座的Text-only／Text＋IMU，论文暂缓，不自动更换活动方法。

## IMUPoser已完成的共同基线

正式训练1236.48秒，即20分36秒；包括独立核验及两次交付的整个管线1299.40秒。三训练种子各8000更新、128000次head实例，最终471条确定性输出，132条过程预览。9045项标量重放、独立平均体形FK最大差1.32e−6米、6D恢复最大差3.91e−6及321个浏览器视图均通过，没有补GT根平移。

| 方法（相同157val） | 头部相对位置cm↓ | 相对速度m/s↓ | 全身相对MPJPE cm↓ | 头部相对jerk m/s³ |
| --- | ---: | ---: | ---: | ---: |
| MDM仅文本 | 19.363 | 0.439557 | 18.291 | 40.811511 |
| 原轻量绝对编码 | 13.493 | 0.296272 | 14.902 | 57.690244 |
| 完整ControlNet式支路 | 13.735 | 0.291145 | 14.487 | 44.396913 |
| 冻结复制层候选 | 13.182 | 0.278169 | 14.111 | 43.465232 |
| 直接文本＋IMU | 9.431 | 0.286684 | 10.748 | 107.032032 |
| 直接仅IMU | 8.908 | 0.323350 | 10.594 | 138.586359 |
| 官方IMUPoser架构head适配 | 7.468 | 0.223227 | 9.370 | 32.650183 |

IMUPoser训练种子标准差分别为头部相对位置0.086厘米、速度0.003708m/s、全身相对MPJPE0.049厘米、jerk1.701541m/s³；24关节局部旋转误差12.645201±0.082006度。生成方法先平均三采样重复再汇总训练种子；确定性方法每来源／种子仅一次预测。统一来源与更新预算不等于相同有效IMU曝光、优化器、表示、损失或计算量。

这一强基线在支持的配对姿态／局部控制指标上更好，不能声称当前生成候选重建最强，或把IMUPoser简单归为更不平滑的回归方法。它不接收文本、只输出姿态，尚不能由该表判断对相容文本编辑、全身多解、行为顺序或保持阶段的能力。本项目生成主张必须靠独立的文本／IMU贡献、生成质量与行为审阅支持，不能用“文本仅基座被改善”代替强基线对照。

体形与评价边界见[适配协议](FROZEN_CONDITION_RESULTS_AND_IMUPOSER_20261017.md)：平均男性SMPL用于训练和主解码，来源体形与GT平移不提供给模型／主解码器；GT仍为已交付来源体形。世界头部、根轨迹、全身世界误差、接触／地面、Matching与全身FID明确不适用，没有通过固定GT根补全后填分。根相对页面将所有方法逐帧减去骨盆XYZ，不能用于判断蹲起的根高度或世界漂移。

三个种子后期train损失继续降至约0.0069，val在约0.029–0.031附近波动，最终略高于各自最低点。仍保留固定8000更新权重，没有为基线另选最好val；100epoch不被宣称最优。参数10,656,400，峰值分配显存约527MiB；参数／表示差异不是一个结构因素的消融。

[前端完整157来源／训练曲线](http://10.21.22.119:8001/static/imuposer-review.html)、[数值交付](../../../outputs/itm_rework/protocol/publication_imuposer_formal_delivery_20261017_v2/numeric_delivery.json)、[完成管线](../../../outputs/itm_rework/analysis/publication-imuposer-pipeline-20261017-v2/status.json)与[逐来源CSV](../../../outputs/itm_rework/analysis/publication-imuposer-formal-20261017-v2/per_source.csv)保留全部结果。优先看同一预注册四例及全部种子，不按新分数重新挑最有利案例。浏览器通过不冒充动作语义认证。

## MotionLab：配套版本与新实验身份

实际配套资源来自`/home/a200/mount/a40/relatedworks/MotionLab`：原始release代码提交`98cc88c8e31e43be9f94c2d1edf4c21e4715c683`，官方MotionFlow权重SHA为`4137a5d1b488329f603aff89bb677336ab4092d578b15c007a1ea7acfb23657f`。较新的`/home/a200/0relatedworks/MotionLab`是另一提交8b2f7b，不混用。通过只读HEAD／ref及199个源码、配置、统计文件的私有复制快照固定实际代码，没有修改外部工作区；大权重只读绑定，不复制整个历史数据集。

MotionLab自己的官方加载器会保留外部HuggingFace CLIP权重，忽略checkpoint中的CLIP条目；本轮绑定外部CLIP权重、配置及tokenizer身份，沿用该规则。v1核验因误把其覆盖接口当作通用`load_state_dict(strict=True)`，在加载阶段失败，训练与采样均为0；[失败队列](../../../outputs/itm_rework/analysis/publication-motionlab-pipeline-20261017-v1/status.json)、权重、原代码及协议保留。v2使用官方加载调用，并额外用普通PyTorch接口严格核对全部927个denoiser权重张量及相等性，已通过；1437来源的归一化／坐标恢复最大差9.54e−7米。

v2在读取已生成的压缩CLIP缓存时，对每个来源重复解压整个特征数组，尚未进入训练或采样。定位后仅向已核实的本轮worker发送SIGINT，父队列记录首故障停止；[停止原因和原状态](../../../outputs/itm_rework/analysis/publication-motionlab-pipeline-20261017-v2/controlled_stop.json)、失败代码及计划SHA `d48ed957eb1459501fc8f7e65a773f6dbb4fe8f8ffa5a9a2865aae071473a170`保留。新v3将每个压缩数组一次读入再切片；全1437来源实测加载1.49秒，切片值保持相等，读取次数回归检查通过。只复用绑定过的原生CLIP编码缓存与截断审计，不复用训练权重；严格加载器、模型数学、损失、初始化和随机计划继续沿用。

本轮是全新的1280train／157val实验。历史MotionLab适配器、旧7009来源、旧test样例与成绩均不混入新主表。复用现有配对数组、train-only IMU统计及原train／val归属；不重建数据，不裁剪或拉伸真实时间轴，不把来源隔离称为跨受试者或预训练未见。

## 成对方法和最低证据

- 冻结MotionFlow及其CLIP，使用绝对IMU时序编码：六槽12维、有序mask和真实秒数，2层512维时序编码器，接零初始化512维输出映射；bias固定零。输出为原生512维控制特征，绕过为66维关节轨迹训练的入口投影，不解释为GT轨迹。
- 使用原生flow-matching速度MSE，没有头部位置／速度、排序或对比辅助损失。16个真实长度片段梯度累积为一次更新，每片段等权；AdamW5e−5、weight decay0.01、clip1。IMU／文本各10%关闭计划、来源顺序和IMU编码初值沿用已冻结身份。
- flow训练时间步按新模型地址固定在0至1000，验证仍固定t100／400／700／900和噪声。跨MDM／MotionLab不声称同噪声空间。MotionLab原生动作归一化作为冻结预训练资产使用，不用val拟合；当前1437来源的原始263维与新基座恢复链路需先通过数值核验。
- 两方法在同一MotionLab内使用相同来源、长度、噪声地址与文本CFG5.75；Text＋IMU的IMU／交互系数均为1。原生201点Euler调度跳过0步，实际200次denoiser调用，不把MDM的1000DDPM硬套到flow模型。
- 缺失IMU走原生uncond／text指令且不输入hint；独立比较官方文本采样API与新路径，并验证缺失NaN控制不影响输出。有效零加速度／静态朝向仍有效。有效零控制token的hint任务指令不保证等于原生Text-only，不混淆“缺失”与“有效静态”。
- MotionLab使用自己的77-token CLIP与任务指令，不是MDM的22-token文本接口。两基座比较同时含先验、预训练数据、tokenizer、采样器及控制接口差异，不能据此做单因素结构归因。

## 队列与定性／定量交付

[v3独立核验计划](publication_motionlab_probe_20261017_v3/plan.json)先运行64更新、1024次head实例，两个固定1140实例验证点、四个预注册来源的生成对照和原生文本／缺失控制核验。有效分母和失败完整保留，不据四例计算总体FID或R-precision；[核验前端](http://10.21.22.119:8001/static/motionlab-v3-review.html?stage=probe)展示动作、头部世界轨迹、加速度、控制／质量数值及验证曲线。

通过数值／浏览器核验后，自动从原初始化执行三种子各8000更新，0／800／……／8000固定验证和四来源预览；原生文本预览复用已绑定输出，不冒充独立样本。最终全部157来源×三采样重复，新增Text-only471条与Text＋IMU1413条，共1884条；文本基座不虚增训练种子。完整组使用共同全身评测器上的Matching、32候选R-precision、FID、Diversity，并保留局部／全身配对诊断、jerk、接触覆盖率、足速及地面代理的有效分母；不以最佳样本代替平均值。

[正式前端](http://10.21.22.119:8001/static/motionlab-v3-review.html)在核验期间显示等待，正式开始后按检查点发布，最终开放全部来源、训练种子和采样重复。只有全部来源输出后才计算完整群体指标；过程预览的Matching由完成CPU分析补充。接触不足时不将零足速当作好成绩，跳跃不按悬空判失败；物理传感器安装点恢复仍未认证。

物理cuda:1优先，核验上限30分钟、显存12GiB；正式训练与最终采样合计上限12小时、每种子4小时；整个含核验／分析管线上限14小时。首故障停止，不自动重试，不干预其他任务。实际耗时需由本版本核验测得，安全上限不是耗时承诺。活动方法登记、静态参照候选、论文及历史失败保持原样；后续相容文本编辑、Multimodality、关键结构消融、正式test与真实设备仍待补齐。

### v3启动核验（正式结果前）

v3核验计划SHA为`366bc256cd64a4bc69713dad9438edde2c825a0f193610aa35946f37ceb73afe`。原生文本API与新路径最大特征差4.2915e−6，通过1e−4事先阈值；缺失NaN控制与原生文本路径逐值完全相同。全1437来源的CLIP最长67token、无77token截断，不以MDM文本接口替代。四个GPU函数（tokens／loss_for／validate／predict）在仅替换实验身份后AST一致；[准备核验](../../../outputs/itm_rework/protocol/publication_motionlab_startup_20261017_v3/preparation_check.json)同时确认9个历史材料和10个论文文件SHA未变。

核验worker实际205.96秒，64更新／1024次head实例、两点2280次固定验证，16条发布记录中4条为复用文本预览。496项标量重放、8个三方浏览器视图及冻结基座哈希均通过。固定val flow MSE为0.149578→0.143280，train为0.148702→0.143471；[四来源逐项定量报告](../../../outputs/itm_rework/protocol/publication_motionlab_startup_20261017_v3/probe_review.md)与[含Matching的逐来源CSV](../../../outputs/itm_rework/protocol/publication_motionlab_startup_20261017_v3/probe_metrics_with_matching.csv)保留混合结果。例如002137的头部相对位置／Matching与012696的速度仍差于原生文本，不以几例提前宣称控制有效或生成更好。0更新有hint任务指令差别，也不归为IMU学习收益。

[正式计划](publication_motionlab_formal_20261017_v3/plan.json)SHA为`ca2b2ab9e69794015884ebf2ac3c5bf913362ca138fe110a36d62356ceaeda55`，已在物理cuda:1接续。三种子初始IMU编码器与对应历史原初始化逐值相同，输出映射均为零，参数6,870,016；[独立准备检查](../../../outputs/itm_rework/protocol/publication_motionlab_startup_20261017_v3/formal_preparation_check.json)确认未延续probe64权重。核验测得训练约0.778秒／更新、文本约3.58秒／例、IMU约5.07秒／例，结合验证与预览，当前预计8～9小时；资源竞争和长度差异可影响实际时间，正式队列仍受12小时／每种子4小时上限约束。正式总体指标尚未产生，完成核验自动发布。

[正式启动交付](../../../outputs/itm_rework/protocol/publication_motionlab_startup_20261017_v3/formal_startup_check.json)已通过：首种子25更新／400次head实例，正式0更新权重与原初始化逐值相等、8条初始动作与probe0一致、基座哈希一致；四个正式前端三方视图、播放与LAN访问通过。此收据只证明启动状态，不代表8000更新或全量评价已完成。父管线[当前状态](../../../outputs/itm_rework/analysis/publication-motionlab-pipeline-20261017-v3/status.json)记录各阶段及首故障停止结果。
