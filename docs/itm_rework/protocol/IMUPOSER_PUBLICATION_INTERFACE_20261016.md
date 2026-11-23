# 官方IMUPoser的1280／157接口准入

本记录是直接基线训练期间完成的CPU接口核验，没有训练IMUPoser、生成新数据或填充论文成绩。先前[接口补充](../HEAD_IMUPOSER_INTERFACE_ADDENDUM_20261010.md)保留原样。

## 已核验

使用本机官方RNN、6D转换与SMPL FK源码，对全部1437来源、160169帧执行canonical目标的6D往返和源体形的根相对FK核验。最大旋转元素误差5.52e-7，最大根相对关节误差1.06e-6米；没有提供GT根平移。输入为head世界线性加速度／30与原始全局朝向矩阵，12维；不能重复使用本项目IMU z-score。`canonical_local_rotation`已经包含原坐标基变换及Q对root的左乘。

直接导入官方`models/LSTMs/RNN.py`的`RNN(12,144,512)`，双样本变长前向返回(2,7,144)、长度[7,5]。精确参数10,656,400。官方网络只有输入dropout0.2，LSTM层间dropout为0；当前本项目`flexible_imu_poser.py`默认开启LSTM层间dropout，不能直接把它当成未经改动的官方网络。

## 正式适配仍需完成

1. 冻结独立官方源码快照与新实验身份，直接使用官方RNN，不修改外部工作区。
2. 完整20Hz片段、明确head12维选择、来源隔离、变长mask损失和统一更新预算；声明相对原25Hz／官方数据加载器的适配。
3. 使用24关节6D监督与官方姿态／FK关节损失；明确源体形／人体测量条件，不能把GT形状核验等同于真实设备定标。
4. 模型不输出平移。主表只报告其支持的根相对姿态／局部控制／旋转量；世界误差、根轨迹及需要GT根完成的标准全身FID不伪造。任何独立根估计器属于新扩展。
5. 训练、全部来源评价、前端定性和数值核验仍待执行。

[完整审计](../../../outputs/itm_rework/protocol/publication_imuposer_interface_20261016_v1/audit.json)绑定官方文件、SMPL资产、原dataset及逐来源误差；[核验脚本](../../../scripts/audit_imuposer_publication_interface.py)有420秒CPU预算，实际约4秒。此核验不认证生成动作的传感器安装点恢复链路。
