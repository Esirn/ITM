# WT901WiFi记录分析

全部分析代码、公式、结果和交互播放器见 [Notebook](../wit_20261106_analysis.ipynb)。

- [离线播放器](player.html)：默认录制52–53分钟，可拖动、逐帧、点曲线定位。局域网入口：http://10.21.22.119:8003/player.html
- `analysis.json`：解析、时间、标定与积分诊断结果。
- `numeric_checks.json`：数值检查与原文件不变检查。
- `csv_alignment.csv`：逐字段错拍核验；主分析使用完整BIN帧。
- `decoded_imu.npz`：原始精度解析及派生信号；派生线性加速度不等于已完成完整标定。
- `itm_interface_preview_only.npz`：仅示意六槽位接口，不可冒充头部真实推理数据。
- `check_player.cjs` / `browser_check_v2/`：真实浏览器检查代码、通过收据及截图；首次检查器故障保留在`browser_check/`。

实际文件2Hz；姿态SLERP为显示插值。积分位置不是可靠真实轨迹。原始记录目录保持不变。
