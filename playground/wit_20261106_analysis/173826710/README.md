# 校准后WT901WiFi记录：20261106T173826710

- 全部代码与分析：[Notebook](../../wit_20261106_173826_analysis.ipynb)
- [全程播放器](player.html)：http://10.21.22.119:8003/173826710/player.html
- 314帧、31.3秒、实际10Hz；默认全程，CSV原行可叠加虚线。
- `analysis.json` / `csv_alignment.csv`：数值与逐字段错拍分析。
- `csv_aligned_physical_fields.csv`：明确规则离线修正的313行，末尾字段不填造。
- `decoded_imu.npz`：BIN精确解码、CSV原始物理量及派生量。
- `numeric_checks.json`、`browser_check_v2/`、`notebook_embed_check/`：数值及浏览器通过收据。
- 位置为显式静置/终速度假设下的估计，不是独立真值。原始记录保持不变。
