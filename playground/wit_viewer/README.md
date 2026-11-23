# WIT录制选择与回放

入口：<http://10.21.22.119:8003/>。旧`/player.html`入口同样打开选择器；`/173826710/player.html`定位上一份记录；`/legacy/`保留历史独立文件。

- 自动扫描`playground/data_wit/`中的时间戳目录，默认选择最新可读记录。新增目录后点击“刷新目录”，不需要修改前端清单。
- 当前以每目录的`data_0.bin`为主，CSV及`info.txt`用于对照和采集说明。读取完整BIN帧，核验WIT整数毫秒；按设备时间匹配CSV，分别检查字段相移，不假设两个文件从同一行开始。
- 显示各记录自己的时间轴、采样率、静置基准、姿态、信号、CSV虚线与位置诊断。缺少CSV支持的时刻留空；有采样间断时不跨缺口积分。
- 所有文件读取保持原始记录不变。位置为已声明假设下的估计，不强制末位置回到起点。未知新目录默认采用开始短段作静置假设，界面会登记该假设，需核验。
- 新记录分析Notebook：[wit_20261106_181211_analysis.ipynb](../wit_20261106_181211_analysis.ipynb)。解析/估计与播放器模板已内嵌，可离线回看当前记录。

从仓库根目录启动：

```bash
/home/a200/miniconda3/envs/itm/bin/python playground/wit_viewer/server.py --bind 0.0.0.0 --port 8003
```

离线导出分析（输出到本目录`results/`，不改原始文件）：

```bash
/home/a200/miniconda3/envs/itm/bin/python playground/wit_viewer/export_analysis.py all
```

验证：`test_core.py`共7项测试通过；`checks/production_browser/browser_check.json`记录三份录制的真实浏览器切换、刷新、快速选择、逐帧、播放、CSV留空及16个姿态矩阵检查。截图在同目录。

`core.py`负责只读解析、时间匹配和估计；`server.py`提供目录API；`index.html`为录制选择界面；`player_template.html`为共享播放器。HTTP读取使用有界内存缓存，文件修改后刷新会重新读取。API本身不导出或写入原始数据。
