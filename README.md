# EV1 睡眠监测上位机

燃元科技 EV1 睡眠监测设备的上位机软件。采集 EEG 4 通道 + fNIRS 10 通道（760/850 nm 双波长）数据，
实时显示、记录，并导出为 CSV / EDF / BDF / SNIRF / XDF。

波形区顶部可切换“14 通道分图”和“多通道叠加”。叠加页将 EEG 绘在左侧 μV 轴、
fNIRS 与 EEG 共用时间轴；标定浓度数据使用右侧 mM 轴，当前固件的 01/02
帧使用原始 ADC 码轴。下方通道勾选框控制两页的可见曲线。
叠加页纵轴默认固定，点“Zoom · 适配当前波形”可按当前时间窗的可见通道调整一次比例，
之后仍保持固定；“恢复默认比例”回到 EEG ±100 μV、fNIRS ±0.5 mM。

### 共参考 SRB1 和 RLD（2026-12-16）

在底部连接区选择二进制串口或 EEG UDP，并选择 04 分组变长帧。默认不勾选「开启共参考 SRB1」，勾选「开启 RLD」。点「保存参数」可跨重启记住两个选项，保存位置为 `%LOCALAPPDATA%/RanYuan/EV1/eeg_input.json`。采集期间请先断开，再更改模式并重连。

连接时上位机读取 STATUS，确认固件支持后依次发送 EEG REF ON/OFF 和 EEG RLD ON/OFF，并核对回执。符合快速开流配置时使用 RUN UART/UDP；其他配置沿用分步开流，串口模式继续设置并回读 F5 增益与通道掩码。未报告 REF/RLD 支持的旧固件只允许默认组合走兼容流程。请确认固件版本及 SRB1 接线。旧版固定帧、文本串口和模拟数据不应用这两个选项。

### 实时显示与连接（v04perf）

主窗口每 32 ms 请求一次波形更新。上方 Hz 表示设备采样率。悬停右下角丢包率和电量，可查看近两秒波形更新频率、待显示批次和单次最多处理帧数。分图模式只更新当前页，长窗口按横向像素保留峰谷及其时间。显示抽稀不影响原始记录。

在“二进制串口”选择 04 帧和 3000000 波特率。新固件的快速开流配置为四通道 EEG、1000 Hz、增益 24、四板 SEQ、四组 LED 码均为 25/25。上位机先发 `STATUS`，待机时跳过停流，已有采集时先等 `OK STOP IDLE`。之后查 `DEVICE UID`，仅在编号不匹配时设置 ID，校时后发送 `RUN UART`，等 `FRAME=04 SYNC=OK` 确认。断开时发送 `STOP` 并等待待机确认。

旧固件明确返回未知命令、选择旧帧格式或参数不符时使用原有分步流程。新固件 RUN 报错或超时会提示原因，避免重复启动。

默认“04 分组变长（兼容 100B）”接收四板 `SEQ/PAR` 的 `04` 帧，也接收启动期间的
`01/02/03` 固定 100 字节帧；旧固件可选择“01/02/03 固定 100B”。
连接后更改选择，再点连接按钮会按新格式重连。
若连接时固件仍在逐板进行点灯自检，上位机识别启动日志，等待 `CMD READY` 后重发首条命令；
自检期间的 `LED_VISUAL` 日志不是 `EEG OUTPUT UART` 的确认回包。
上位机根据 STM32 UID 自动分配 1～8 号，记录在本地
`config/device_ids.json`（打包版保存在 `%LOCALAPPDATA%/RanYuan/EV1/device_ids.json`）；
断线重连和重启后，同一 UID 继续使用原编号。
第九个不同 UID 会报“槽号已满”，不会重复占用已有编号。需要重新规划编号时，
先断开设备，再编辑或删除该映射文件。本流程解决固件帧的设备身份；当前界面
仍按单条所选链路连接，不代表已经支持八条链路同时显示。
配置文件不再预设旧机器的 COM 编号。启动后点“刷新端口”，选择实际的控制串口；
只有明确通过 `--com=COMx` 或配置文件指定端口时才会在启动阶段自动连接。
快速开流检测到充电锁时会提示停充，不会自动解锁。旧版分步开流仍使用原先的停充确认逻辑。

选择“EEG UDP (ESP8285)”时仍需指定控制串口。新固件在校时后用 `RUN UDP` 准备 SoftAP。等到 `WAIT HELLO/START` 后进行网络握手。电脑需接入设备热点，填写 ESP IP 与端口（默认 5000）。收到十个测试包后发送 `START`。断开时网络 STOP 只停发包，上位机还会经控制串口发送 `STOP` 确认待机。旧版保留 `EEG OUTPUT UDP` 流程。无线实机表现待现场验证。

旧固件的 100 字节帧支持 fNIRS 版本 `01`（CH1～CH6 单板暗场）和
`02`（十个 S-D 光学槽）；四板新固件 `04` 帧按组附带光学数据，上位机凑齐十槽后
交给现有光学显示与导出入口。两种格式的四路 EEG 均逐帧解析。界面 fNIRS 两档切换为
“原始码·波长1/2”，只在帧标志 bit0 表示新采样时更新读数；其余 EEG 帧保持最近
一次 fNIRS 值。有效槽位按本帧真实字段判定：760/850 两项都有限且非 0 才算有采样，
不按版本写死哪几路有效；2026-12-03 的真实捕获里版本 `01` 只有槽 6 两项非零。
未启动座子的全零填充不画为有效通道。这些曲线是 AFE 差分 ADC 码，尚未完成
LED 波长、光强和 MBLL 标定，不能解读为 ΔHbO₂、ΔHbR 或血氧浓度。

## 运行环境
- Python 3.9（本机虚拟环境验证版本为 3.9.4）

### 源码运行
在 Windows PowerShell 中，先安装 Python 3.9，然后在工程根目录执行：

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

以后拉取代码后，如依赖清单有变化，重新执行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` 即可。

### 打包
```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean packaging/HostComputer6.spec
```
双击 `dist/HostComputer6/HostComputer6.exe` 即可打开测试界面，无需安装 Python。
分发时复制整个 `dist/HostComputer6/` 文件夹；`config/run.json` 与
`ev1/config/` 光学参数随包提供，运行生成的 `logs/` 和 `records/` 保存在 exe 旁。

### ev1/ 分层模块（25 个）

| 子目录 | 类别 | 模块 | 职责 |
|---|---|---|---|
| `ev1/protocol/` | 协议/帧/契约 | contract、device_frame、frame_slicer、core_events、commands | 数据契约、CRC 与帧解析、切帧、事件总线、命令编码 |
| `ev1/algorithm/` | 算法（纯函数） | derive、fnirs、quality、band_power、imu | 光强→OD→ΔHbO/ΔHbR（MBLL）、暗噪声与质量、频带功率、姿态解算 |
| `ev1/source/` | 数据源适配 | source、text_source | 三态数据源（sim/real/dry）、文本源解析 |
| `ev1/transport/` | 通信收发 | receivers、tx | 串口/UDP/TCP 接收、下行命令发送 |
| `ev1/sync/` | 时钟/多设备 | lsl_outlet、lsl_sync、device_manager | LSL 输出与时钟同步、多设备状态管理 |
| `ev1/storage/` | 存储导出 | exporters、xdf_writer | CSV/EDF/BDF/SNIRF/XDF 导出、XDF 真实时钟校正 |
| `ev1/ui/` | 界面 | main_window、monitor_14ch、panels、replay_panel、test_panel、verify_center | PyQt5 主窗口、14 通道波形显示与放大、回放/测试/验证面板 |



