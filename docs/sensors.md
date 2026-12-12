# 固定站传感器接入

串口、MQTT 或相机的采集程序可以把每个观测包写入标准输入，或通过本机 HTTP 发送给 RedTide。采集程序负责设备校准、时钟同步和图像与读数的时间对齐。当前已验证本机接口、历史记录和合成相机输入，尚未连接现场设备。

## 最小示例

在仓库根目录运行。下面是 PowerShell 命令，示例使用合成记录和离线模型。

```powershell
$env:LLM_PROVIDER = 'mock'
$env:RETRIEVAL_MODE = 'bm25'
$packet = '{"station":"demo01","mode":"synthetic","observed_at":"2026-01-01T09:00:00+08:00","latitude":22.5,"longitude":114.0,"crs":"EPSG:4326","variable":"chlorophyll_a","value":0.003,"unit":"mg/L"}'
$packet | python scripts/sensor_gateway.py --db sessions/demo.sqlite --diagnose all
```

HTTP 模式要求网关和本机采集程序事先配置相同的环境变量 `REDTIDE_GATEWAY_TOKEN`。独立终端中启动网关，再从已定义上述 `$packet` 的终端发送数据。

```powershell
python scripts/sensor_gateway.py --port 8765 --frames data/camera --diagnose flagged
```

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/v1/observations -Headers @{Authorization="Bearer $env:REDTIDE_GATEWAY_TOKEN"} -ContentType application/json -Body $packet
```

仅监听 127.0.0.1。每个 POST 包含一个 JSON 对象，最多 16 KiB。首次写入返回 201，同一记录重发返回 200 且不重复调用模型。时间冲突、乱序或格式错误返回 422。处理按请求串行执行，正式高频采集应由独立接收队列缓冲。

## 数据约定

- `observed_at` 必填，必须带时区，存储时统一为 UTC。可选 `available_at` 表示该读数开始可用的时刻。网关仅做回顾性异常筛查，输出 `forecast_eligible=false`。
- `latitude` 和 `longitude` 采用 WGS84 十进制度。使用固定站标称坐标。同一站点更改位置或相机标定后应更换编号。
- `mode` 取 `sensor`、`historical_replay` 或 `synthetic`。按模式、站点、精确坐标和变量隔离历史数据。
- 变量包括 `chlorophyll_a`（mg/m3、ug/L、µg/L、mg/L）、`temperature`（degC 或 °C）、`dissolved_oxygen`（mg/L 或 ug/L）、`turbidity`（NTU）、`ph`（pH）。上例标准化后为 3 mg/m³。
- 可选 `frame` 为 `--frames` 根目录内的独立文件名，例如 `cam_0001.png`。仅接收已保存的 JPEG 或 PNG，不从 URL 下载。使用 `--weights` 指向兼容的 YOLO 检测权重。无权重时回退到 OpenCV，响应中的 `method` 标明实际方法。

## 证据与边界

对于每次观测，分别从此前最多 32 次观测中计算读数、视觉目标密度的滚动中位数和 MAD。至少 8 个历史样本后才评分。绝对 robust z 达 3.5 时触发示例异常。MAD 为零时将偏离中位数标作待复核，模糊图片不参与视觉评分。该规则未经过现场校准。

默认只保存观测摘要和筛查状态到 `sessions/sensors.sqlite`，相机原始文件由采集程序保管。`--diagnose flagged` 对任一信号触发的记录调用 Agent，`--diagnose all` 处理每条新记录。诊断结果和 trace ID 随请求返回，调用方需另行保存。视觉异常和审计通过都不能单独确认赤潮、物种或毒性。

运行 `python -m unittest discover -s tests -p test_sensors.py -v` 可复查接口。回放测试使用 SCCOOS 的 105 条时间和叶绿素读数，坐标为测试占位值，不据此推断实际地理位置。
