# Astra RenderGrid

**简体中文** | [English](README.en.md)

**让已有的 Blender 场景在一台或多台机器上按帧渲染，断了能接，合片前逐帧核对。** 它解决的是调度问题：两进程究竟能不能更快？中断后哪些帧已经可用？两台机器交回来的到底是不是同一份场景、同一组参数？它不生成场景，不是新的光追引擎，也不会自动租卡。

**Blender Cycles frame dispatch for independent workstations.** The CLI handles device selection, benchmarking, offline sharding, resume, integrity checks and silent H.264 assembly. No cloud account, Python dependencies or NVIDIA SDK distribution.

## 从一帧开始

需要 Python 3.10+。渲染还需要带 Cycles 的 Blender（目标版本 4.5 LTS）；最后编码和回读核验需要带 `libx264` 的 FFmpeg，以及配套的 `ffprobe`。源码目录可直接执行，无需 pip 安装。以下命令假设 `blender` 和 `ffmpeg` 已在 PATH；否则为 probe、benchmark、render 传 `--blender "可执行文件路径"`，为 join 传 `--ffmpeg`。

```shell
blender --background --factory-startup --python-exit-code 1 -P examples/make_demo.py -- run/meridian.blend
python -m rendergrid probe
python -m rendergrid plan run/meridian.blend run/master.json --output run/frames --start 1 --end 12 --source-fps 24 --target-fps 24 --width 640 --height 360 --samples 16 --backend OPTIX
python -m rendergrid render run/master.json --devices 0
python -m rendergrid verify run/master.json
python -m rendergrid join run/master.json --video run/meridian.mp4
```

这会生成 12 帧、半秒长的原创黄铜浑仪转动样片。完整示例动画为 1–96 源帧，24 FPS 时 4 秒。没有相应 GPU 时，可以在**新计划**中明确选 `--backend CPU`，render 时去掉 `--devices 0`。不要把 CPU 跑通等同于 OptiX 验证。输出给 FFmpeg 的 H.264/yuv420p 一般要求偶数宽高。

## 双进程不是越多越好

```shell
python -m rendergrid benchmark run/master.json --devices 0 --concurrencies 1,2 --frames 6
```

它从同一时间线抽取相同帧，各配置从空目录开始，比较**墙钟时间 ÷ 成功完成帧数**，而不是比较显存占满程度。后一种配置快才用 `--workers-per-device 2`。如果是两张不同 GPU，先用 probe 看所选后端的编号，再传 `--devices 0,1`，先保持每卡一个进程。不同驱动、场景或光照设置可能改变结论。[测量怎么读](docs/benchmark.md)

## 两台机器如何交接

```shell
python -m rendergrid split run/master.json run/jobs --nodes 2
```

两台机器速度相差较大时，可加 `--weights 1,2`：按预计吞吐给第二台更多帧。填实测 FPS 的相对值，不要填显存大小或耗时（秒/帧须先取倒数）。例如三节点测得相对速度 1:2:4，可用 `--nodes 3 --weights 1,2,4`。静态分片不保证同时跑完。

将同一份**已打包外部资源**的 .blend、相同版本的 RenderGrid 和各自的 node JSON 放到两个节点。节点 B 的示例：

```shell
python -m rendergrid render node-002.json --scene ./meridian.blend --output ./node-b-frames --devices 0
```

节点 A 执行 node-001.json 到自己的目录。把两份帧目录（PNG **和** JSON 回执）交回主机；不要只拷图片。只在主机合片：

```shell
python -m rendergrid join run/master.json returned/node-a-frames returned/node-b-frames --video run/final.mp4
```

不需要共享盘、SSH 密钥、云 API 或常驻服务。任务分配是静态分片，**不是**跨机器自动传输、抢占或弹性扩容。使用不同版本的 .blend 会被拒绝；外链文件、缓存和插件没有独立指纹。建议固定 Blender、驱动和资源版本，先对照一帧，再拆任务。[运行与恢复约定](docs/operations.md)

## 目录

- `rendergrid/gpu.py`、`worker.py`：枚举设备、显式选择 Cycles 后端、在 Blender 内渲染。
- `rendergrid/scheduler.py`、`ledger.py`：时间采样、任务分配、吞吐对照、完整性检查和收片。
- `examples/make_demo.py`：全程序化浑仪；不需要模型包、HDRI、字体或网络。
- `skills/astra-rendergrid/SKILL.md`：给 Codex 等支持 Skills 的助手使用的操作说明，不影响 CLI。
- `tests/` 与 `examples/offline_smoke.py`：无 GPU 的回归测试及真实命令行入口测试。

```shell
python -m unittest discover -s tests -p "test_*.py" -v
python examples/offline_smoke.py
```

`probe` 成功只说明 Blender 枚举已运行，不能证明某台机器已用 RT Core 渲染。这个独立发行版不附硬件性能保证；硬件验收请运行上面的 demo 和 benchmark，保留帧记录与软件版本。Python 打包入口为 `astra-rendergrid`；安装后它和 `python -m rendergrid` 等价。

独立包已做真实 CPU 端到端测试：Linux + Blender 4.3.2，以自带浑仪渲出 3 帧，重跑跳过全部已完成帧，合成的 H.264 经 ffprobe 回读为 128×72、24 FPS、3 帧。未在本次发布中重新测量 RTX 硬件吞吐。

## 许可证

[MIT + No Capture（MITNC-1.1）](LICENSE)，标识为 `LicenseRef-MITNC-1.1`。这是带特定排除条款的**源码可用**协议，不是标准 MIT，也不是 OSI 定义的开源许可证；“NC”指 No Capture，并非 NonCommercial。此前按 MITNC-1.0 发布的副本仍保有原许可。具体授权、排除范围及再分发条件以 LICENSE 原文为准。Blender、Cycles、FFmpeg、NVIDIA 驱动、OptiX 及其商标属各自权利人，本仓库不分发这些组件。
