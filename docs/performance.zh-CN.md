# 性能

[English](performance.md) | 简体中文

下表列出 `benchmarks/performance.py` 采用生产环境的机器人请求格式（每条请求含三路相机图像）测得的 WALL-OSS-1.0-Nano 单加速器结果。单请求 P50 和并发指标来自各自的测试。

<table>
  <thead>
    <tr>
      <th scope="col" rowspan="2">模型</th>
      <th scope="col" rowspan="2">精度与阶段</th>
      <th scope="col" rowspan="2">加速器</th>
      <th scope="col">单请求时延</th>
      <th scope="col" colspan="3">闭环并发服务（FIFO）</th>
      <th scope="col">实时调度器</th>
    </tr>
    <tr>
      <th scope="col">P50</th>
      <th scope="col">容量（台）</th>
      <th scope="col">容量点服务端 P50 / P95</th>
      <th scope="col">峰值吞吐</th>
      <th scope="col">容量 · 服务端 P50 / P95 · 峰值吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>RTX 5090</td>
      <td>20.1 ms</td>
      <td>14</td>
      <td>85 / 107 ms</td>
      <td>81.3 req/s</td>
      <td>15 · 102 / 124 ms · 87.5 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>视觉和预填充 MXFP8</td>
      <td>RTX 5090</td>
      <td>15.1 ms</td>
      <td>25</td>
      <td>67 / 88 ms</td>
      <td>141.0 req/s</td>
      <td>28 · 116 / 146 ms · 153.2 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>昇腾 950DT</td>
      <td>20.6 ms</td>
      <td>15</td>
      <td>129 / 164 ms</td>
      <td>84.5 req/s</td>
      <td>15 · 146 / 184 ms · 81.9 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>视觉和预填充 MXFP8</td>
      <td>昇腾 950DT</td>
      <td>18.6 ms</td>
      <td>19</td>
      <td>117 / 151 ms</td>
      <td>104.5 req/s</td>
      <td>18 · 98 / 145 ms · 99.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>BF16</td>
      <td>昇腾 950DT</td>
      <td>40.0 ms</td>
      <td>5</td>
      <td>113 / 132 ms</td>
      <td>30.7 req/s</td>
      <td>5 · 117 / 130 ms · 27.5 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>视觉和预填充 MXFP8</td>
      <td>昇腾 950DT</td>
      <td>30.1 ms</td>
      <td>7</td>
      <td>95 / 111 ms</td>
      <td>42.9 req/s</td>
      <td>8 · 94 / 116 ms · 43.9 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Jetson AGX Thor</td>
      <td>TBD</td>
      <td colspan="4">TBD</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>视觉和预填充 NVFP4</td>
      <td>RTX 5090</td>
      <td>TBD</td>
      <td colspan="4">TBD</td>
    </tr>
  </tbody>
</table>

容量和服务端 P50 / P95 对应同一个并发档位。峰值吞吐取所有实测并发档位和轮次中的最高稳态请求完成速率。实时调度器列（`--scheduler realtime`）使用 [xinfer/config/realtime/](../xinfer/config/realtime/) 下已标定的 YAML 档案；同配置 FIFO 与 RTOS 的详细对比见[实时调度器指南](realtime_scheduler.zh-CN.md)（昇腾 950DT 采用 `benchmarks/rt_eval.py` 与 DVPP 图像预处理口径）。

## 测试口径

- **单请求 P50** 是进程内从传输格式请求到响应的时延中位数，包括图像解码与缩放、模型推理和输出处理。
- **单卡机器人数**、**容量点服务端 P50 / P95** 和**峰值吞吐**来自闭环并发压测。容量判定和汇总方式见[基准测试口径](benchmark.zh-CN.md#性能表)。

## RTX 5090

两项单请求 P50 均测于 2026 年 11 月 21 日。测试独占一张 RTX 5090，使用 SM120 算子版本 `4a62de1`、PyTorch 2.10.0+cu130 和 FlashAttention 2.8.3.post1。相机图像在 GPU 上解码并缩放。单请求输入集包含 216 条录制请求，每条请求有三路 JPEG 图像。

BF16 并发数据来自 11 月 13 日的测试，使用 SM120 算子版本 `7336b0d`。MXFP8 并发数据来自 11 月 17 日的测试，使用版本 `f4cdb84`。两组测试均使用带实时分块的合成机器人观测。[MXFP8 预设](models/wall_oss_1_0_nano_design.zh-CN.md#mxfp8)量化视觉和预填充阶段的部分线性层，动作阶段保留 BF16。

## 昇腾 950DT

数据基于昇腾 950DT（`ascend950dt9582`，CANN 9.2.0 运行时、PyTorch 2.10.0、TorchNPU 与 `xinfer_kernels_ascend.so`）使用 [examples/ascend/](../examples/ascend/) 配方与 [xinfer/tuned/](../xinfer/tuned/) 调优配置测得。表中单请求 P50 采用 NPU DVPP 图像解码与缩放（`image_preprocess_device="gpu"`）；使用 CPU 图像预处理时，WALL-OSS-1.0-Nano 单请求 P50 为 36.0 ms（BF16）和 33.2 ms（MXFP8），WALL-OSS-0.5 为 41.6 ms（BF16）和 31.4 ms（MXFP8）。闭环并发压测使用 CPU 图像预处理和带 RTC 的合成观测，每档运行 8 轮、每台机器人每轮 80 次请求（剔除前 20 次）。构建与设备设置见[昇腾指南](ascend950dt.zh-CN.md)。
