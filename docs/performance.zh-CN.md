# 性能

[English](performance.md) | 简体中文

下表列出 `benchmarks/performance.py` 采用生产环境的机器人请求格式（每条请求含三路相机图像）测得的单加速器结果。单请求 P50 和并发指标来自各自的测试。

<table>
  <thead>
    <tr>
      <th scope="col" rowspan="2">模型</th>
      <th scope="col" rowspan="2">精度与阶段</th>
      <th scope="col" rowspan="2">加速器</th>
      <th scope="col">单请求时延</th>
      <th scope="col" colspan="3">闭环并发服务</th>
    </tr>
    <tr>
      <th scope="col">P50</th>
      <th scope="col">容量（台）</th>
      <th scope="col">容量点服务端 P50 / P95</th>
      <th scope="col">峰值吞吐</th>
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
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>视觉和预填充 MXFP8</td>
      <td>RTX 5090</td>
      <td>15.1 ms</td>
      <td>25</td>
      <td>67 / 88 ms</td>
      <td>141.0 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>昇腾 950DT</td>
      <td>23.7 ms</td>
      <td>15</td>
      <td>123 / 146 ms</td>
      <td>82.8 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>视觉和预填充 MXFP8（1×128）</td>
      <td>昇腾 950DT</td>
      <td>22.4 ms</td>
      <td>16</td>
      <td>106 / 129 ms</td>
      <td>91.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>HiFloat8 Final（全线性阶段 + Cube 注意力，静态）</td>
      <td>昇腾 950DT</td>
      <td>18.9 ms</td>
      <td>20</td>
      <td>105 / 129 ms</td>
      <td>111.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>BF16</td>
      <td>昇腾 950DT</td>
      <td>45.0 ms</td>
      <td>6</td>
      <td>170 / 176 ms</td>
      <td>34.4 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>视觉和预填充 MXFP8（1×128）</td>
      <td>昇腾 950DT</td>
      <td>55.0 ms</td>
      <td>4</td>
      <td>165 / 172 ms</td>
      <td>25.1 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>HiFloat8 Final（全线性阶段，静态）</td>
      <td>昇腾 950DT</td>
      <td>29.6 ms</td>
      <td>10</td>
      <td>137 / 153 ms</td>
      <td>59.2 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Jetson AGX Thor</td>
      <td>TBD</td>
      <td colspan="3">TBD</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>视觉和预填充 NVFP4</td>
      <td>RTX 5090</td>
      <td>TBD</td>
      <td colspan="3">TBD</td>
    </tr>
  </tbody>
</table>

容量和服务端 P50 / P95 对应同一个并发档位。峰值吞吐取所有实测并发档位和轮次中的最高稳态请求完成速率。

## 测试口径

- **单请求 P50** 是进程内从传输格式请求到响应的时延中位数，包括图像解码与缩放、模型推理和输出处理。
- **单卡机器人数**、**容量点服务端 P50 / P95** 和**峰值吞吐**来自闭环并发压测。容量判定和汇总方式见[基准测试口径](benchmark.zh-CN.md#性能表)。

## RTX 5090

两项单请求 P50 均测于 2026 年 11 月 21 日。测试独占一张 RTX 5090，使用 SM120 算子版本 `4a62de1`、PyTorch 2.10.0+cu130 和 FlashAttention 2.8.3.post1。相机图像在 GPU 上解码并缩放。单请求输入集包含 216 条录制请求，每条请求有三路 JPEG 图像。

BF16 并发数据来自 11 月 13 日的测试，使用 SM120 算子版本 `7336b0d`。MXFP8 并发数据来自 11 月 17 日的测试，使用版本 `f4cdb84`。两组测试均使用带实时分块的合成机器人观测。[MXFP8 预设](models/wall_oss_1_0_nano_design.zh-CN.md#mxfp8)量化视觉和预填充阶段的部分线性层，动作阶段保留 BF16。

## 昇腾 950DT

数据基于昇腾 950DT（`ascend950dt9582`，CANN 9.3.0、PyTorch 2.10.0、TorchNPU 与 `xinfer_kernels_ascend.so`）使用 [examples/ascend/](../examples/ascend/) 配方以及静态校准 HiFloat8 checkpoint（`tools/quantize_hifloat8.py`，`HiFloat8 Final`：渐缩动态范围均衡 Output-MSE 激活缩放 + 门控代数 SwiGLU 通道平衡）测得。表中单请求 P50 采用 NPU DVPP 图像解码与缩放（`image_preprocess_device="gpu"`），WALL-OSS-1.0-Nano 覆盖全部 216 条录制请求（在 `benchmarks/performance.py` 默认 50 次子集上，HiFloat8 Final 为 `18.6 ms`、MXFP8 为 `19.8 ms`、BF16 为 `21.2 ms`），WALL-OSS-0.5 在 `flow` + `rtc` 上测 50 次（`H=16, M_vit=2112, P=768`）。使用 CPU 图像预处理（`image_preprocess_device="cpu"`）时，WALL-OSS-1.0-Nano 单请求 P50 为 38.9 ms（BF16）、37.4 ms（MXFP8）和 34.3 ms（HiFloat8 Final），WALL-OSS-0.5 为 47.1 ms（BF16）、57.2 ms（MXFP8）和 32.4 ms（HiFloat8 Final）。闭环并发压测使用 CPU 图像预处理和带 RTC 的合成观测，每档运行 8 轮、每台机器人每轮 80 次请求（剔除前 20 次）；WALL-OSS-0.5 容量列报告零欠载线性服务容量（HiFloat8 Final 至 12 台机器人仍零欠载，11 台处达峰值 59.2 req/s）。构建、配方与 `msprof` 剖析细节见[昇腾指南](ascend950dt.zh-CN.md)、[HiFloat8 指南](hifloat8.zh-CN.md)和[昇腾 950DT HiFloat8 技术报告](reports/ascend_950dt_hifloat8_vla_report.zh-CN.md)。
