# WALL-OSS-1.0-Nano 验证

[English](wall_oss_1_0_nano_validation.md) | 简体中文

下文首先列出 NVIDIA GeForce RTX 5090 上的 BF16 测量结果（11 月 13 日使用本仓库测得的单请求延迟与服务容量，以及更早的分阶段耗时和对照 BF16 采样器的精度检查），随后列出[昇腾 950DT](#昇腾-950dt) 上的 BF16、MXFP8 与 HiFloat8 验证结果。见[性能总表](../performance.zh-CN.md)、[HiFloat8 指南](../hifloat8.zh-CN.md)和[模型指南](wall_oss_1_0_nano.zh-CN.md)。

## 单请求延迟与服务容量

2026 年 11 月 13 日，优化组合独占一张 RTX 5090（SM120），软件版本为 PyTorch 2.10.0+cu130、flash-attn 2.8.3.post1 和 xcompute `7336b0d`（`layout="kn"`）。

| 进程内单请求 P50 | 单卡机器人数量 | 容量处服务端 P50 | 容量处服务端 P95 | 实测最高吞吐量 |
|---|---|---|---|---|
| 22.3 ms | 14 | 85 ms | 107 ms | 81.3 请求/秒 |

单请求测试在进程内处理采集请求，每条带三路相机 JPEG，解码和缩放均在 GPU 上运行。测试先将全部 216 条请求传入 `Policy.warmup`，随后按顺序循环取样，丢弃前 5 次调用，记录接下来的 50 次。

容量测试先用两条采集请求为服务预热，再由模拟机器人向服务发送带实时分块（RTC）的桌面观测，服务在 CPU 上预处理图像。每台机器人每轮发送 80 条请求，剔除前 20 条后计算稳态延迟。共 8 轮，各机器人随机错开启动时间。14 台机器人时，各轮 P50 的中位数为 85 ms，15 台时为 170 ms。107 ms 是 14 台机器人时的 P95。饱和吞吐量取所有实测机器人数量中最高的请求完成速率。见[基准测试方法](../benchmark.zh-CN.md)。

## 各阶段及端到端延迟

各阶段数据取同一条 flow 请求重放 CUDA Graph 50 次的中位数。最后两列包含图像处理、模型推理和输出处理，每种请求模式各用一条样本，进程内预热 10 次后测量 60 次调用。

| BF16 计算组合 | 视觉 | 提示词预填充 | 动作 | 阶段合计 | Flow P50 | RTC 延迟 3 的 P50 |
|---|---:|---:|---:|---:|---:|---:|
| 优化组合，11 月 8 日 | 3.55 ms | 7.81 ms | 5.55 ms | 16.9 ms | 21.8 ms | 22.0 ms |
| 参考组合，11 月 6 日 | 5.32 ms | 28.17 ms | 25.95 ms | 59.4 ms | 76.6 ms | 77.4 ms |

优化组合使用 PyTorch 2.10.0+cu130、xcompute `0c48a46` 和 GPU 图像预处理，flow 样本的 455 个提示词 token 补齐到 464。参考组合使用 PyTorch 2.9.1+cu130、参考算子、视觉 FlashAttention 2、CPU 图像预处理和提示词实际长度。

## 与 BF16 采样器的数值对齐

这项检查以 checkpoint 的 BF16 采样器为基线，使用提示词的实际长度。72 个观测分别按 flow、RTC 延迟 3 和 RTC 延迟 6 构造请求。优化组合的每个阶段均使用基线提供的对应输入，因此该阶段的差异不受上游阶段误差的影响。

| 优化组合输出，11 月 7 日（`651195d`） | 相对 L2 差异中位数 | 最大值 |
|---|---:|---:|
| 视觉嵌入 | 0.90% | 1.14% |
| 提示词 K/V 缓存 | 1.65% | 2.27% |
| 动作，flow | 0.15% | 0.24% |
| 动作，RTC 延迟 3 | 0.25% | 1.66% |
| 动作，RTC 延迟 6 | 0.25% | 0.64% |

优化组合逐值保留了固定的 RTC 前缀。参考组合的提示词预填充在抽查的 4 条请求上，与采样器仅输入提示词时的输出逐位相同。使用采样器提供的 K/V 缓存后，参考组合的动作阶段在覆盖 flow 和 RTC 的 4 条请求上也逐位相同。端到端比较时，flow、RTC 延迟 3 和 RTC 延迟 6 各 72 条请求上，参考组合归一化动作的平均绝对差依次为 0.0016、0.0014 和 0.0010。另一次版本核对中，xcompute `7336b0d` 与 `0c48a46` 上优化组合的动作在全部 216 条请求上逐位相同。

完整 checkpoint 的测量使用另行保存的权重和采集观测。仓库提供可在本地覆盖两种计算组合的[小型 checkpoint 测试](../../tests/models/test_wall_oss_1_0_nano_tiny.py)。两种组合也都通过了基于录制机器人数据的内部精度门禁。

## 昇腾 950DT

在昇腾 950DT（`ascend950dt9582`，CANN 9.3.0、PyTorch 2.10.0、TorchNPU 与 `xinfer_kernels_ascend.so`，`H=16`）上使用 [wall_oss_1_0_nano.env](../../examples/ascend/wall_oss_1_0_nano.env)、[wall_oss_1_0_nano_mxfp8.env](../../examples/ascend/wall_oss_1_0_nano_mxfp8.env)、[wall_oss_1_0_nano_hifloat8.env](../../examples/ascend/wall_oss_1_0_nano_hifloat8.env)，以及静态校准 HiFloat8（`HiFloat8 Final`：渐缩余量均衡 Output-MSE 静态激活缩放、门控代数 SwiGLU 通道平衡与 `quantize_attention=True` Cube 注意力）测得。单请求 DVPP 与 CPU P50 覆盖全部 216 条录制请求（在 `benchmarks/performance.py` 50 次子集上，HiFloat8 Final 为 `18.6 ms`、MXFP8 为 `19.8 ms`、BF16 为 `21.2 ms`）。闭环容量测试采用 CPU 图像预处理，每档 8 轮、每台机器人 80 次请求（剔除前 20 次）。

| 计算组合 | 视觉 | 预填充 | 动作 | 阶段合计 | DVPP P50 | CPU P50 | 容量（台） | 服务端 P50 / P95 | 峰值吞吐 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 4.43 ms | 6.64 ms | 5.47 ms | 16.54 ms | 23.7 ms | 38.9 ms | 15 | 122.9 / 146.3 ms | 82.8 req/s |
| MXFP8（1×128，视觉、预填充） | 4.13 ms | 5.65 ms | 5.47 ms | 15.24 ms | 22.4 ms | 37.4 ms | 16 | 105.9 / 128.9 ms | 91.3 req/s |
| HiFloat8 Direct Dyn（+Cube 注意力） | 5.63 ms | 5.43 ms | 8.87 ms | 19.93 ms | 26.9 ms | — | 15 | 132.5 / 162.7 ms | 82.5 req/s |
| HiFloat8 Final（静态 + Cube 注意力） | 4.46 ms | 4.45 ms | 4.96 ms | 13.87 ms | 18.9 ms | 34.3 ms | 20 | 104.9 / 129.5 ms | 111.3 req/s |

在 40 条开源 LIBERO 轨迹上对照 BF16 参考，全三阶段 + Cube 注意力 `HiFloat8 Final` 的原始 MAE 为 `0.097083`（低于 `MXFP8 V+P` `0.117718` `-17.5%`）、原始余弦相似度提升至 `0.829266`（较 MXFP8 `0.748852` `+0.080`）、解包裹 MAE 降至 `0.056252`（较 `HiFloat8 Direct` `0.065654` `-14.3%`）、最大解包裹误差为 `4.3416`（低于 `MXFP8 V+P` `4.3849`），满足完全确定性（`max_abs_diff = 0.0`）且 `captures_after_warmup == 0`。`HiFloat8 Final` 的实测拐点容量达 `20` 台机器人、峰值吞吐 `111.3 req/s`（较 BF16 `+34.4%`，较 MXFP8 `+21.9%`，至 21 台机器人零报错）。详见[昇腾 950DT HiFloat8 技术报告](../reports/ascend_950dt_hifloat8_vla_report.zh-CN.md)。
