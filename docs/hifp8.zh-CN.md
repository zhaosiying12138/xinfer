# 昇腾 950DT HiFP8 指南

[English](hifp8.md) | 简体中文

XInfer 在华为昇腾 950DT（`ascend950dt9582`，CANN 9.3.0）上为 **WALL-OSS-0.5** 和 **WALL-OSS-1.0-Nano** 提供 **带校准的逐张量静态 HiFP8（Calibrated Per-Tensor Static HiFP8）** 与 **分层轨迹感知量化误差补偿逐张量静态 HiFP8（`HTEC`，Hierarchical Trajectory-Aware Error-Compensated Per-Tensor Static HiFP8）** 推理支持（统一使用 `quantization="hifp8"`），对 CUDA/NV、平台公共层与 RPU 代码路径零侵入。两种策略导出完全一致的 schema-v1 静态张量布局，并复用同一套 23 个昇腾 950DT 融合算子，运行时推理开销差异严格为 `0.0 µs`。完整的精度瓶颈诊断、CANN 官方算法映射、数学推导与实测数据拆解详见 [昇腾 950DT HiFP8 技术研究报告](ascend950dt_hifp8_report.zh-CN.md)。

## 概述

昇腾 950DT（`arch35`）硬件原生支持 **HiFloat8（`HiF8`）** 变精度 8 位浮点格式，其动态范围覆盖 `[-32768, 32768]`，并在高密度核心区间 `[0.0625, 16]` 内保持 `3-bit` 尾数精度。由于单个逐张量 FP32 缩放因子即可覆盖整块矩阵、无需每块 E8M0 缩放缓冲，逐张量静态 HiFP8 彻底消除了动态 `1×128` MXFP8 的向量量化瓶颈，并覆盖 VLA 全部三个阶段（`vision`、`prefill` 与 `action`）。

| 维度 | WALL-OSS-0.5（`hifp8`） | WALL-OSS-1.0-Nano（`hifp8`） |
|---|---|---|
| 量化线性层数量 | 418（Vision ViT + Merger + VLM Prefill + Action Expert） | 296（Vision ViT + Merger + GDN `in_qkv`/`in_z`/`out_proj` + Full-Attn + Action Expert） |
| 注意力路径（`quantize_attention`） | `False`（保留零拷贝 BF16 FIA V5 与 `attention_kvcache`） | `True`（Prefill 与 Action 启用 Arch35 HiFP8 Cube Attention；Vision 保持 BF16 FIA V5） |
| 保留高精度层 | `vision.patch_embed`、`embed_tokens`、`action_head`、归一化层 | `vision.patch_embed`、`embed_tokens`、GDN `in_a`/`in_b` 与递推扫描、AdaRMS `dense`、`flow_head`、归一化层 |
| 离线离群值迁移与通道均衡 | 直接校准：47 对 SwiGLU（共 94 个投影层）；HTEC：4 组 SmoothQuant 归一化迁移 + 37 对双侧门控 SwiGLU（共 74 个投影层） | 直接校准：21 对 SwiGLU（共 42 个投影层）；HTEC：1 组 SmoothQuant 归一化迁移 + 18 对双侧门控 SwiGLU（共 36 个投影层） |
| 昇腾 950DT 定制核 | `src/hifp8/` 下 23 个融合核（7 个 TileLang `.py` + 11 个 Vector `.asc` + 5 个 Cube `.asc`） | 共用同一 23 核 `xinfer_kernels_ascend.so` 构建产物 |

## 校准、HTEC 误差补偿与权重导出

通用昇腾大模型后训练量化（PTQ）工作流请参考 CANN 官方量化与算子仓库：[msModelSlim](https://gitcode.com/Ascend/msmodelslim) 与 [cann/ops-nn](https://gitcode.com/cann/ops-nn)。XInfer 提供昇腾专属 VLA 导出工具（`tools/ascend/quantize_hifp8.py`，底层误差补偿实现位于 `tools/ascend/compensate_hifp8.py`），在 NPU 上直接委托 CANN `torch_npu.npu_quantize` 完成硬件 HiFloat8 编码，复用 XInfer 原生模型权重映射，并输出 schema-v1 `quantization_config.json` 与预量化 safetensors（包含 `weight_q`、标量 `[1]` `weight_scale` 与标量 `[1]` `act_scale`）。

两种离线导出模式共用完全一致的推理契约（`quantization="hifp8"`，运行时额外开销 `0.0 µs`）：

1. **直接校准 PTQ（`--mode calibrated`，`"strategy": "calibrated_per_tensor_static"`）**：基于 16 条代表性样本的快速静态校准，包含一维渐缩 MSE 逐张量 `weight_scale` 搜索、变精度余量平衡输出 MSE 静态 `act_scale` 选择（`s >= act_amax / 128`）与单侧门控代数 SwiGLU `(up_proj / s, down_proj * s)` 离群值均衡。
2. **分层轨迹感知量化误差补偿（`--mode compensated`，`HTEC`，`"strategy": "error_compensated_per_tensor_static"`）**：适配双模型架构的通用 VLA 后训练误差补偿框架，在对齐 CANN `msModelSlim`（`AntiOutlier` / `FlexSmoothQuant`、`GPTQ` / `AutoRound`、`fa3_quant`）核心算子的基础上扩展至多步流匹配控制轨迹：
   - **第 0 层（代数通道迁移与双侧门控均衡）**：归一化后精确 SmoothQuant 通道迁移 `(norm / s, W * s)`、运行时合并投影绑定量化组（`Q|K|V` 与 GDN `in_qkv|in_z`）以及同时守护 `gate_up` 与 `down_proj` 权重 SQNR 下界的双侧门控 SwiGLU 均衡。
   - **第 1 层（Ridge-Hessian 预补偿与信赖域 AutoRound）**：带激活 SQNR 保底的静态 `act_scale` 锁定、消除激活量化残差的闭式 Ridge-Hessian 预补偿，以及在显式逐层权重 SQNR 信赖域（`>= 31.54 dB`）与 QDrop 正则约束下的 AutoRound 层组输出重构。
   - **第 2 层（分阶段 Prompt-KV 对齐、展开流轨迹蒸馏与 Picard 读出层 IRLS 校准）**：Vision/Prefill Prompt-KV STE 对齐（阶段 2a）、以学生量化 KV 为条件的归一化有效自由度空间多步欧拉流轨迹展开 STE 蒸馏（阶段 2b，含 `WALL-OSS-1.0-Nano` Arch35 Cube Attention STE），以及离散化舍入后在未量化 `proj_back` 读出层上的闭式 Picard Huber-IRLS 校准（阶段 2c）。

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# 1. 快速直接校准（--mode calibrated，16 条样本）
python tools/ascend/quantize_hifp8.py \
  --model wall-oss-0.5 \
  --mode calibrated \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hifp8-cal \
  --requests /path/to/disjoint_calibration_requests \
  --num-samples 16 --device npu:0

# 2. 推荐生产导出：HTEC 分层轨迹感知量化误差补偿（--mode compensated）
python tools/ascend/quantize_hifp8.py \
  --model wall-oss-0.5 \
  --mode compensated \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hifp8-htec \
  --requests /path/to/disjoint_calibration_requests \
  --device npu:0

python tools/ascend/quantize_hifp8.py \
  --model wall-oss-1.0-nano \
  --mode compensated \
  --checkpoint /path/to/wall-oss-1.0-nano-bf16 \
  --output /path/to/wall-oss-1.0-nano-hifp8-htec \
  --requests /path/to/disjoint_calibration_requests \
  --device npu:0
```

## 服务部署与 Python 调用

无论是直接校准还是 HTEC 误差补偿导出的 checkpoint，推理配置均统一使用标准参数 `quantization="hifp8"`（同时向下兼容旧别名 `"hifloat8"`）。部署前请按 [昇腾 950DT 指南](ascend950dt.zh-CN.md#编译) 在 CANN 9.3.0 下构建 `xinfer_kernels_ascend.so`。

```bash
# WALL-OSS-1.0-Nano
source examples/ascend/wall_oss_1_0_nano_hifp8.env
xinfer-serve --model wall-oss-1.0-nano --checkpoint /path/to/wall-oss-1.0-nano-hifp8 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985

# WALL-OSS-0.5
source examples/ascend/wall_oss_0_5_hifp8.env
xinfer-serve --model wall-oss-0.5 --checkpoint /path/to/wall-oss-0.5-hifp8 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985
```

```python
from pathlib import Path

from xinfer import Policy
from xinfer.frontend.protocol import unpackb

observation = unpackb(Path("observation.msgpack").read_bytes())
policy = Policy(
    "wall-oss-1.0-nano",
    "/path/to/wall-oss-1.0-nano-hifp8",
    device="npu:0",
    quantization="hifp8",
    image_preprocess_device="gpu",
)
try:
    policy.warmup([observation])
    response = policy.infer(observation)
finally:
    policy.engine.shutdown()
```

`QuantConfig(options={"hifp8": {...}})` 仅保留最小必要配置项：`quantize_attention`（`bool`）、`quantization_config`（路径或字典）、`act_scales`（单测用内存字典）以及 `allow_cpu`（`bool`，仅用于 CPU 参考单测）。

## 实测结果总览（昇腾 950DT，CANN 9.3.0）

以下数据均在昇腾 950DT（`ascend950dt9582`、CANN 9.3.0、PyTorch 2.10.0 与 `xinfer_kernels_ascend.so`）上启用 `image_preprocess_device="gpu"`（DVPP）实测获得，全程零慢速回退、热身后零新增图捕获，且 Eager 与 `NPUGraph` 重放逐比特一致（`max_abs_diff = 0.0`）。离线校准与 HTEC 补偿严格在不相交的 240 条训练轨迹子集上完成，与 40 条留出 LIBERO 评测轨迹保持 `0` 轨迹重叠。

| 模型 | 模式 | 三阶段纯计算 P50 | 空载单请求 P50（DVPP） | 机群容量 | 容量点服务端 P50 / P95 | 峰值吞吐 | 平均 W / A / Out SQNR | 40 轨迹 LIBERO 解包 MAE / 余弦 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 38.10 ms | 45.16 ms | 6 台 | 154 / 166 ms | 33.4 req/s | — | 基线（0 / 1.00000） |
| WALL-OSS-0.5 | MXFP8 (1×128, V+P) | 26.17 ms | 32.42 ms | 9 台 | 92 / 131 ms | 50.0 req/s | 31.506 / 31.49 / 32.42 dB | **0.00919** / 0.99982 |
| WALL-OSS-0.5 | 带校准的逐张量静态 HiFP8 | **23.12 ms** | **30.36 ms** | **10 台** | **85 / 111 ms** | **58.6 req/s** | 31.084 / 31.59 / 31.87 dB | 0.01082 / 0.99978 |
| WALL-OSS-0.5 | HTEC 误差补偿逐张量静态 HiFP8 | **23.12 ms** | **30.36 ms** | **10 台** | **85 / 111 ms** | **58.6 req/s** | **31.512 / 31.67 / 32.51 dB** | 0.00941 / **0.99984** |
| WALL-OSS-1.0-Nano | BF16 | 16.69 ms | 23.65 ms | 14 台 | 85 / 138 ms | 79.8 req/s | — | 基线（0 / 1.00000） |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P) | 14.16 ms | 21.03 ms | 17 台 | 79 / 119 ms | 95.7 req/s | 31.511 / 31.47 / 30.10 dB | 0.04908 / 0.97599 |
| WALL-OSS-1.0-Nano | 带校准的逐张量静态 HiFP8 | **13.44 ms** | **17.96 ms** | **20 台** | **66 / 129 ms** | **111.9 req/s** | 31.313 / 31.58 / 29.77 dB | 0.05316 / 0.97406 |
| WALL-OSS-1.0-Nano | HTEC 误差补偿逐张量静态 HiFP8 | **13.44 ms** | **17.96 ms** | **20 台** | **66 / 129 ms** | **111.9 req/s** | **31.515 / 31.62 / 30.24 dB** | **0.04879 / 0.97761** |

- **WALL-OSS-0.5**：在完全保持静态 HiFP8 `30.36 ms` 空载 E2E P50（较优化版 `MXFP8` 降 `6.3%`、较 `BF16` 降 `32.8%`）与 `58.6 req/s` 峰值吞吐（`10` 台，较 `MXFP8` 提升 `+17.2%` / `1.17×`、较 `BF16` 提升 `+75.4%`）的基础上，**HTEC 误差补偿逐张量静态 HiFP8** 彻底消除了 `gate_up` 尾部权重 SQNR 塌陷（最差层权重 SQNR `21.92 -> 30.82 dB`、最差层输出 SQNR `18.12 -> 28.43 dB`），在权重、激活与输出三项 SQNR 上全面超越 `MXFP8 (1×128)`，并在连续 20 维模型输出 MAE/RMSE/余弦（`0.00865 / 0.01457 / 0.99947` vs `0.00867 / 0.01520 / 0.99942`）、原始 MAE（`0.02264` vs `0.02859`）、解包 RMSE（`0.01535` vs `0.01592`）、解包相对 L2（`0.01819` vs `0.01886`）、解包余弦（`0.99984` vs `0.99982`）及 14 个自由度中的 12 个机械臂位姿/旋转自由度（较 `MXFP8` 误差低 `10.7%`）上全面胜出。
- **WALL-OSS-1.0-Nano**：在完全保持全三阶段 + Cube 注意力 `17.96 ms` 空载 E2E P50（较优化版 `MXFP8` 降 `14.6%`、较 `BF16` 降 `24.1%`）与 `111.9 req/s` 峰值吞吐（`20` 台，较 `MXFP8` 提升 `+16.9%` / `1.17×`、较 `BF16` 提升 `+40.2%`）的基础上，**HTEC 误差补偿逐张量静态 HiFP8** 将最差单层输出 SQNR 从 `7.71` 拉升至 `24.67 dB`，在权重、激活与输出 SQNR 上全面反超 `MXFP8 (1×128)`，并在 40 轨迹 LIBERO 开环评测的全部指标上实现横扫——包括原始 MAE（`0.07302 < 0.07753`）、解包 MAE（`0.04879 < 0.04908`）、解包 RMSE（`0.20998 < 0.21775`）、解包余弦（`0.97761 > 0.97599`）与连续归一化流输出 MAE/RMSE/余弦（`0.03719 / 0.08537 / 0.99213` vs `0.03808 / 0.08842 / 0.99157`）。
