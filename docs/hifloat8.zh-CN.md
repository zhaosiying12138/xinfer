# 昇腾 950DT HiFloat8 推理指南

[English](hifloat8.md) | 简体中文

XInfer 在昇腾 950DT（`ascend950dt9582`，CANN 9.3.0）上为 `WALL-OSS-0.5` 与 `WALL-OSS-1.0-Nano` 提供原生 **HiFloat8（`HiF8`）** 量化推理支持，在单请求延迟、多机器人机队吞吐、AI Core 硬件利用率及 LIBERO 开环精度上全面超越 **BF16** 与 **MXFP8（`1×128`）**。数学推导、`msprof` 硬件剖析与完整可视化图表见[技术研究报告](reports/ascend_950dt_hifloat8_vla_report.zh-CN.md)。

## 快速开始

### 开箱即用的 Direct Dynamic HiFloat8

无需校准数据集，加载任意 BF16 checkpoint 时传入 `quantization="hifloat8"`（或加载仓内 `.env` 配方）即可在线量化线性层权重：

```bash
source examples/ascend/wall_oss_1_0_nano_hifloat8.env
xinfer-serve --model wall-oss-1.0-nano --checkpoint /path/to/checkpoint --device npu:0 \
  --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985
```

```bash
source examples/ascend/wall_oss_0_5_hifloat8.env
xinfer-serve --model wall-oss-0.5 --checkpoint /path/to/checkpoint --device npu:0 \
  --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985
```

`examples/ascend/wall_oss_0_5_hifloat8.env` 与 `examples/ascend/wall_oss_1_0_nano_hifloat8.env` 均默认设置 `ASCEND_MODEL_OPTIONS='{"quantization":"hifloat8","image_preprocess_device":"gpu"}'`，启用硬件 DVPP 图像解码与缩放。

### 静态 MSE + SwiGLU 平衡校准（`HiFloat8 Final`）

为获得极致吞吐（端到端 DVPP 时延较 BF16 降低 `-34.1%` / `-20.1%`，机队峰值吞吐较 MXFP8 提升 `+135.9%` / `+21.9%`）并彻底消除动态逐张量归约开销，使用 `tools/quantize_hifloat8.py` 导出静态校准 checkpoint：

```bash
python tools/quantize_hifloat8.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/bf16_checkpoint \
  --output /path/to/hifloat8_final_checkpoint \
  --requests /path/to/libero_eval_subset \
  --num-samples 16 \
  --device npu:0 \
  --weight-scale-mode mse \
  --swiglu-rescale \
  --quantize-attention --no-quantize-gdn --no-quantize-alpha-beta --no-quantize-action-head
```

```bash
python tools/quantize_hifloat8.py \
  --model wall-oss-0.5 \
  --checkpoint /path/to/bf16_checkpoint \
  --output /path/to/hifloat8_final_checkpoint \
  --requests /path/to/libero_eval_subset \
  --num-samples 16 \
  --device npu:0 \
  --weight-scale-mode mse \
  --swiglu-rescale \
  --no-quantize-attention --no-quantize-action-head
```

导出完成后，目录内的 `quantization_config.json`（schema v1）会在传入 `--model-options '{"quantization":"hifloat8","image_preprocess_device":"gpu"}'` 启动服务时自动识别静态逐张量执行与注意力开关。

## 格式物理特性及与 MXFP8（`1×128`）精度对比

昇腾 950DT 硬件将 HiFloat8 存为 `uint8`（`torch_npu.hifloat8`、`ACL_HIFLOAT8`），由硬件精确 256 项查找表（`xinfer/ops/reference/hifloat8.py`）以半值远离零舍入解码：

| 数值区间 | 精度档位 | 动态范围覆盖 | 在 VLA PTQ 中的作用 |
|---|---|---|---|
| `[0.0625, 16.0]` | **3-bit 尾数**（每倍频程 8 级） | 高密度 `256×` 核心区（`HIFLOAT8_DYN_MAX = 16.0`） | 主体权重与激活约 31.5 dB 局部 SQNR |
| `(16.0, 256.0]` | **2-bit 尾数** | 中等离群长尾 | 无饱和保留偶发尖峰 |
| `(256.0, 32768.0]` | **1-bit 尾数**（`0x6e = 32768.0`） | 极端离群上限 | 防止 `NaN`/`Inf` 截断并隔离极端峰值 |

与 E4M3 `MXFP8 (1×128)`（每 128 列共享一个 2 的幂 `E8M0` 缩放字节并复制到 4 个 32 列 CANN 槽位，需加载 `SWIZZLE` 元数据并在 `WALL-OSS-0.5` 上消耗 `27.3 ms` `KERNEL_AIVEC` 分组量化时间）不同，**逐张量 HiFloat8** 仅需单个连续 `float32` 标量缩放因子（`pertoken_scale=None`），静态模式下零辅助激活缩放张量，同时取得更高的平均权重与激活 SQNR（权重 `31.54 dB`、激活 `31.56–31.61 dB`，对比 MXFP8 `31.51 dB` / `31.46–31.52 dB`）。

## 静态校准：渐缩余量均衡 Output-MSE 与代数 SwiGLU 平衡

纯 `amax / 16.0` 静态校准在 VLA 主干上存在两类可消除误差：

1. **离群值主导激活缩放**：少数 sink token 或视觉 patch 尖峰拉高 `amax / 16.0`，导致绝大多数主体 token 脱离 `[0.0625, 16.0]` 的 3-bit 尾数核心区。
2. **SwiGLU `mlp.down` 通道尖峰**：`SiLU(x W_gate^T) ⊙ (x W_up^T)` 在少数通道出现超过中位数 `16×` 的尖峰，将 `mlp.down` 激活 SQNR 拉低至 MXFP8 以下。

`tools/quantize_hifloat8.py` 在离线校准阶段以 **0 运行时额外算子** 一次性解决上述两类问题：

- **渐缩余量均衡 Output-MSE 激活缩放**：基于多轨迹分层 + 批内峰值离群点蓄水池采样，每层在下界 `s_min = max(act_amax / 128.0, MIN_SCALE)` 之上执行 1D 网格搜索——将离群尖峰稳妥留在 HiFloat8 的 2-bit `[8, 128)` 渐缩带内，同时将主体 token 居中锚定在 3-bit `[0.125, 8)` 核心区——最小化全局与逐 token 均衡相对输出误差 `0.5 · rel_L2(Y) + 0.5 · mean_t(rel_L2(Y_t))`。
- **门控 5 行代数 SwiGLU 通道平衡**：对高尖峰 SwiGLU `mlp.down` 层（`crest >= 16.0`），利用精确代数恒等式 `(SiLU(x W_gate^T) ⊙ (x (s^-1 W_up)^T)) (W_down diag(s))^T ≡ y` 将通道缩放因子 `s_j` 离线吸收进 `up_proj` 与 `down_proj` 权重；在候选权重增长上限（`1.10, 1.50, 2.20`）中仅当满足 `w_sqnr >= 30.8 dB` 且严格改善输出误差（`loss_after < 0.99 * loss_before`）时启用。

## 昇腾 950DT 39 内核架构

所有 HiFloat8 原生算子集中在 `xinfer/ops/backends/ascend/hifp8/`（Python 路由与 `_native.derived` 缩放/偏置/gamma 派生缓存）与 `xinfer/ops/backends/ascend/src/hifp8/`（C++ ABI 与内核源码），零修改 TileLang 编译器（仅在仓内模板头文件 `simd_inst.h` 新增 30 行 `dav-3510` `ROUND_H` -> `asc_float2hif8_rna_sat` 重载），`src/hifp8/` 外零 `.asc` 文件，对 NVIDIA/CUDA 与公共模型层零侵入：

- **20 个纯 TileLang `.py` 向量内核**：动态量化器（`hf8_dynamic_quant`、`hf8_dyn_quant_small`、`hf8_dyn_swiglu_small`、`hf8_dyn_rmsnorm_small`、coremax 归约器、`hf8_scale_to_qparam{,_bias}`）、`hf8_modulated_rmsnorm_quant`、`hf8_gdr_gate_rmsnorm_quant`、`hf8_qkv_norm_rope_kvcache` 与 `hf8_quant_prompt_kv`。
- **13 个运行时动态形状 `STATIC_ASCENDC` 热点向量 `.asc` 内核**（`_vec_static_common.h`）：静态量化器与融合 Norm / SwiGLU / GeLU-tanh / AdaRMSNorm / QKV-RoPE 尾处理，以及 3 平面视觉 QKV 动态量化（`hf8_dyn_coremax` + `hf8_dyn_quant_from_coremax`）。借助 L2 cache mode 控制、动态 `shm` 分块、寄存器常驻分片、预缩放 `gamma * inv_s` 折叠与 2D 跨步 `ub2gm` 写回，相比纯 TileLang 向量编译在 `WALL-OSS-0.5` 上再省 `1.53 ms`、在 `WALL-OSS-1.0-Nano` 上再省 `0.69 ms`。
- **6 个 `STATIC_ASCENDC` Cube `.asc` 内核**（`_cube_attn_common.h`）：`hf8_smallm_cube`（动作专家小 M GEMM）与 5 个 Arch35 `hifloat8_t` Cube 注意力内核（带 `for_proj` `emit_hf8=1` 的 `hf8_cube_segment_vision_d64`、`hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_d256`、`hf8_cube_gated_kvcache_action_scan64_d256` 与 `hf8_action_splitkv_reduce_gate_d256`）。
- **预打包 `FRACTAL_NZ` + `uint64` 缩放 ABI**：权重在加载期一次性转为 `FRACTAL_NZ`（`format=29`），并将预编码 `uint64` 标量描述符缓存在 `_native.derived`，直达 CANN 9.3.0 `aclnnQuantMatmulV5`，图内零 `TransData`。

未改动的官方 CANN 算子（`aclnnQuantMatmulV5`、`aclnnFusedInferAttentionScoreV5`、`aclnnChunkGatedDeltaRule`、`npu_quantize`、`npu_format_cast`）遵循 [cann/ops-nn](https://gitcode.com/cann/ops-nn) 与 [cann/ops-transformer](https://gitcode.com/cann/ops-transformer)。

## 注意力与 GDN 量化边界

两款 VLA 架构在注意力与 Gated DeltaNet（`GDN`）量化上存在本质差异：

- **`WALL-OSS-0.5`（`quantize_attention=False`）**：Qwen2.5-VL 缺少 QK-Norm 且存在极大未归一化 `Q`/`K` 投影偏置（`max |S| = 1,765.4`）。逐张量 HiFloat8 会产生 `|ΔS| ≈ 40` 的 logit 偏移，导致注意力输出 SQNR 塌陷至 `9.09 dB`（预填充）/ `12.67 dB`（动作）。此外 CANN 9.3.0 `aclnnFusedInferAttentionScoreV5` FullQuant 仅支持 MLA（`Mode 18`），GQA 需走 KV 反量化。尽管利用 softmax 平移不变性的 Key 均值中心化（`K_tilde = K - mean(K)`）可在离线数学上将注意力 SQNR 挽救 `+22.7 dB`，在线服务中保留 BF16 FIA V5（`1.697 ms/it`）兼具零误差与最高速度。
- **`WALL-OSS-1.0-Nano`（`HiFloat8 Final` 默认 `quantize_attention=True`）**：原生 Zero-Centered RMS QK-Norm 将 pre-softmax logits 稳定约束在 `max |S| = 14.6–19.7`，预填充注意力 SQNR 达 `31.11 dB` 最低 / `32.41 dB` 均值，动作注意力达 `26.57 dB` 最低 / `29.22 dB` 均值。因此 `HiFloat8 Final` 在视觉（配合融合 3 平面 QKV 动态量化与 `for_proj` `emit_hf8=1`）、预填充与动作全阶段启用自研 Arch35 HiFloat8 Cube 注意力。
- **Gated DeltaNet（`WALL-OSS-1.0-Nano`，18 层）**：`in_proj_qkv`、`in_proj_z` 与 `out_proj` 全量使用静态 HiFloat8（SQNR `31.23–31.38 dB`）；顺序递推扫描（`quantize_gdn=False`，`aclnnChunkGatedDeltaRule`）与极小的指数门控投影 `in_a`/`in_b`（`alpha`/`beta`，`quantize_alpha_beta=False`，BF16 `26.99 dB` 对比量化 `26.22 dB`）保留在 BF16。

## 验证与服务实测结果

昇腾 950DT（`ascend950dt9582`，CANN 9.3.0，`captures_after_warmup == 0`，40 条 LIBERO 轨迹；`WALL-OSS-1.0-Nano` 单请求 P50 覆盖全部 216 条录制请求，`WALL-OSS-0.5` 覆盖 50 次 `flow` + `rtc`）汇总：

| 模型与模式 | LIBERO `raw_MAE` | LIBERO `unwrap_MAE` | 单请求 DVPP P50 (ms) | 机队容量（台） | 峰值吞吐 | `msprof` KernelSum |
|---|---:|---:|---:|---:|---:|---:|
| `WALL-OSS-1.0-Nano` · BF16 | — | — | `23.69` | `15` | `82.8 req/s` | `17.44 ms` |
| `WALL-OSS-1.0-Nano` · MXFP8（`1×128`，V+P） | `0.117718` | `0.053209` | `22.39` | `16` | `91.3 req/s` | `16.12 ms` |
| `WALL-OSS-1.0-Nano` · HiFloat8 Direct Dyn（+Attn） | `0.114448` | `0.065654` | `26.87` | `15` | `82.5 req/s` | `21.10 ms` |
| **`WALL-OSS-1.0-Nano` · HiFloat8 Final（+Cube Attn）** | **`0.097083`**（`-17.5%`） | **`0.056252`**（较 Direct `-14.3%`） | **`18.92`**（`-20.1%` / `-15.5%`） | **`20`**（`+33.3%` / `+25.0%`） | **`111.3 req/s`**（`+34.4%` / `+21.9%`） | **`14.87 ms`** |
| `WALL-OSS-0.5` · BF16 | — | — | `44.99` | `6` | `34.4 req/s` | `38.80 ms` |
| `WALL-OSS-0.5` · MXFP8（`1×128`，V+P / All-3） | `0.021527` / `0.023335` | `0.009004` / `0.010798` | `54.96` | `4` | `25.1 req/s` | `48.86 ms` |
| `WALL-OSS-0.5` · HiFloat8 Direct Dyn | `0.021138` | `0.010733` | `51.51` | `7` | `39.8 req/s` | `45.88 ms` |
| **`WALL-OSS-0.5` · HiFloat8 Final（静态）** | **`0.019865`**（较 All-3 `-14.9%`） | **`0.010824`**（max `-38.2%`） | **`29.64`**（`-34.1%` / `-46.1%`） | **`10`**（`<=12` 台零欠载） | **`59.2 req/s`**（`+72.1%` / `+135.9%`） | **`24.23 ms`** |
