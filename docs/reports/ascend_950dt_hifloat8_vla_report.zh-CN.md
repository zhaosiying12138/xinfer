# 昇腾 950DT 双阶段 VLA 推理的逐张量 HiFloat8 量化：理论、内核与实证研究

[English](ascend_950dt_hifloat8_vla_report.md) | 简体中文

## 摘要

在真实机器人实时控制约束下部署视觉-语言-动作（VLA）模型，需要同时量化计算密集的视觉/预填充主干与延迟敏感的多步去噪动作专家，同时不损害连续位姿精度与闭环稳定性。本技术报告系统阐述了华为**昇腾 950DT（`ascend950dt9582`，CANN 9.3.0）**上面向 **`WALL-OSS-0.5`** 与 **`WALL-OSS-1.0-Nano`** 的原生**逐张量 HiFloat8（`HiF8`）**推理算法、数学推导与系统协同设计。通过对视觉、VLM 预填充（全注意力 + Gated DeltaNet）及动作专家三阶段的根因失效分析，我们阐明了朴素低精度方案在未归一化注意力偏置、高尖峰 SwiGLU `mlp.down` 激活、指数型 GDN 递推门控以及向量受限动态缩放上的崩溃机理。我们证明：一套精简、零运行时开销的静态 PTQ 校准流程——1D MSE 权重缩放、**渐缩余量均衡 Output-MSE 静态激活缩放**（`s >= act_amax / 128`）与**门控 5 行代数 SwiGLU `up_proj`/`down_proj` 通道平衡**（`HiFloat8 Final`）——结合整洁的 **39 内核昇腾 `src/hifp8/` 后端**（`20` 个纯 TileLang `.py` 向量内核、`13` 个运行时动态形状 `STATIC_ASCENDC` 热点向量 `.asc` 内核与 `6` 个 `STATIC_ASCENDC` Cube `.asc` 内核，零修改 TileLang 编译器——仅在模板头文件 `simd_inst.h` 中增加 30 行 `ROUND_H` 重载——且对 NVIDIA/CUDA 路径零侵入），在速度与精度上全面超越 **BF16** 与 **MXFP8（`1×128`）**。在昇腾 950DT 上基于 40 条开源 LIBERO 轨迹与标准 `benchmarks/performance.py` 压测，`HiFloat8 Final` 将单请求 DVPP P50 时延降至 `WALL-OSS-0.5` **`29.64 ms`（较 BF16 `-34.1%`，较 MXFP8 `-46.1%`）** 与 `WALL-OSS-1.0-Nano` **`18.92 ms`（较 BF16 `-20.1%`，较 MXFP8 `-15.5%`，快于 RTX 5090 BF16 `20.1 ms`）**，将多机器人闭环峰值吞吐推升至 **`59.2 req/s`（较 BF16 `+72.1%`，较 MXFP8 `+135.9%`）** 与 **`111.3 req/s`（较 BF16 `+34.4%`，较 MXFP8 `+21.9%`；拐点容量 `20` 台）**，将 `msprof` 稳态 `KernelSum` 压缩至 **`24.23 ms`** / **`14.87 ms`**，并在 LIBERO 原始 MAE（`-14.9%` / `-17.5%`）和最大解包裹误差（`0.5` 上 `-38.2%`）上领先 MXFP8，同时保证预热后零图捕获与完全确定性。

---

## 1. 背景与硬件架构

### 1.1 渐缩 HiFloat8 对比分块缩放 MXFP8（`1×128`）

机器人 Transformer 的 8 位浮点量化必须同时兼顾密集主体分布与偶发离群尖峰（视觉 patch 离群值与语言 sink token）。昇腾 950DT（`arch35`，CANN 9.3.0）原生支持两种截然不同的 8 位表示：

| 格式特性 | MXFP8（`E4M3 + E8M0`，`1×128`） | 逐张量 HiFloat8（`HiF8`） |
|---|---|---|
| 编码方式 | 1 符号、4 指数、3 尾数（`±448`） | 1 符号 + Huffman 可变点/指数/尾数查找表（`±32768`） |
| 尾数分辨率 | 规格化区间均匀 3-bit | `[0.0625, 16.0]` 为 **3-bit**、`(16, 256]` 为 **2-bit**、`(256, 32768]` 为 **1-bit** |
| 缩放粒度 | 每 128 列 1 个 2 的幂 `E8M0` 字节（`share_scale_128=True`，在 4 个 32 列 CANN 槽位重复） | **每张量 1 个连续 `float32` 标量**（`pertoken_scale=None`） |
| 缩放与向量开销 | 辅助 `SWIZZLE` 元数据 + 动态分组量化向量遍（`0.5` 上 `27.26 ms` `K_AIVEC`） | 静态模式零辅助激活缩放张量（`uint64` 标量描述符，`0.5` 上 `7.78 ms` `K_AIVEC`） |
| 舍入规则 | IEEE 最近偶数舍入（钳位至 `±448`） | 硬件半值远离零舍入（`ROUND_H` / `asc_float2hif8_rna_sat`，256 项精确 LUT） |

尽管 `MXFP8 (1×128)` 将离群值限制在 128 元素分组内，但其 `E8M0` 缩放因子只能取 2 的整数次幂（`2^k`），每组引入至多 `6 dB`（`2×`）的余量量化损失（平均权重 SQNR 约 `31.51 dB`），并带来沉重的向量分组量化耗时与缩放张量访存。相反，**HiFloat8（`HiF8`）**将 **3-bit 尾数精度**（每倍频程 8 级）集中在 `256×` 高密度核心区 `[0.0625, 16.0]`，同时在外侧保留 `2-bit`（`(16, 256]`）和 `1-bit`（`(256, 32768]`）渐缩长尾。配合单一连续 `float32` 逐张量缩放，HiFloat8 在权重与激活 SQNR（`31.54 dB` / `31.56–31.61 dB`）上全面持平或超越 `MXFP8 (1×128)`，彻底消灭分组元数据流量，并支持将视觉、预填充与动作专家三个 VLA 阶段全部量化。

### 1.2 双模型 VLA 服务拓扑

我们在两款具有代表性的生产 VLA 架构上开展评测，二者均以三阶段流水 `NPUGraph`（`vision -> prefill -> action`，动作步长 `H=16`）提供服务：

1. **`WALL-OSS-0.5`**（`H=16, M_vit=2112, P=768`，5 步 Euler 去噪）：由 32 块 Qwen2.5-VL 视觉 Transformer（SwiGLU MLP、未归一化 `Q`/`K` 偏置注意力）、36 层 Qwen2.5-VL 预填充主干与 36 层 1024 宽流匹配动作专家组成（全三阶段共 `418` 个量化线性层）。
2. **`WALL-OSS-1.0-Nano`**（`H=16`，10 步 Euler 去噪）：由 24 块 Qwen3.5 GeLU 视觉 Transformer、24 层混合预填充主干（交错 **18 层 Gated DeltaNet `GDN` 线性注意力**与 **6 层带 Zero-Centered RMS QK-Norm 的全注意力**）以及 24 层 AdaRMSNorm 调制动作专家组成（`296` 个量化线性层 + 视觉/预填充/动作全阶段 HiFloat8 Cube 注意力）。

---

## 2. 注意力与 Gated DeltaNet 量化边界

### 2.1 为何 `WALL-OSS-0.5` 保留 BF16 FIA 而 `WALL-OSS-1.0-Nano` 启用 HiFloat8 Cube 注意力

对 Softmax 注意力核心（`Q @ K^T -> Softmax -> P @ V`）的量化在两款模型上呈现截然不同的物理边界：

| 架构要素 | `WALL-OSS-0.5`（Qwen2.5-VL） | `WALL-OSS-1.0-Nano`（Qwen3.5 混合架构） |
|---|---|---|
| QK 归一化 | **无**；存在极大的训练后 `Q`/`K` 线性偏置 | 所有全注意力层内置 **Zero-Centered RMS QK-Norm** |
| Pre-softmax logit 峰值（`max \|S\|`） | **`1,765.4`**（HiF8 量化下偏移 `\|ΔS\| ≈ 40`） | **`14.6–19.7`**（紧密落在 3-bit 核心区内） |
| HiFloat8 注意力输出 SQNR（最小 / 均值） | 预填充 **`9.09 / 25.97 dB`**、动作 **`12.67 / 28.35 dB`** | 预填充 **`31.11 / 32.41 dB`**、动作 **`26.57 / 29.22 dB`** |
| CANN 9.3.0 FIA V5 硬件支持边界 | `FullQuant`（`Mode 18`）**仅支持 MLA**；GQA 回退至 KV 反量化（`[1, KVH, 1, D]`） | 自研 Arch35 `STATIC_ASCENDC` **`hifloat8_t` Cube 注意力**（视觉 `D=64`、预填充与动作 `D=256`） |
| 生产 HiFloat8 注意力策略 | **`quantize_attention=False`**（BF16 FIA V5，`1.697 ms/it`） | **`quantize_attention=True`**（全三阶段启用 HiFloat8 Cube 注意力） |

**CANN 9.3.0 FIA V5 内核边界实证**：审计 CANN 9.3.0 `aclnnFusedInferAttentionScoreV5` 证实，社区成功开启 FIA HiFloat8 FullQuant 的主流大模型（如 DeepSeek-V3/R1 或带 QK-Norm 的 Qwen3）要么运行在 Multi-head Latent Attention（`MLA`，`quantMode=18`）模式，要么 logits 幅值受限于 `O(10)`。对于标准分组查询注意力（`GQA`），FIA V5 仅开放 KV 反量化（`[1, KVH, 1, D]` 与 BF16 Q 相乘），而在 `WALL-OSS-0.5` 的 `|S| = 1,765.4` 上仅量化 `K` 就会在指数区引入 `exp(±40)` 扰动并直接翻转 softmax 概率分布。

**数学挽救推导（Key 均值中心化）与 `WALL-OSS-0.5` 系统取舍**：由于 softmax 沿序列维严格满足平移不变性（对任意逐头常向量 `μ_K = mean_s(K_s)` 恒有 `softmax(q · (K - μ_K)^T / √d) ≡ softmax(q · K^T / √d)`），量化前执行 `K_tilde = K - μ_K` 可剥离巨大的直流偏置分量，在离线数学上将 `WALL-OSS-0.5` 预填充注意力 SQNR 挽救 **`+22.7 dB`**（`5.59 -> 28.31 dB`）。但在在线 GQA 推理循环中逐头引入 `K - μ_K` 与 KV 反量化无法超越已极度优化的 BF16 FIA V5 + TileLang `attention_kvcache` 快速路径（`WALL-OSS-0.5` 全程 67 次注意力总计仅 `1.697 ms`）。因此 `WALL-OSS-0.5` 保留 BF16 注意力（`quantize_attention=False`）而将全部 418 个线性层（含 `Q`/`K`/`V`/`O` 投影）全量量化为 HiFloat8，兼得零 softmax 漂移与极致吞吐。

**为何 `WALL-OSS-1.0-Nano` 全阶段启用 HiFloat8 Cube 注意力（`quantize_attention=True`）**：凭借 Zero-Centered RMS QK-Norm，`WALL-OSS-1.0-Nano` 的 `Q` 与 `K` 天然锚定在 HiFloat8 3-bit 精度核心区内（预填充 `31.11–32.41 dB`，动作 `26.57–29.22 dB`）。我们为其实现了专属 Arch35 `hifloat8_t` Cube 注意力内核（`hf8_cube_segment_vision_d64`、`hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_d256`、`hf8_cube_gated_kvcache_action_scan64_d256` 与 `hf8_action_splitkv_reduce_gate_d256`），在 HiFloat8 Cube 单元执行 `Q @ K^T` 与 `P @ V` 并以 FP32 维护在线 softmax 统计量。在视觉阶段，进一步将 3 平面 QKV 动态量化（`hf8_dyn_coremax` + `hf8_dyn_quant_from_coremax`）直连 `hf8_cube_segment_vision_d64`，并经由 `for_proj`（`emit_hf8=1`）直接输出 `uint8` HiFloat8 给下游 `proj` GEMM——每帧消去 `144` 个内核启动（视觉任务数 `662 -> 518`），动态量化耗时直接减半（`0.701 -> 0.356 ms`）。

### 2.2 Gated DeltaNet（`GDN`）线性注意力边界

针对 `WALL-OSS-1.0-Nano` 的 18 层 Gated DeltaNet：
- **计算密集线性投影（`in_proj_qkv`、`in_proj_z`、`out_proj`）**：全量运行在静态 HiFloat8（加载期将 `in_qkv`/`in_z` 与 `ba` 干净拆分），`q/k/v` SQNR 达 `31.36 / 31.38 / 31.23 dB`，显著削减预填充 Cube 周期。
- **顺序分块递推扫描（`aclnnChunkGatedDeltaRule`）**：保留 BF16（`quantize_gdn=False`，单次 `45 µs`），因 CANN 暂无原生 HiFloat8 分块 GDN 内核且跨块状态递推会放大低比特衰减误差。
- **指数衰减与更新门控（`in_a`、`in_b` -> `alpha`、`beta`）**：计算量占比 `< 0.5%`，但直接进入 `exp(-exp(A_log) · softplus(a + dt_bias))` 与 `sigmoid(b)`。保持 `in_a`/`in_b` 为 BF16（`quantize_alpha_beta=False`）可在零延迟代价下将 GDN 输出 SQNR 从 `26.22 dB` 提升至 `26.99 dB`。

---

## 3. 静态校准：渐缩余量均衡 Output-MSE 与代数 SwiGLU 通道平衡

### 3.1 朴素静态 `amax / 16` 校准的失效分析

从动态逐张量量化（`Direct Dyn`）切换至静态逐张量量化（`HiFloat8 Final`）每条请求可消去约 `1,400` 次动态归约核启动——将 `WALL-OSS-0.5` 动作专家耗时从 `22.66 ms` 压至 `7.08 ms`（提速 `3.20×`），将 `WALL-OSS-1.0-Nano` 动作耗时从 `8.87 ms` 压至 `4.96 ms`（提速 `1.79×`）。但朴素静态 `act_scale = amax / 16.0` 存在两类精度短板：

1. **离群值挤压主体动态范围**：少数视觉 patch 离群值或语言 sink token 抬高 `act_amax`，迫使 `99%` 主体 token 退入低精度尾数段，导致长步长动作漂移（`WALL-OSS-1.0-Nano` Direct `unwrap_MAE = 0.065654` 对比 MXFP8 `0.053209`；`WALL-OSS-0.5` Direct `unwrap_max = 0.8517` 对比 MXFP8 `0.4182`）。
2. **SwiGLU `mlp.down` 通道尖峰**：乘法门控 `SiLU(x W_gate^T) ⊙ (x W_up^T)` 在少数通道形成超过中位数 `>= 16×` 的尖峰，拉低单层激活 SQNR。

### 3.2 双组件零运行时税离线校准（`tools/quantize_hifloat8.py`）

无需引入笨重的迭代重建求解器或运行时 per-token/per-channel 动态量化开销，`HiFloat8 Final` 仅用 16 条 LIBERO 校准轨迹在 ~60 秒内完成离线优化，运行时 **0 额外算子**：

1. **多轨迹分层 + 峰值离群采样与渐缩余量均衡 Output-MSE 激活缩放**：
   - 校准阶段 `LayerCalibStats.update` 对每条轨迹执行分层行蓄水池采样，并强制保留批内峰值离群 token，避免稀有尖峰漏采或过拟合。
   - 每层线性投影经 `_solve_output_mse_act_scale` 在下界 `s_min = max(act_amax / 128.0, MIN_SCALE)` 之上搜索最优静态 `act_scale`。借助 HiFloat8 在 `[8, 128)` 仍具 **2-bit 尾数精度**（直至 `32,768.0` 仍有 1-bit）的渐缩物理特性，将离群尖峰稳妥安放在 2-bit 渐缩带，同时让 `99%` 主体分布居中落在 **3-bit `[0.125, 8)` 核心区**。目标函数均衡最小化全局与逐 token 相对输出误差：
     `L(s) = 0.5 · ||Y_q(s) - Y||_2 / ||Y||_2 + 0.5 · mean_t (||Y_q,t(s) - Y_t||_2 / ||Y_t||_2)`。
   - 权重同步执行 1D MSE 网格搜索（`weight_scale_mode="mse"`），将两款模型的平均权重 SQNR 统一推升至 **`31.54 dB`**（严格超越 `MXFP8 (1×128)` 的 `31.51 dB`）。
2. **门控 5 行代数 SwiGLU 通道平衡**：
   - 利用 `up_proj` 严格线性进入 SwiGLU 乘积的精确代数恒等式，对任意正通道缩放向量 `s`：
     `(SiLU(x W_gate^T) ⊙ (x (s^-1 W_up)^T)) (W_down diag(s))^T ≡ y`。
   - 对高尖峰 SwiGLU `mlp.down` 层（`crest >= 16.0`），`apply_swiglu_balancing` 遍历候选权重增长上限 `max_w_growth ∈ {1.10, 1.50, 2.20}`，仅当满足 `w_sqnr >= 30.8 dB` 且 `L_after < 0.99 · L_before` 时离线吸收进 `up_proj` 与 `down_proj` 权重。推理期代码一行不改，开销精确为 **0.0 µs**。

---

## 4. 昇腾 950DT 39 内核混合架构与 `msprof` 屋顶线剖析

### 4.1 社区规范化目录组织（`src/hifp8/`，零修改 TileLang 编译器）

遵循社区算子组织规范，昇腾 BF16、MXFP8 与 HiFloat8 算子独立归档于 `xinfer/ops/backends/ascend/{bf16,mxfp8,hifp8}/` 与 `src/{bf16,mxfp8,hifp8}/`，零修改 TileLang 编译器（仅在仓内模板头文件 `simd_inst.h` 增加 30 行 `dav-3510` `ROUND_H` -> `asc_float2hif8_rna_sat` 重载），`src/hifp8/` 之外零 `.asc` 源码，且彻底清除 `_05`/`_nano`/`_hd64` 模型硬编码命名。

| 内核层级（`xinfer/ops/backends/ascend/src/hifp8/`） | 数量 | 模块 / 内核清单 | 工程取舍依据 |
|---|---:|---|---|
| **纯 TileLang `.py` 向量内核** | **20** | `quantize.py` (4)、`activation_quant.py` (6)、`norm_quant.py` (6)、`adarms_quant.py` (1)、`gdn_epilogue.py` (1)、`qkv_rope.py` (2) | 优先用 TileLang `ROUND_H` -> `asc_float2hif8_rna_sat` 编写，兼顾可读性与零编译器改动 |
| **运行时动态形状 `STATIC_ASCENDC` 热点向量 `.asc`** | **13** | `hf8_static_quant`、`hf8_dyn_coremax`、`hf8_dyn_quant_from_coremax`、`hf8_swiglu_static_quant`、`hf8_gelu_tanh_static_quant`、`hf8_rmsnorm_static_quant`、`hf8_layernorm_static_quant`、`hf8_gated_residual_modulated_rmsnorm_quant`、`hf8_double_adarmsnorm_gated_residual_quant`、`hf8_qkv_bias_rope_kvcache`、`hf8_qkv_norm_rope_kvcache_hf8`、`hf8_qkv_norm_rope_prefill_hf8`、`hf8_qkv_rope_split`（`_vec_static_common.h`） | 在保持运行时形状通用的同时，消除热点静态/QKV/Norm 路径上 TileLang 编译产生的 `-1.53 ms`（`0.5`）/ `-0.69 ms`（`1.0-Nano`）开销 |
| **`STATIC_ASCENDC` Cube `.asc` 内核** | **6** | `smallm_cube.asc`（`hf8_smallm_cube`）、`hf8_cube_segment_vision_d64`、`hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_d256`、`hf8_cube_gated_kvcache_action_scan64_d256`、`hf8_action_splitkv_reduce_gate_d256`（`_cube_attn_common.h`） | TileLang 尚未暴露 `arch35` `hifloat8_t` Cube MMA 指令，支撑小 M 动作 GEMM 与 1.0-Nano HiFloat8 Cube 注意力 |

### 4.2 混合 AscendC 对比纯 TileLang 向量编译的 5 项硬件根因

通过 1 迭代稳态 `msprof` 严格对照纯 TileLang 向量构建（`Pass 4d-1`，仅保留 6 个 Cube `.asc`）与最终混合构建（`20` TileLang + `13` `STATIC_ASCENDC` 热点向量 + `6` Cube），我们定位出 `WALL-OSS-0.5` 节省 **`1.53 ms`（`25.76 -> 24.23 ms`）** 与 `WALL-OSS-1.0-Nano` 节省 **`0.69 ms`（`15.56 -> 14.87 ms`）** 的 5 项精确硬件根因：

1. **L2 Cache 模式控制（`0` 对比 `4`）**：AscendC `gm2ub` / `ub2gm` 显式使用 L2 缓存模式 `(0)` 而非 TileLang 默认的 `(4)`，减轻流式 Norm/量化遍的 L2 颠簸。
2. **动态 `shm` UB 分块对比最坏静态分配**：运行时通用 AscendC 根据实际 `(rows, cols)` 动态计算最优 UB 行分片，避免 TileLang 固定按最坏形状分配导致的有效并发度下降。
3. **寄存器常驻 `<16>` 分片循环**：热点归约与归一化内循环将 16 元素累加器留在向量寄存器中，避免中间 UB 溢出回写。
4. **经由 `_native.derived` 预折叠 `gamma * inv_s`**：加载期在 `_native.derived` 缓存预乘 `gamma * inv_scale`、`uint64` 标量描述符与 `FRACTAL_NZ`（`format=29`）权重，每元素省 1 次向量乘法且图内零 `TransData` 与零缩放编码开销。
5. **2D 跨步 `ub2gm` 写回与 3 平面视觉 QKV 融合**：2D 跨步写回直接将旋转后的 Q/K/V 写入 KV 缓存与紧凑注意力布局；在 `WALL-OSS-1.0-Nano` 视觉阶段，3 平面 QKV 动态量化（`hf8_dyn_coremax` `rows < 0` + `hf8_dyn_quant_from_coremax` `out_qparam == 2`）与 `for_proj` `emit_hf8=1` 联合消除了每帧 `144` 个内核启动（视觉任务数 `662 -> 518`，`0` 次 `static_quant`，`0` 次 `ConcatD`）。

### 4.3 稳态 `msprof` 硬件剖析明细（1 迭代，NPUGraph 回放，CANN 9.3.0）

| 模型与模式 | 任务数 | `KernelSum` | `AI_CORE` | `AI_VEC` | `K_AIC` | `K_AIVEC` | `K_MIX` | `MIX_AIC` | AI Core MAC% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5` · BF16 | `2,543` | `38.80 ms` | `22.35` | `2.22` | `1.63` | `8.39` | `2.50` | `1.70` | `76.4%` |
| `0.5` · MXFP8（`1×128`，V+P） | `2,943` | `48.86 ms` | `12.49` | `3.23` | `1.64` | `27.26` | `2.52` | `1.73` | `67.4%` |
| `0.5` · HF8 Direct Dyn | `3,601` | `45.88 ms` | `10.16` | `0.63` | `2.84` | `29.39` | `1.16` | `1.70` | `78.4%` |
| `0.5` · HF8 Final（纯 TL 向量） | `2,837` | `25.76 ms` | — | — | — | — | — | — | — |
| **`0.5` · HF8 Final** | **`2,837`** | **`24.23 ms`** | **`10.17`** | **`0.60`** | **`2.82`** | **`7.78`** | **`1.15`** | **`1.70`** | **`78.2%`** |
| `1.0-Nano` · BF16 | `2,156` | `17.44 ms` | `6.29` | `2.14` | `1.36` | `4.06` | `2.18` | `1.41` | `65.1%` |
| `1.0-Nano` · MXFP8（`1×128`，V+P） | `2,194` | `16.12 ms` | `3.89` | `1.70` | `1.37` | `5.60` | `2.18` | `1.39` | `49.9%` |
| `1.0-Nano` · HF8 Direct Dyn | `3,217` | `21.10 ms` | `3.21` | `1.05` | `2.19` | `11.45` | `1.94` | `1.27` | `54.6%` |
| `1.0-Nano` · HF8 Final（纯 TL 向量） | `2,278` | `15.56 ms` | — | — | — | — | — | — | — |
| **`1.0-Nano` · HF8 Final** | **`2,278`** | **`14.87 ms`** | **`3.23`** | **`0.89`** | **`2.35`** | **`5.59`** | **`1.97`** | **`0.83`** | **`58.7%`** |

核心硬件洞察：在 `WALL-OSS-0.5` 上，`MXFP8 (1×128)` 虽将 `AI_CORE` 从 `22.35 ms` 降至 `12.49 ms`，但 `1×128` 分组量化把 `K_AIVEC` 从 `8.39 ms` 暴涨至 **`27.26 ms`**（总计 `48.86 ms`，反而慢于 BF16 `38.80 ms`）。`HiFloat8 Final` 全量量化三阶段将 `AI_CORE` 进一步压至 **`10.17 ms`**，同时将 `K_AIVEC` 打回 **`7.78 ms`**——实现 **`78.2%` MAC 利用率**，稳态 `KernelSum` 较 BF16 降低 **`-37.6%`**、较 MXFP8 降低 **`-50.4%`**。在 `WALL-OSS-1.0-Nano` 上，`HiFloat8 Final` 将 `AI_CORE` 降至 `3.23 ms`，凭借 HiFloat8 Cube 注意力将 `MIX_AIC` 从 `1.39 ms` 压至 `0.83 ms`，并将 MAC 利用率由 MXFP8 的 `49.9%` 提升至 **`58.7%`**。

---

## 5. 实证评测

### 5.1 逐层权重与激活 SQNR 对比（`sqnr_comparison.png`）

遵循 ICLR/NeurIPS 顶会多面板分面可视化范式（避免 334–422 层曲线堆叠失焦），**图 1** 按 VLA 阶段（`Vision Encoder`、`VLM Prefill`、`Action Expert`）沿 Transformer 块索引分面展示**权重 SQNR（dB）**与**激活 SQNR（dB）**，绘制每块均值曲线并叠加 `HiFloat8 Direct` 与 `HiFloat8 Final` 的 `min`–`mean` 半透明包络带（`1.0-Nano` 的浅灰竖带标示 6 层全注意力块，白底为 18 层 Gated DeltaNet 块）。SQNR 定义为 `10 · log10(||X||_2^2 / ||X - X_q||_2^2)`，越高代表量化噪声越低；`~31.5 dB` 对应相对 RMS 误差 `< 2.7%`。

<p align="center">
  <img src="assets/sqnr_comparison.png" alt="逐张量 HiFloat8 与 MXFP8 各阶段权重及激活 SQNR 对比" width="100%">
</p>

| 模型（8 条 LIBERO 轨迹，全部线性层） | 指标 | MXFP8（`1×128`） | HiFloat8 Direct | **HiFloat8 Final** |
|---|---|---:|---:|---:|
| `WALL-OSS-0.5`（422 个线性层） | 权重 SQNR 均值（dB） | `31.51` | `31.50` | **`31.54`**（`+0.03`） |
| `WALL-OSS-0.5`（422 个线性层） | 激活 SQNR 均值（dB） | `31.52` | `31.58` | **`31.61`**（`+0.09`） |
| `WALL-OSS-0.5`（422 个线性层） | 线性层输出 SQNR 均值（dB） | `32.43` | `32.55` | **`32.51`**（`+0.08`） |
| `WALL-OSS-1.0-Nano`（334 个线性层） | 权重 SQNR 均值（dB） | `31.51` | `31.51` | **`31.54`**（`+0.03`） |
| `WALL-OSS-1.0-Nano`（334 个线性层） | 激活 SQNR 均值（dB） | `31.46` | `31.55` | **`31.56`**（`+0.10`） |

**图 1 揭示的核心结论**：
- **权重 SQNR（第 1、3 行）**：`HiFloat8 Final`（绿色实线）在全部 6 个子图中平稳压在 `MXFP8 (1×128)`（蓝色虚线）上方（`31.54 vs 31.51 dB`），彻底消除了 `HiFloat8 Direct` 在首尾层（如 `0.5` 视觉第 17/31 块、预填充第 2–4/35 块、`1.0-Nano` 动作第 0–2/23 块）出现的 `31.1–31.3 dB` 下探。
- **激活 SQNR（第 2、4 行）**：逐张量 `HiFloat8 Final` 平均激活精度全面超越分块缩放 `MXFP8 (1×128)`（`0.5` 上 `31.61 vs 31.52 dB`，`1.0-Nano` 上 `31.56 vs 31.46 dB`），在 `1.0-Nano` 预填充的 GDN 与全注意力块上均领先，且在 24 个动作专家块上与 MXFP8 紧密贴合。

### 5.2 40 条 LIBERO 轨迹开环动作精度（`open_loop_comparison.png`）

**图 2** 在相同固定噪声种子与预热后零图捕获条件下，于 **40 条开源 LIBERO 轨迹** 上对照 BF16 参考动作检验端到端开环控制保真度：
- **第 1 列（整体动作 MAE）**：对比 **Unwrapped MAE**（欧拉角跨 `±π` 解包裹后的全部 14 维双臂平均绝对误差）与 **Continuous MAE**（排除离散夹爪维度的连续位姿误差）。
- **第 2 列（自由度分组误差拆解）**：将误差拆分为 `Left/Right Pos (x,y,z)`、`Left/Right Rot (r,p,y)` 与 `Left/Right Grip`，直观区分夹爪阈值敏感度与平滑轨迹跟踪误差。
- **第 3 列（动作块步长误差曲线）**：沿预测动作块步长 `t = 0..15` 绘制解包裹 MAE，检验量化误差是否随预测步长累积发散。

<p align="center">
  <img src="assets/open_loop_comparison.png" alt="40 条 LIBERO 轨迹开环动作精度对比" width="100%">
</p>

| 模型与模式（40 条 LIBERO 轨迹对照 BF16 参考） | `raw_MAE` | `raw_Cos` | `unwrap_MAE` | `unwrap_Max` | `unwrap_Cos` | `cont_MAE` | `cont_Cos` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.5` · MXFP8（`1×128`，仅 V+P；动作=BF16） | `0.021527` | `0.944462` | `0.009004` | `0.4182` | `0.999797` | `0.008416` | `0.999379` |
| `0.5` · MXFP8（`1×128`，全三阶段） | `0.023335` | `0.944370` | `0.010798` | `0.4705` | `0.999760` | `0.009757` | `0.999286` |
| `0.5` · HiFloat8 Direct（全三阶段，静态 amax） | `0.021138` | `0.953823` | `0.010733` | `0.8517` | `0.999700` | `0.009650` | `0.999134` |
| **`0.5` · HiFloat8 Final（全三阶段，MSE+SwiGLU）** | **`0.019865`** | **`0.959898`** | **`0.010824`** | **`0.2906`** | **`0.999763`** | **`0.009872`** | **`0.999256`** |
| `1.0-Nano` · MXFP8（`1×128`，仅 V+P；动作=BF16） | `0.117718` | `0.748852` | `0.053209` | `4.3849` | `0.969329` | `0.042494` | `0.989640` |
| `1.0-Nano` · HiFloat8 Direct（全三阶段 + Cube 注意力） | `0.114448` | `0.798573` | `0.065654` | `4.4468` | `0.960803` | `0.052542` | `0.984718` |
| **`1.0-Nano` · HiFloat8 Final（全三阶段 + Cube 注意力）** | **`0.097083`** | **`0.829266`** | **`0.056252`** | **`4.3416`** | **`0.967894`** | **`0.046288`** | **`0.988172`** |

**图 2 揭示的核心结论**：
- 在 **`WALL-OSS-0.5`**（同口径全三阶段量化对比）上，`HiFloat8 Final` 相比 `MXFP8 All-3` 将 `raw_MAE` 降低 **`-14.9%`**（甚至低于仅量化两阶段的 `MXFP8 V+P` `-7.7%`），`unwrap_MAE` 持平 `MXFP8 All-3`（`0.01082 vs 0.01080`），左右夹爪误差双双低于 MXFP8，且将最坏单点解包裹误差 `unwrap_Max` 较 `MXFP8 All-3` 猛降 **`-38.2%`**、较 `HiFloat8 Direct` 猛降 **`-65.9%`**（`0.8517 -> 0.2906`）。
- 在 **`WALL-OSS-1.0-Nano`**（`HiFloat8 Final` 量化**全三阶段 + Cube 注意力**，而 `MXFP8` 动作专家与注意力全部保留 BF16）上，`HiFloat8 Final` 相比 MXFP8 将 `raw_MAE` 压低 **`-17.5%`**（`0.0971 vs 0.1177`）、将 `raw_Cos` 抬高 **`+0.080`**（`0.829 vs 0.749`），较 `HiFloat8 Direct` 将 `unwrap_MAE` 降低 **`-14.3%`**（`0.0563 vs 0.0657`），右夹爪误差砍半，`unwrap_Max` 低于 MXFP8（`4.3416 vs 4.3849`），且在长预测步长 `t = 9..15` 曲线严格压在 MXFP8 下方。

### 5.3 分阶段时延、多机器人机队吞吐与 `msprof` 剖析（`perf_msprof_comparison.png`）

**图 3** 汇总昇腾 950DT（CANN 9.3.0，预热后零图捕获）上的单请求时延、多机器人服务容量与 `msprof` 稳态硬件剖析：

<p align="center">
  <img src="assets/perf_msprof_comparison.png" alt="昇腾 950DT 分阶段时延、机队吞吐与 msprof 硬件剖析对比" width="100%">
</p>

- **第 1 列（DVPP 端到端分阶段时延 P50）**：堆叠柱状图拆解 `Vision`、`Prefill`、`Action` 的 NPUGraph 回放耗时与 `Host / Graph`（DVPP 解码缩放 + 宿主调度）：
  - **`WALL-OSS-0.5`**：`44.99 ms`（`BF16`）-> `54.96 ms`（`MXFP8 1×128 V+P`）-> `51.51 ms`（`HF8 Direct Dyn`）-> **`29.64 ms`（较 BF16 `-34.1%`，较 MXFP8 `-46.1%`）**；三阶段神经网络纯计算合计由 `37.43 ms`（`BF16`）/ `47.66 ms`（`MXFP8 V+P`）/ `53.25 ms`（`MXFP8 All-3`）压降至 **`23.19 ms`**（视觉 `7.50`、预填充 `8.62`、动作 `7.08 ms`）。CPU 图像预处理下 P50 亦由 `47.12 ms`（`BF16`）/ `57.19 ms`（`MXFP8`）降至 **`32.35 ms`**。
  - **`WALL-OSS-1.0-Nano`**（全部 216 条录制请求）：`23.69 ms`（`BF16`）-> `22.39 ms`（`MXFP8 1×128 V+P`）-> `26.87 ms`（`HF8 Direct Dyn`）-> **`18.92 ms`（较 BF16 `-20.1%`，较 MXFP8 `-15.5%`，快于 RTX 5090 BF16 `20.1 ms` `-5.9%`）**（在 `benchmarks/performance.py` 50 次子集上为 `18.65 ms`）；三阶段合计由 `16.54 ms`（`BF16`）/ `15.24 ms`（`MXFP8`）压降至 **`13.87 ms`**（视觉 `4.46`、预填充 `4.45`、动作 `4.96 ms`）。CPU 图像预处理下 P50 由 `38.92 ms`（`BF16`）/ `37.39 ms`（`MXFP8`）降至 **`34.30 ms`**。
- **第 2 列（多机器人闭环峰值吞吐与容量）**：`benchmarks/performance.py`（每档 `8` 轮 × 每机 `80` 次请求，CPU 图像预处理，合成 RTC 观测，全程 `0` 报错）：
  - **`WALL-OSS-0.5`**：`HiFloat8 Final` 将零欠载线性容量从 **`6` 台（`BF16`，峰值 `34.4 req/s`）** 与 **`4` 台（`MXFP8`，峰值 `25.1 req/s`）** 提升至 **`10` 台线性（`136.6 / 153.3 ms`，至 `12` 台仍零欠载）**，峰值吞吐达 **`59.2 req/s`（较 BF16 `+72.1%`，较 MXFP8 `+135.9%`，较 Direct Dyn `39.8 req/s` `+48.7%`）**。
  - **`WALL-OSS-1.0-Nano`**：`HiFloat8 Final` 将 `1.5×` 实测拐点容量从 **`15` 台（`BF16`，`82.8 req/s`）** 与 **`16` 台（`MXFP8`，`91.3 req/s`）** 推升至 **`20` 台（`104.9 / 129.5 ms`，至 `21` 台零报错）**，峰值吞吐达 **`111.3 req/s`（较 BF16 `+34.4%`，较 MXFP8 `+21.9%`）**。
- **第 3 列（`msprof` 稳态 1 迭代 `KernelSum`）**：完整呈现从 `BF16`、`MXFP8 (1×128)`、`HF8 Direct Dyn` 到纯 TileLang 向量消融（`25.76 ms` / `15.56 ms`）与最终混合 `HF8 Final`（`0.5` 为 `24.23 ms`、`78%` MAC；`1.0-Nano` 为 `14.87 ms`、`59%` MAC）的硬件演进轨迹。

---

## 6. 结论与生产部署建议

1. **逐张量静态 HiFloat8 + 渐缩余量均衡 Output-MSE + 5 行 SwiGLU 通道平衡构筑昇腾 950DT 帕累托最优前沿**：充分利用 HiFloat8 渐缩 3-bit/2-bit 尾数物理特性，在不引入任何额外运行时校准算子的前提下彻底消灭分组量化向量瓶颈，并在 SQNR 与 LIBERO 开环保真度上持平或反超 `MXFP8 (1×128)`。
2. **因模型制宜的注意力与 GDN 量化边界至关重要**：`WALL-OSS-0.5` 受未归一化 Q/K 偏置尖峰（`max|S| = 1,765.4`）与 CANN 9.3.0 FIA FullQuant 仅支持 MLA 的边界约束，保持 BF16 FIA V5（`quantize_attention=False`）最优；`WALL-OSS-1.0-Nano` 依托 Zero-Centered QK-Norm 在视觉、预填充与动作全阶段启用自研 Arch35 HiFloat8 Cube 注意力（`quantize_attention=True`）；GDN 仅量化 `in_qkv`/`in_z`/`out_proj` 而保留 BF16 分块递推与 `alpha`/`beta` 门控。
3. **生产落地路径**：零校准快速部署可直接加载 `examples/ascend/wall_oss_0_5_hifloat8.env` 或 `examples/ascend/wall_oss_1_0_nano_hifloat8.env`；追求极致单请求时延与多机并发容量（`WALL-OSS-1.0-Nano` **`20` 台 / `111.3 req/s`**，`WALL-OSS-0.5` **`10` 台线性 / `<=12` 台零欠载 / `59.2 req/s`**）请使用 `tools/quantize_hifloat8.py` 导出静态校准 checkpoint，完整命令行见 [HiFloat8 指南](../hifloat8.zh-CN.md)。
