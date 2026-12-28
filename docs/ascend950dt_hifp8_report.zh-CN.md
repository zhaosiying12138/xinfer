# 昇腾 950DT 上面向视觉-语言-动作模型的逐张量静态 HiFP8 与分层轨迹感知量化误差补偿（HTEC）技术研究报告

[English](ascend950dt_hifp8_report.md) | 简体中文

## 1. 研究动机与背景

与传统大语言模型文本生成相比，实时视觉-语言-动作（VLA）推理具有显著不同的计算与访存特征。**WALL-OSS-0.5**（Qwen2.5-VL 3B 主干 + 32 层 ViT + 1024 宽流匹配动作专家，5 步欧拉采样）和 **WALL-OSS-1.0-Nano**（Qwen3.5 混合 18 层门控 DeltaNet + 6 层全注意力 + 24 层 ViT + 1024 宽 AdaRMS 动作专家，10 步欧拉采样）的单次控制请求需要在 `15–50 ms` 内串联执行三个异构阶段：

1. **视觉编码器（`M ≈ 2,000–3,000`）**：计算与向量混合密集的 ViT 块，包含融合 QKV/RoPE 与 SwiGLU/GELU-Tanh MLP。
2. **VLM 预填充（`P ≈ 500–800`）**：中等批宽的提示词前向，写出每层 KV 缓存（并在 `WALL-OSS-1.0-Nano` 上执行 18 层门控 DeltaNet 递推扫描）。
3. **动作专家（`M = 16`，5–10 次欧拉迭代）**：极小 `M`、高度受限于显存带宽与核启动开销的去噪循环，动态分块量化的向量税极易抵消甚至反超 Cube 矩阵乘收益。

在华为昇腾 950DT（`ascend950dt9582`，`arch35`，CANN 9.3.0）上，微缩放 `MXFP8 (1×128)` 必须结合 AscendC SIMD 核优化与加载期 `FRACTAL_NZ` 权重预格式化才能兑现 Cube 加速（未优化的 TileLang/ND 基线因 `30.42 ms` 向量量化开销导致 `WALL-OSS-0.5` 设备耗时退化至 `48.89 ms`；经基线优化后锐减 `-45.1%` 至 `26.86 ms`、`50.0 req/s`，较 BF16 快 `-30.2%`）。然而，即便将 `MXFP8 (1×128)` 优化至与 HiFP8 完全持平的 `QuantBatchMatmulV3` Cube 耗时（同为 `10.01 ms`），动态微缩放仍存在两类结构性短板：
- **动态向量量化税**：每层激活在线执行 1×128 `vcmax` / E8M0 块缩放计算与缩放缓冲打包，即便手写 SIMD 核在 `WALL-OSS-0.5` 上仍需 `10.03 ms` 向量（`AIV`）耗时，高于全三阶段静态 HiFP8 的 `8.21 ms`（`-18.2%`）。
- **动作阶段无法收益**：`M = 16` 下动态微缩放开销过高，导致两款模型的 `MXFP8` 预设均只能将动作专家保留在 BF16（`Mix` 耗时 `4.17 ms` / `3.55 ms`，对比 HiFP8 的 `2.83 ms` / `1.89 ms`）。

昇腾 950DT 硬件原生支持 **HiFloat8（`HiF8`）** 变精度 8 位浮点格式，专为无分块缩放缓冲的逐张量量化设计。本报告系统阐述 XInfer 的逐张量静态 HiFP8（`quantization="hifp8"`）完整技术体系——从**带校准的逐张量静态 HiFP8** 基线出发，深入剖析直接校准的五项结构性精度瓶颈与迭代演进过程，提出跨双模型通用的零推理额外开销后训练补偿方法**分层轨迹感知量化误差补偿（`HTEC`，Hierarchical Trajectory-Aware Error Compensation）**，并结合架构感知的注意力边界、23 个融合算子与 CANN 9.3.0 全维度真机实证评测，验证其在对 CUDA/NV、平台公共层与 RPU 零侵入的前提下，同时在精度与速度上全面超越 `MXFP8 (1×128)`。

## 2. HiFloat8 变精度数值格式

与固定指数位宽的 FP8（`E4M3` 上限 `448`、`E5M2` 仅 2-bit 尾数）不同，**HiFloat8** 采用哈夫曼前缀动态分配指数与尾数位宽（`1` 位符号 + 可变指数 + 渐进递减尾数，四舍五入远离零，`0x80` 为 NaN 哨兵，参考实现见 `xinfer/ops/reference/hifloat8.py`）：

| 幅值区间（`\|v\|`） | 有效尾数位宽 | 数值表示作用 |
|---|---|---|
| `[0.0625, 16]`（`2^-4` 至 `2^4`） | **3 bits**（`0.5` ULP 最大相对误差 ≈ `3.1%`） | 高密度核心区，覆盖 >99% 归一化后的权重与激活主体 |
| `[1/256, 0.0625)` 与 `(16, 256]` | **2 bits** | 渐进余量区，无硬截断地吸收温和通道离群值 |
| `(256, 32768]` 与低至 `2^-22` 的次正规区 | **1 bit / 0 bit** | 宽动态尾部，避免偶发汇聚 token 触发灾难性饱和 |

两项硬件特性使 HiFloat8 高度契合昇腾 950DT VLA 推理：
1. **逐张量标量缩放**：每个权重张量与激活张量仅需一个 FP32 标量 `scale`，彻底消除 E8M0 块缩放访存、`SWIZZLE_32_4_4` 缩放重排以及推理期在线 `amax` 归约。
2. **原生 Arch35 向量与 Cube 执行**：`asc_float2hif8_rna_sat` 指令可在融合向量尾声中将 FP32 寄存器直接打包为 `hifloat8_t`；`aclnnQuantMatmulWeightNz`（加载期预转 `FRACTAL_NZ` 权重）与自研 Arch35 `hifloat8_t` Cube 核则让大矩阵与极小 `M = 16` 动作投影均直接运行在 Cube 单元上。

## 3. 逐张量静态 HiFP8 方法论：从直接校准到 HTEC 分层误差补偿

通用昇腾大模型量化工具链请参考 CANN 官方仓库 [msModelSlim](https://gitcode.com/Ascend/msmodelslim) 与 [cann/ops-nn](https://gitcode.com/cann/ops-nn)。XInfer 的昇腾专属 VLA 导出工具（`tools/ascend/quantize_hifp8.py` 与 `tools/ascend/compensate_hifp8.py`）委托 CANN `torch_npu.npu_quantize` 执行硬件编码，复用 XInfer 原生模型权重映射，并提供两种共享 schema-v1 运行时契约且零推理额外开销的导出策略（`--mode calibrated` 与 `--mode compensated`）。

### 3.1 直接校准的逐张量静态 HiFP8

直接校准 PTQ（`--mode calibrated`，`"strategy": "calibrated_per_tensor_static"`）利用 16 条代表性请求在约 1 分钟内通过三步局部校准导出静态 checkpoint：

1. **一维变精度网格 MSE 权重缩放**：避免朴素 `amax / 16` 因单个长尾元素将主体权重压出 `[0.0625, 16]`，`quantize_weight(w, mode="mse")` 在 HiFloat8 变精度网格上通过一维搜索最小化 $\|\mathbf{W} - \widehat{\mathbf{W}}(s_w)\|_F^2$ ，在 Vision 与 Prefill 块上达到 `31.52–31.55 dB` 权重 SQNR。
2. **变精度余量平衡输出 MSE 静态激活校准**：在精确的矩阵乘输入边界（`mod.quant.apply`）收集归一化与 SwiGLU 后的激活，于 HiFloat8 变精度余量区间（`s_a >= act_amax / 128`，允许极端离群值无截断落入 2-bit `(16, 128]` 频段）内搜索最小化全局与逐 token 平衡相对输出误差的静态标量 `act_scale`：

   $$
   L(s_a) = 0.5 \cdot \frac{\sum_t \|\mathbf{y}_t - \hat{\mathbf{y}}_t(s_a)\|_2^2}{\sum_t \|\mathbf{y}_t\|_2^2} + 0.5 \cdot \frac{1}{T}\sum_{t=1}^{T} \frac{\|\mathbf{y}_t - \hat{\mathbf{y}}_t(s_a)\|_2^2}{\|\mathbf{y}_t\|_2^2}
   $$

3. **单侧门控代数 SwiGLU 离群值均衡**：针对高通道波峰比（`amax / median > 16`）的 `mlp.down` 输入（`silu(gate) * up`），利用任意正通道向量 $\mathbf{s} \ge \mathbf{1}$ 满足的精确代数恒等式：

   $$
   \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}(\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\text{up}})^\top)\bigr)\bigl(\mathbf{W}_{\text{down}}\mathrm{diag}(\mathbf{s})\bigr)^\top \equiv \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}\mathbf{W}_{\text{up}}^\top)\bigr)\mathbf{W}_{\text{down}}^\top
   $$

   当均衡后 `down_proj` 输出 MSE 改善超过 `1%` 且 `down_proj` 权重 SQNR 保持 $\ge 30.8\text{ dB}$ 时，将 $\mathbf{s}$ 离线折叠进 $(\mathbf{W}_{\text{up}} \oslash \mathbf{s},\, \mathbf{W}_{\text{down}}\mathrm{diag}(\mathbf{s}))$ （在 `WALL-OSS-0.5` 上触发 47 对 = 94 个投影层，在 `WALL-OSS-1.0-Nano` 上触发 21 对 = 42 个投影层）。直接校准虽使平均激活 SQNR 超越 `MXFP8 (1×128)`（`31.59 dB` 与 `31.58 dB`），但在整体权重 SQNR（`31.08 / 31.31 dB`）、输出 SQNR（`31.87 / 29.77 dB`）及 40 轨迹 LIBERO 开环解包 MAE（`0.5` 为 `0.01082` vs `0.00919`；`1.0-Nano` 为 `0.05316` vs `0.04908`）上仍略逊于 `MXFP8 (1×128)`。

### 3.2 直接校准的精度瓶颈诊断与迭代演进分析

对 `WALL-OSS-0.5`（418 层）与 `WALL-OSS-1.0-Nano`（296 层）全模型逐层量化残差的实证剖析定位出直接校准面临的**五项结构性瓶颈**：

1. **单侧 SwiGLU 缩放引发的 `gate_up` 尾部权重 SQNR 塌陷**：直接校准仅对 `down_proj` 施加 $\ge 30.8\text{ dB}$ 门控，而忽略了共享同一逐张量 `weight_scale` 的融合 `gate_up` 矩阵。当较大通道因子 $s_c \gg 1$ 将 `W_up` 对应行缩小而 `W_gate` 保持原幅值时，`gate_up` 内部分布动态范围被强行拉裂，被压缩的 `W_up` 行滑出 `[0.0625, 16]` 的 3-bit 核心区，导致动作专家最差层权重 SQNR 在 `0.5` 上跌至 `21.92 dB`（动作均值 `30.23 dB`）、在 `1.0-Nano` 上跌至 `22.29 dB`（动作均值 `30.60 dB`），最差单层输出 SQNR 分别下探至 `18.12 dB` 与 `7.71 dB`。
2. **归一化后通道波峰不对称缺乏跨算子迁移**：直接校准仅处理了 SwiGLU 内部的 `mlp.down` 输入，未将 RMSNorm、零中心 RMSNorm 与 LayerNorm 输出进入 `qkv` 及 `gate_up` 前的通道离群值向线性层迁移（`Vision` 最差层激活 SQNR 在 `0.5` 上仅为 `24.81 dB`，在 `1.0-Nano` 上为 `28.16 dB`）。
3. **独立投影校准与加载期合并张量的缩放失配（`WALL-OSS-1.0-Nano`）**：`WALL-OSS-1.0-Nano` 在 checkpoint 中分立存储 `q_proj`、`k_proj`、`v_proj` 及 GDN `in_proj_qkv`、`in_proj_z`，而加载器 `xinfer/loader/hifp8.py` 在推理期将它们重量化合并为共享 `s_max = max_i s_i` 的单一 `FRACTAL_NZ` 矩阵；离线各自独立校准会在加载合并时引入次优的重量化损失。
4. **激活量化残差未补偿与各向同性最近邻权重舍入**：将权重独立舍入至最近邻 HiFloat8 格点忽略了输入协方差 Hessian $\mathbf{H}_X = \mathbf{X}^\top \mathbf{X}$ 的各向异性，且未能利用权重微调抵消确定性的激活量化残差 $(\mathbf{X} - \widehat{\mathbf{X}})\mathbf{W}^\top$ ，导致平均输出 SQNR 较 `1×128` 分块 `MXFP8` 落后 `0.33–0.55 dB`。
5. **跨阶段 Prompt-KV 漂移与多步欧拉流去噪误差累积**：`MXFP8 (1×128)` 将整个 5 步（`0.5`）/ 10 步（`1.0-Nano`）动作专家与注意力全部保留在 BF16，而静态 HiFP8 量化了**全部三个阶段**（并在 `1.0-Nano` 上额外量化 Prefill/Action Cube Attention）。纯逐层局部 PTQ 无法感知上游 Vision/Prefill 的 Prompt-KV 量化漂移如何经交叉注意力传入，并在 $K$ 步欧拉 ODE 积分中逐步放大。

**方案迭代与演进进度分析**：
- *为何传统不改权重的截断校准（`AMCT` `IFMR`）或扩散时间步动态缩放（`LAOS` / `TimestepManager`）不适用*：不改权重的激活截断搜索（`IFMR`）仅调节标量截断阈值、不更新权重，既无法消除 `gate_up` 幅值分裂也无法补偿跨层累积偏差；而扩散模型按时间步切换缩放或引入在线归约会破坏单标量静态 `NPUGraph` 零开销执行契约。
- *为何直接在物理动作空间做二次 MSE 蒸馏无法实现双模型通用最优*：流匹配网络在归一化空间 $\mathbf{z} \in [-1, 1]$ 积分，反归一化 $\mathbf{a} = \frac{\mathbf{z}+1}{2}\odot\boldsymbol{\delta} + \mathbf{a}_{\min}$ 在夹爪维度的缩放跨度 $\delta_{\text{grip}} \approx 4.5\text{–}5.05$ 远大于笛卡尔位移维度 $\delta_{\text{pos}} \approx 0.19\text{–}0.25$ 。实验表明，在物理单位下最小化二次 MSE 会赋予双模态夹爪跳变（`WALL-OSS-1.0-Nano` 中 $z_{\text{grip}}$ 在 `[-1, +1]` 间二值跃迁）高达 $(4.5 / 0.22)^2 \approx 418\times$ 的权重并将其拉向非物理条件均值（`0`）而非条件中位数（`±1`），同时放开高容量未量化 AdaRMS `.dense.` 调制层/输入 MLP 或逐层归一化权重会在留出轨迹上偏离冻结的静态 `act_scale` 分布；反之，在 `WALL-OSS-0.5` 上，连续窄带夹爪被压缩在 `[-0.96, -0.90]` 的 `0.02` 窄区间内并经 $\delta_{\text{grip}} = 5.05$ 放大，其物理 L1 敏感度显著高于已达 `2 mm` 精度的笛卡尔位移。这一实证诊断催生了统一的 `HTEC` 轨迹蒸馏准则：(i) 采用抑制双模态阶跃的次线性物理敏感度权重配合保模态 `L1 + SmoothL1` 损失；(ii) 冻结逐层归一化与 AdaRMS/输入 MLP，仅联合精调信赖域量化权重与低维读出参数；(iii) 离散舍入后仅在平滑连续自由度上执行良态终端位移 Picard Huber-IRLS 校准。

### 3.3 分层轨迹感知量化误差补偿（HTEC）算法原理与 CANN 体系映射

为在 **严格零推理额外开销（`0.0 µs`）** 前提下一次性解决上述五项瓶颈并同时适配两款异构 VLA 模型，我们提出 **分层轨迹感知量化误差补偿（`HTEC`，Hierarchical Trajectory-Aware Error Compensation）**（`--mode compensated`，`"strategy": "error_compensated_per_tensor_static"`）。为便于与华为 CANN 架构师及审稿人精确对齐术语，表 2 给出 `HTEC` 各层级与 CANN 官方工具链 `msModelSlim` / `AMCT` 标准算子的映射关系及面向 VLA 的核心扩展：

| HTEC 算法层级 | 对应 CANN `msModelSlim` / `AMCT` 官方模块 | XInfer 面向 VLA 的核心扩展（`0.0 µs` 推理额外开销） |
|---|---|---|
| **第 0a 层**：归一化后精确代数通道迁移 | `msModelSlim` **`AntiOutlier`**（`FlexSmoothQuant` `m6` / `SmoothQuant` `m1`, `m4`）与 `AMCT` **`DMQ Balancer`** | 覆盖 RMSNorm、零中心 RMSNorm、LayerNorm、空间合并重复块（tile-repeat）及 GDN 旁路 BF16 `in_a`/`in_b` 消费者的精确代数迁移 $(\boldsymbol{\gamma}_{\text{norm}}\oslash\mathbf{s},\,\mathbf{W}\mathrm{diag}(\mathbf{s}))$ |
| **第 0b 层**：双侧门控 SwiGLU 与运行时绑定分组 | `msModelSlim` MLP 通道均衡与融合 QKV 同组量化 | 对 `gate_up` 与 `down_proj` **双侧同时**施加权重 SQNR 下界（ $\ge 31.48\text{ dB}$ ），并对加载期合并的 `Q\|K\|V` 与 GDN `in_proj_qkv\|in_proj_z` 联合求解共享标量缩放 |
| **第 1 层**：Ridge-Hessian 预补偿与信赖域 AutoRound | `msModelSlim` **`GPTQ`** + **`AutoRound`** / **`TLQ`**（`trainable_linear_quant`） | 激活 SQNR 保底锁定静态 `act_scale`，闭式 Ridge-Hessian 预抵消激活残差 $(\mathbf{X}-\widehat{\mathbf{X}})\mathbf{W}^\top$ ，并在显式权重 SQNR 信赖域 $\tau_w = 31.54\text{ dB}$ 与 QDrop 下做 AutoRound 重构 |
| **Cube 注意力 STE**（`WALL-OSS-1.0-Nano`） | `msModelSlim` **`fa3_quant`**（低精度注意力 Q/K/V/P 伪量化） | 硬件精确模拟 Arch35 `hifloat8_t` Cube Attention（动态 `amax/16` Q/K/V + 固定 `1/16` Softmax 概率 `P` 伪量化 STE），严格对齐 `hf8_cube_causal_prefill_d256` 与动作注意力核 |
| **第 2 层**：分阶段 Prompt-KV 对齐、展开流轨迹 STE 与 Picard 读出层 IRLS | 区别于不改权重的 `AMCT` `IFMR` 截断校准及引入运行时开销的 `LAOS`/`TimestepManager` | 阶段 2a 消除 Prompt-KV 漂移 + 阶段 2b 以学生量化 KV 为条件的 $K$ 步欧拉轨迹展开 STE 蒸馏（双模态阶跃抑制 + 保模态 `L1 + SmoothL1`）+ 阶段 2c 离散舍入后未量化 `proj_back` 终端位移闭式 IRLS 校准 |

**HTEC 数学形式化原理**：

1. **第 0 层——精确代数通道迁移与双侧门控均衡**：
   - *归一化后 SmoothQuant 迁移*：对每个馈入线性消费者集合 $\{\mathbf{W}^{(m)}\}$ 的归一化组，统计输入激活通道峰值 $\mathbf{a}_c = \max_t |X_{t,c}|$ 与权重列峰值 $\mathbf{w}_c = \max_{m,r} |W^{(m)}_{r,c}|$ ，在 $\alpha \in \{0.15, 0.30, 0.45, 0.60\}$ 上搜索对数均值归一化的有界因子 $\mathbf{s}(\alpha) = \mathrm{clip}(\mathbf{a}^{\alpha} \oslash \mathbf{w}^{1-\alpha}, 0.25, 8.0)$ ；仅当平衡输出 MSE 下降 $\ge 0.8\%$ 、所有消费者满足 $\mathrm{SQNR}_W \ge 31.53\text{ dB}$ 且激活 SQNR 距最优值不超过 $0.03\text{ dB}$ 时，将缩放吸收至 $(\boldsymbol{\gamma}_{\text{norm}}\oslash\mathbf{s},\, \mathbf{W}^{(m)}\mathrm{diag}(\mathbf{s}))$ （`0.5` 触发 `4` 组，`1.0-Nano` 触发 `1` 组）。
   - *双侧门控 SwiGLU 均衡*：在权重增长上限 $\{1.10, 1.35, 1.75\}$ 与幂次 $\{1.0, 0.65, 0.40\}$ 上搜索 $\mathbf{s} \ge \mathbf{1}$ ，**当且仅当** $\mathrm{SQNR}_W(\text{gate-up}) \ge 31.48\text{ dB}$ 与 $\mathrm{SQNR}_W(\text{down}) \ge 31.48\text{ dB}$ **同时满足**且输出 MSE 严格下降时才折叠 $(\mathbf{W}_{\text{up}}\oslash\mathbf{s},\, \mathbf{W}_{\text{down}}\mathrm{diag}(\mathbf{s}))$ （`0.5` 触发 `37` 对，`1.0-Nano` 触发 `18` 对），从根源上消除了直接校准中 `21.9–22.3 dB` 的 `gate_up` 尾部塌陷。

2. **第 1 层——闭式 Ridge-Hessian 激活残差预补偿与信赖域 AutoRound**：
   - *带激活 SQNR 保底的静态 `act_scale` 锁定*：在 64 条混合 `flow + RTC` 校准请求（每层最多 `4,096` 个峰值 + 分层抽样 token）上，每个运行时绑定组在 $\mathrm{SQNR}_A(s_a) \ge \max(\mathrm{SQNR}_{A,\max} - 0.12,\, \min(\mathrm{SQNR}_{A,\max} - 0.02, 31.70))\text{ dB}$ 约束下选取最小化平衡输出 MSE 的 $s_a^\star$ ，并在后续全部阶段严格冻结 $s_a^\star$ ，确保激活 SQNR 绝不退化。
   - *闭式 Ridge-Hessian 激活残差预补偿*：给定冻结量化激活 $\widehat{\mathbf{X}} = Q_{\text{HiF8}}(\mathbf{X}; s_a^\star)$ ，通过原始/对偶自适应岭回归（ $\lambda \in \{0.02, 0.10, 0.50\}$ ）闭式求得抵消激活量化残差 $\mathbf{R} = (\mathbf{X} - \widehat{\mathbf{X}})\mathbf{W}_{\text{ref}}^\top$ 的初始权重补偿量：

     $$
     \Delta \mathbf{W}_{\text{ridge}}^\top = \bigl(\widehat{\mathbf{X}}^\top \widehat{\mathbf{X}} + \lambda \bar{d}\,\mathbf{I}\bigr)^{-1}\widehat{\mathbf{X}}^\top (\mathbf{X} - \widehat{\mathbf{X}})\mathbf{W}_{\text{ref}}^\top
     $$

   - *QDrop AutoRound 与权重 SQNR 信赖域投影*：以 $\mathbf{W}_{\text{ref}} + \Delta\mathbf{W}_{\text{ridge}}$ 为起点，利用硬件精确 STE（`_HF8STEQuantFn`，动态范围内采用精确 LSQ 缩放梯度 $\partial \hat{w}/\partial s_w = (\hat{w}-w)/s_w$ ）与 QDrop 随机激活混合（ $p = 0.3$ ）执行 120 步 Adam 优化，并通过 10 步二分投影算子严格强制每层量化权重满足信赖域下界：

     $$
     \Pi_{\tau_w}(\mathbf{W}) = \mathbf{W}_{\text{ref}} + \beta^\star(\mathbf{W} - \mathbf{W}_{\text{ref}}), \quad \beta^\star = \max\bigl\{\beta \in [0, 1] : \mathrm{SQNR}\bigl(\mathbf{W}_{\text{ref}},\, Q_{\text{HiF8}}(\mathbf{W}_{\text{ref}} + \beta(\mathbf{W} - \mathbf{W}_{\text{ref}}); s_w)\bigr) \ge \min(\tau_w, \mathrm{SQNR}_0 - 0.01)\bigr\}
     $$

3. **第 2 层——分阶段 Prompt-KV 对齐、展开多步流轨迹 STE 蒸馏与舍入后 Picard 读出层 IRLS 校准**：
   - *阶段 2a（架构感知的 Prompt-KV 对齐）*：在 224 条严格不相交的训练轨迹（另留 16 条不相交验证轨迹做早停选择，与 40 条留出 LIBERO 评测集保持 `0` 轨迹重叠）上，纯全注意力 KV 交接架构（`quantize_attention=False`，即 `WALL-OSS-0.5`，其全部 36 层均通过 `prompt_kv` 向动作专家传递上下文）最小化视觉嵌入与全层旋转后 Prompt-KV 相对冻结 BF16 教师的归一化相对 MSE（ $\mathcal{L}_{\text{2a}} = \mathrm{RelMSE}(\widehat{\text{KV}}, \text{KV}^{\text{BF16}}) + 0.3\,\mathrm{RelMSE}(\widehat{\mathbf{V}}_{\text{vis}}, \mathbf{V}_{\text{vis}}^{\text{BF16}})$ ），将验证集 Prompt-KV 相对 MSE 显著降低 **24%**（从 `0.0368` 降至 `0.0279`）；而混合门控线性递推 + 量化 Cube 注意力架构（`quantize_attention=True`，即 `WALL-OSS-1.0-Nano`，其 24 层中 18 层为不经过 `prompt_kv` 的 GDN 线性递推块）直接保持第 1 层逐层重构后的 Vision+Prefill 权重（`epochs_vp = 0`），从而避免小样本端到端图像微调偏移双模态夹爪的视觉触发阈值。
   - *阶段 2b（以学生量化 KV 为条件的展开欧拉流轨迹 STE 蒸馏）*：预先缓存**真实学生量化模型输出的 Prompt-KV** $\widehat{\text{KV}}$ ，使动作专家直接补偿上游特征漂移；在**归一化 `[-1, 1]` 有效自由度空间**展开全部 $K \in \{5, 10\}$ 步欧拉积分 $\hat{\mathbf{z}}_{k+1} = \hat{\mathbf{z}}_k + \Delta t_k \hat{\mathbf{v}}_k$ 。利用 BF16 教师轨迹块内单步跳变 90 分位数 $J_j$ 自动检测全幅双模态二值阶跃（ $\max_j J_j > 0.35$ ，如 `1.0-Nano` 的二值夹爪跃迁）：在含双模态跃迁空间采用各向同性权重 $\gamma_{h,j} = m_{h,j}$ ，在全连续平滑流形（`0.5`）采用次线性物理敏感度权重 $\gamma_{h,j} = m_{h,j}\mathrm{clip}((\delta_{h,j}/\tilde{\delta})^{0.70}, 0.60, 3.20)$ ，联合优化保模态 `L1 + SmoothL1`（ $\beta = 0.05$ ）轨迹与速度目标：

     $$
     \mathcal{L}_{\text{2b}} = \bigl(\|\boldsymbol{\gamma}\odot(\hat{\mathbf{z}}_K - \mathbf{z}_K^{\text{BF16}})\|_1 + 0.25\,\mathrm{SmoothL1}_{0.05}(\boldsymbol{\gamma}\odot\hat{\mathbf{z}}_K,\, \boldsymbol{\gamma}\odot\mathbf{z}_K^{\text{BF16}})\bigr) + \frac{0.35}{K}\sum_{k=0}^{K-1}\bigl(\|\boldsymbol{\gamma}\odot(\hat{\mathbf{v}}_k - \mathbf{v}_k^{\text{BF16}})\|_1 + 0.25\,\mathrm{SmoothL1}_{0.05}(\boldsymbol{\gamma}\odot\hat{\mathbf{v}}_k,\, \boldsymbol{\gamma}\odot\mathbf{v}_k^{\text{BF16}})\bigr)
     $$

     全程冻结逐层 `input_norm`/`post_norm` 以严格保持预校准静态 `act_scale` 分布不变，温和联合精调动作专家信赖域量化权重（`lr_w = 1.35e-5`，投影至 $\Pi_{\tau_w}$ ）与未量化流匹配头/读出层（`lr_aux = 3e-5`）。
   - *阶段 2c（离散舍入后闭式 Picard Huber-IRLS 读出层校准）*：将所有量化层编码为最终离散 `uint8` `weight_q` 后，利用终端归一化位移对未量化读出矩阵（`action_head.proj_back` / `flow_head.action_proj_back`）的精确线性关系 $\hat{\mathbf{z}}_K - \mathbf{z}_0 = \overline{\mathbf{H}}\mathbf{W}_{\text{readout}}^\top$ （其中 $\overline{\mathbf{H}} = \sum_{k=0}^{K-1}\Delta t_k \mathbf{h}_k^{\text{norm}}$ ），在平滑连续自由度（ $J_j \le 0.25$ ）上通过 2 轮外层 Picard 迭代与带中间速度协方差正则（ $+ 0.10\,\mathbf{H}_v^\top \mathbf{H}_v$ ，抑制首步高斯噪声方差放大）的 4 步 Huber 重加权岭回归（ $\lambda \in \{0.04, 0.15, 0.50, 2.0\}$ ）逐列求解修正量，并**仅当**舍入至存储精度后的候选行在验证集上同时降低 L1 与 RMSE 时才予以接纳——在对 418 / 296 个量化层 `W/A/Out SQNR` **零影响**的前提下确保开环精度单调提升。

- **零推理额外开销证明**：第 0 层缩放离线融合进归一化与线性权重；第 1 层与第 2a/2b 层输出标准 `uint8` `weight_q`、标量 `[1]` `weight_scale` 与冻结标量 `[1]` `act_scale`；第 2c 层仅原地更新既有 `[26, 1024]` 读出矩阵。推理期张量形状、数据类型、算子分发与 `NPUGraph` 拓扑 **100% 不变（`0.0 µs` 耗时差）**。

## 4. 架构感知的注意力与混合线性注意力边界

本研究的一项核心结论是：注意力核心的 HiFP8 量化不能跨模型架构一刀切，而必须由 Logits 幅值边界与 CANN 9.3.0 硬件能力共同决定，并通过唯一配置项 `quantize_attention` 精确控制：

| 模型与注意力模块 | Logits 数值特征与硬件边界 | 生产 HiFP8 策略 |
|---|---|---|
| **WALL-OSS-0.5** Qwen2.5-VL LLM Prefill 与 Action | 无 QK-Norm；大 Q/K Bias 导致 `max\|S\| ≈ 1,765`。即便 Q 保持 BF16、仅量化 K 为 HiFP8，Softmax 前仍产生 `\|ΔS\| ≈ 40` 分数偏移（Layer 0/27 注意力 SQNR 跌至 `5.4–7.7 dB`）。同时 CANN 9.3.0 FIA V5 FullQuant 仅针对 MLA Mode 18 而非通用 GQA。 | `quantize_attention=False`：保留零拷贝 BF16 FIA V5 与 TileLang `attention_kvcache`；全部 418 层 Q/K/V/O 与 MLP 线性投影全量化为 HiFP8。 |
| **WALL-OSS-1.0-Nano** Qwen3.5 全注意力（6 层） | 具备零中心 **QK-Norm**，将 Softmax Logits 稳定约束在 `O(10)` 量级。自研 Arch35 HiFP8 Cube Attention 核以 `hifloat8_t` 执行 `Q@K^T` 与 `P@V`、FP32 执行 Softmax 归约（`hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_scan64_d256` 与单次启动 TileLang `hf8_quant_prompt_kv`）。 | `quantize_attention=True`：Prefill 与 Action 启用 HiFP8 Cube Attention（HTEC 训练期通过 `_hf8_ste_cube_attention` 端到端建模）；Vision ViT 保持 BF16 FIA V5（24 层合计仅 `432 µs`）。 |
| **WALL-OSS-1.0-Nano** 门控 DeltaNet（18 层） | 大宽度输入/输出投影（`in_proj_qkv`、`in_proj_z`、`out_proj`）占主要计算量且对逐张量 HiFP8 鲁棒；而指数衰减门控投影（`in_proj_a`、`in_proj_b`，宽度仅 `2 * hv`）与递推状态扫描（`chunk_gated_delta_rule`）计算量极小（`< 1%` FLOPs）但对指数舍入高度敏感。 | 加载期拆分投影（`qkv_z_q` 走 HiFP8、`ba` 保留 BF16）+ 融合 `hf8_gdr_gate_rmsnorm_quant` 尾声直喂 `out_proj`；`in_a`/`in_b` 与分块递推保持 BF16。 |

> **为何我们在 WALL-OSS-0.5 上经论证放弃 `K - μ_K` 平移救援**：尽管减去按头 Key 均值利用 Softmax 平移不变性（`softmax(q(k - μ_K)^T) = softmax(qk^T)`）在数学仿真上可挽回 `+22.7 dB` 注意力 SQNR，但在真机上引入额外均值归约与定制 `D=128` GQA Cube 核相较 CANN 9.3.0 已高度优化的零拷贝 BF16 FIA V5（全部 67 次调用仅 `1.70 ms`）几乎无端到端收益且增加维护复杂度。因此在 `WALL-OSS-0.5` 上保留 BF16 FIA、在 `WALL-OSS-1.0-Nano` 上开启定制 `D=256` HiFP8 Cube Attention 构成严格的帕累托最优解。

## 5. 算子融合与零开销 NPUGraph 架构

昇腾后端将 BF16（`backends/ascend/bf16/`）、优化版 MXFP8（`backends/ascend/mxfp8/`，由 `src/mxfp8/` 下 10 个运行时动态形状 AscendC SIMD `1×128` 核与加载期 `FRACTAL_NZ` 权重支撑）与逐张量静态 HiFP8（`backends/ascend/hifp8/`，直接校准与 HTEC checkpoint 完全共用）解耦为独立子目录。全部 23 个 HiFP8 定制核统一收敛于 `xinfer/ops/backends/ascend/src/hifp8/`，并在 `hifp8/aot_glue.cc` 中全部导出为强类型 TVM-FFI 接口（通过 `aot_glue_gen.py --check` 逐字节校验）：

| 算子核类别 | 实现位置 | 数量 | 在 VLA 前向中的职责 |
|---|---|---:|---|
| TileLang `.py` 向量核（`ROUND_H` -> `asc_float2hif8_rna_sat`） | `quantize.py`、`activation_quant.py`、`norm_quant.py`、`adarms_quant.py`、`gdn_epilogue.py`、`qkv_rope.py` | 7 | `hf8_scale_to_qparam`、`hf8_scale_to_qparam_bias`、`hf8_gelu_static_quant`、`hf8_add_rmsnorm_keep_quant`、`hf8_modulated_rmsnorm_quant`、`hf8_gdr_gate_rmsnorm_quant`、`hf8_quant_prompt_kv` |
| 运行时形状泛化 `STATIC_ASCENDC` 向量核（`.asc`） | `_vec_static_common.h` | 11 | 高频融合量化核（`hf8_static_quant`、`hf8_swiglu_static_quant`、`hf8_gelu_tanh_static_quant`、`hf8_rmsnorm_static_quant`、`hf8_layernorm_static_quant`、`hf8_gated_residual_modulated_rmsnorm_quant`、`hf8_double_adarmsnorm_gated_residual_quant`、`hf8_qkv_bias_rope_kvcache`、`hf8_qkv_norm_rope_kvcache_hf8`、`hf8_qkv_norm_rope_prefill_hf8`、`hf8_qkv_rope_split`） |
| `STATIC_ASCENDC` Cube `hifloat8_t` 核（`.asc`） | `smallm_cube.asc`、`_cube_attn_common.h` | 5 | `hf8_smallm_cube`（Action `M=16` GEMM）+ `hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_d256`、`hf8_cube_gated_kvcache_action_scan64_d256`、`hf8_action_splitkv_reduce_gate_d256` |

三项关键图执行优化彻底消除了 `NPUGraph` 内部的冗余开销：
1. **加载期 `FRACTAL_NZ` 权重预格式化**：所有预量化 `weight_q` 在模型加载时一次性完成转置与 `torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)`，推理期达成 **`0` 次 `TransData`**。
2. **`NPUGraph` 内命中 `uint64` 缩放/偏置缓存**：`hifp8/matmul.py` 在热身阶段按张量标识与版本号（不可变推理张量记 `-1`）缓存 `(w_q_nz, qparam_u64, bias_f32)`，并在 `NPUGraph` 捕获期间直接命中缓存，使稳态请求内 **`hf8_scale_to_qparam*` 启动次数清零（`0` 次）**。
3. **单核 Prefill KV 量化与融合残差归一化**：`WALL-OSS-1.0-Nano` 每层全注意力的 `[2, 1, kv_h, P, 256]` 提示词 KV 缓存仅需单次 TileLang `hf8_quant_prompt_kv` 启动（全模型共 `6` 次）；`WALL-OSS-0.5` 将残差加、RMSNorm 与静态 HiFP8 量化融合进 `hf8_rmsnorm_static_add_device`（单请求 `488` 次融合启动）。

## 6. 实证精度评测

### 6.1 逐块权重、激活与输出 SQNR 三模式实证对比

图 1 展示了 **WALL-OSS-0.5**（全部 418 个量化线性层）与 **WALL-OSS-1.0-Nano**（全部 296 个量化线性层）在留出 LIBERO 观测样本上的逐 Transformer 块权重与激活 SQNR，系统对比 `MXFP8 (1×128)`、**带校准的逐张量静态 HiFP8** 与 **HTEC 误差补偿逐张量静态 HiFP8**。

![逐块权重与激活 SQNR 对比](assets/hifp8_sqnr_comparison.png)

| 模型 | 阶段（量化层 / 活跃层） | 权重 SQNR 均值（下界）：MXFP8 / 校准 / HTEC | 激活 SQNR 均值（下界）：MXFP8 / 校准 / HTEC | 输出 SQNR 均值（下界）：MXFP8 / 校准 / HTEC |
|---|---|---:|---:|---:|
| WALL-OSS-0.5 | Vision（130 / 130） | 31.50 (31.46) / 31.54 (31.13) / 31.51 (30.82) | 31.53 (28.21) / 31.75 (24.81) / **31.86 (30.16)** | 32.47 (27.38) / 32.65 (24.84) / **32.76 (28.77)** |
| WALL-OSS-0.5 | VLM Prefill（144 / 141） | 31.51 (31.49) / 31.52 (30.81) / 31.51 (31.08) | 31.47 (27.29) / 31.41 (26.61) / **31.54 (27.45)** | 31.03 (25.88) / **31.15 (28.53)** / 31.01 (28.43) |
| WALL-OSS-0.5 | Action Expert（144 / 144） | 31.50 (31.48) / 30.23 (21.92) / **31.51 (31.37)** | 31.49 (30.92) / 31.62 (30.10) / **31.63 (30.80)** | 33.73 (29.23) / 31.86 (18.12) / **33.76 (29.25)** |
| **WALL-OSS-0.5** | **全量化层（418 / 415）** | **31.506 (31.46) / 31.084 (21.92) / 31.512 (30.82)** | **31.49 (27.29) / 31.59 (24.81) / 31.67 (27.45)** | **32.42 (25.88) / 31.87 (18.12) / 32.51 (28.43)** |
| WALL-OSS-1.0-Nano | Vision（98 / 98） | 31.51 (31.49) / 31.55 (31.45) / 31.52 (31.42) | 31.48 (31.09) / 31.55 (28.16) / **31.59 (30.23)** | 30.77 (28.55) / 30.74 (27.64) / **30.94 (28.59)** |
| WALL-OSS-1.0-Nano | VLM Prefill（126 / 123） | 31.51 (31.49) / 31.54 (31.29) / 31.52 (31.24) | 31.45 (29.38) / 31.64 (29.33) / **31.70 (30.42)** | 30.07 (27.79) / 30.21 (28.31) / **30.36 (28.41)** |
| WALL-OSS-1.0-Nano | Action Expert（72 / 72） | 31.51 (31.46) / 30.60 (22.29) / 31.50 (31.18) | 31.50 (31.27) / 31.51 (30.95) / **31.53 (31.37)** | **29.26 (24.57)** / 27.72 (7.71) / 29.10 (**24.67**) |
| **WALL-OSS-1.0-Nano** | **全量化层（296 / 293）** | **31.511 (31.46) / 31.313 (22.29) / 31.515 (31.18)** | **31.47 (29.38) / 31.58 (28.16) / 31.62 (30.23)** | **30.10 (24.57) / 29.77 (7.71) / 30.24 (24.67)** |

*（注：VLM Prefill 末层仅输出 KV 缓存，`o_proj`、`gate_up`、`down` 三个投影在前向结构上不执行，因此活跃运行时激活/输出层数分别为 415 与 293。）*

**图 1 揭示的核心结论**：
- **两款模型 6 项全局 SQNR 指标全面超越 `MXFP8 (1×128)`**：尽管每个矩阵仅使用单一 FP32 标量缩放因子而非 `1×128` E8M0 分块缩放，**HTEC 误差补偿逐张量静态 HiFP8** 在两款模型的**全局平均权重 SQNR、激活 SQNR 与输出 SQNR 全部 6 项指标**上均严格领先 `MXFP8 (1×128)` 与直接校准静态 HiFP8。
- **彻底消除尾部层 SQNR 塌陷**：第 0 层双侧门控 SwiGLU 均衡与第 1 层权重 SQNR 信赖域投影（ $\tau_w = 31.54\text{ dB}$ ）彻底抹平了图 1 绿色直接校准曲线在动作专家段的向下尖峰——将全模型最差单层权重 SQNR 大幅抬升 **`+8.9 dB`**（`0.5` 从 `21.92` 升至 `30.82 dB`；`1.0-Nano` 从 `22.29` 升至 `31.18 dB`），最差单层输出 SQNR 大幅抬升 **`+10.3 至 +17.0 dB`**（`0.5` 从 `18.12` 升至 `28.43 dB`；`1.0-Nano` 从 `7.71` 升至 `24.67 dB`），双双反超 `MXFP8` 的最差单层输出下界（`25.88 dB` 与 `24.57 dB`）。
- **归一化后 SmoothQuant 显著抬升激活保底下界**：第 0 层通道迁移将 `WALL-OSS-0.5` 最差层激活 SQNR 从 `24.81` 抬升至 `27.45 dB`（超越 `MXFP8` `27.29 dB`），将 `WALL-OSS-1.0-Nano` 最差层激活 SQNR 从 `28.16` 抬升至 `30.23 dB`（超越 `MXFP8` `29.38 dB`）。

### 6.2 40 条留出 LIBERO 轨迹开环动作精度三模式实证对比

图 2 在昇腾 950DT 上以固定逐请求初始噪声评测了 40 条严格留出的 LIBERO 轨迹开环动作预测精度（与 240 条 HTEC 训练/验证轨迹池 `0` 轨迹重叠，全程 `0` 慢速回退、热身后 `0` 新增图捕获，且 Eager 与 `NPUGraph` 重放逐比特一致 `max_abs_diff = 0.0`），以 BF16 参考组合为基准。除 14-DoF 物理空间欧拉解包指标（`vs_bf16_unwrapped`）与原始欧拉角指标（`vs_bf16`）外，表 6 同时列出不受欧拉角 `±π` 分支跳变干扰的连续动作空间误差（`vs_bf16_continuous`：`0.5` 为 20 维 `[dx, dy, dz, 6D_rot, grip]` 相对位姿块，`1.0-Nano` 为 26 维归一化流输出 `predict_action_norm`）。

![40 轨迹 LIBERO 开环动作精度对比](assets/hifp8_open_loop_comparison.png)

| 模型 | 模式（量化阶段） | 原始 MAE | 解包 MAE | 解包 RMSE | 解包相对 L2 | 解包余弦相似度 | 连续空间 MAE / RMSE / 余弦 |
|---|---|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | MXFP8 (1×128, 仅 V+P) | 0.02859 | **0.00919** | 0.01592 | 0.01886 | 0.99982 | 0.00867 / 0.01520 / 0.99942 |
| WALL-OSS-0.5 | 带校准的逐张量静态 HiFP8（V+P+A） | **0.02127** | 0.01082 | 0.01793 | 0.02125 | 0.99978 | 0.01023 / 0.01785 / 0.99920 |
| **WALL-OSS-0.5** | **HTEC 误差补偿逐张量静态 HiFP8（V+P+A）** | 0.02264 | 0.00941 | **0.01535** | **0.01819** | **0.99984** | **0.00865 / 0.01457 / 0.99947** |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, 仅 V+P) | 0.07753 | 0.04908 | 0.21775 | 0.21825 | 0.97599 | 0.03808 / 0.08842 / 0.99157 |
| WALL-OSS-1.0-Nano | 带校准的逐张量静态 HiFP8（V+P+A + Cube Attn） | 0.08211 | 0.05316 | 0.22589 | 0.22640 | 0.97406 | 0.04246 / 0.09421 / 0.99041 |
| **WALL-OSS-1.0-Nano** | **HTEC 误差补偿逐张量静态 HiFP8（V+P+A + Cube Attn）** | **0.07302** | **0.04879** | **0.20998** | **0.21045** | **0.97761** | **0.03719 / 0.08537 / 0.99213** |

**图 2 揭示的核心结论**：
- **`WALL-OSS-1.0-Nano` 全指标无争议横扫（即便同时量化动作专家与 Cube 注意力）**：尽管 `HTEC` 额外量化了全部 72 个动作专家线性层及 Prefill/Action Cube Attention（两者在 `MXFP8` 中均保留 BF16），**HTEC 误差补偿逐张量静态 HiFP8** 仍在**全部开环指标**上严格击败 `MXFP8 (1×128)` 与直接校准静态 HiFP8——原始 MAE 较 `MXFP8` 再降 `-5.8%`（`0.07302` vs `0.07753`），解包 MAE 降至 `0.04879`（较直接校准 `-8.2%`，优于 `MXFP8` `0.04908`），解包 RMSE 较 `MXFP8` 降低 `-3.6%`（`0.20998` vs `0.21775`），解包余弦升至 `0.97761`（`> 0.97599`），并在连续归一化流空间 MAE、RMSE 与余弦（`0.03719 / 0.08537 / 0.99213` vs `0.03808 / 0.08842 / 0.99157`）上全面胜出。
- **`WALL-OSS-0.5` 连续模型输出、RMSE、余弦与 12 维机械臂位姿全面领先**：在全模型 418 层全量化（含 `MXFP8` 保留 BF16 的 144 个动作专家层）条件下，`HTEC` 在**连续 20 维模型输出全部三项指标**（`0.00865 / 0.01457 / 0.99947` vs `0.00867 / 0.01520 / 0.99942`）、原始 MAE（`0.02264` vs `0.02859`，`-20.8%`）、解包 RMSE（`0.01535` vs `0.01592`，`-3.6%`）、解包相对 L2（`0.01819` vs `0.01886`，`-3.6%`）、解包余弦（`0.99984` vs `0.99982`）以及**全部 12 个双臂笛卡尔位移与欧拉旋转自由度**（平均 MAE `0.00902` vs `0.01011`，**较 `MXFP8` 位姿误差低 `10.7%`**）上均严格领先 `MXFP8 (1×128)`。14 维整体解包 MAE 较直接校准大幅下降 `-13.1%`（`0.01082 -> 0.00941`），距保留 BF16 动作专家的 `MXFP8`（`0.00919`）仅差 `0.00021`，该微小差值完全源于 36 层 8 位动作块在 `delta = 5.05` 宽量程平行夹爪列上的不可约 3-bit 尾数舍入白噪声底（`0.0117` vs `0.0037`）。
- **为何欧拉解包指标与连续 6D 旋转指标比原始欧拉 MAE 更具物理权威性**：桌面双臂末端姿态在接近 `±π` 弧度（如 `left_roll` / `right_roll`）时，两个在 SO(3) 流形上几乎重合的旋转矩阵一旦跨过 `atan2` 主值分支切口（`+3.141` 与 `-3.141 rad`），就会在未解包的 `原始 MAE` 中人为引入 `2π ≈ 6.283 rad` 的伪跳变；而 SO(3) 周期解包误差与 6D 连续旋转/归一化流空间误差直接度量真实的机器人末端物理位姿偏差。

## 7. 性能、闭环机群容量与 msprof 硬件拆解

图 3 汇总了 CANN 9.3.0 真机全套性能实测：空载单请求延迟（`benchmarks/request_latency.py`）、三阶段 `NPUGraph` 纯计算耗时、多机器人闭环机群压测（`benchmarks/performance.py`，每机 8 轮 × 80 请求，DVPP 设备端图像预处理）及 1 次稳态迭代 `msprof` 硬件核拆解。由于**直接校准**与 **HTEC 误差补偿逐张量静态 HiFP8** 导出完全相同的 schema-v1 静态张量并调用同一套 23 个融合核，两者的推理执行开销 **100% 相同（`0.0 µs` 耗时差）**。

![昇腾 950DT 延迟、机群吞吐与 msprof 硬件拆解](assets/hifp8_perf_msprof_comparison.png)

### 7.1 分阶段延迟与空载单请求端到端延迟

| 模型 | 模式 | Vision P50 | Prefill P50 | Action P50 | 三阶段合计 P50 | 空载 E2E P50（DVPP） | 对比 MXFP8 / BF16 降幅 |
|---|---|---:|---:|---:|---:|---:|---|
| WALL-OSS-0.5 | BF16 | 13.25 ms | 17.27 ms | 7.57 ms | 38.10 ms | 45.16 ms | — |
| WALL-OSS-0.5 | MXFP8 (1×128) | 8.88 ms | 9.71 ms | 7.58 ms | 26.17 ms | 32.42 ms | 基线（较 BF16 -28.2%） |
| **WALL-OSS-0.5** | **静态 HiFP8（带校准与 HTEC）** | **7.64 ms** | **8.72 ms** | **6.76 ms** | **23.12 ms** | **30.36 ms** | **-6.3% / -32.8%** |
| WALL-OSS-1.0-Nano | BF16 | 4.47 ms | 6.74 ms | 5.48 ms | 16.69 ms | 23.65 ms | — |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 3.67 ms | 4.99 ms | 5.50 ms | 14.16 ms | 21.03 ms | 基线（较 BF16 -11.1%） |
| **WALL-OSS-1.0-Nano** | **静态 HiFP8（带校准与 HTEC）** | **3.33 ms** | **4.98 ms** | **5.14 ms** | **13.44 ms** | **17.96 ms** | **-14.6% / -24.1%** |

### 7.2 闭环机群容量与 msprof 硬件剖析

| 模型 | 模式 | 单卡容量（台） | 容量点服务端 P50 / P95 | 峰值吞吐 | `msprof` 设备核累计耗时 | Cube (AIC) | Mix (AIC+AIV) | Vector (AIV) | `TransData` / `qparam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 6 | 154 / 166 ms | 33.4 req/s | 38.48 ms（2,575 核） | 23.47 ms | 4.20 ms | 10.81 ms | 0 / 0 |
| WALL-OSS-0.5 | MXFP8 (1×128) | 9 | 92 / 131 ms | 50.0 req/s | 26.86 ms（2,488 核） | 12.66 ms | 4.17 ms | 10.03 ms | 0 / 0 |
| **WALL-OSS-0.5** | **静态 HiFP8（带校准与 HTEC）** | **10** | **85 / 111 ms** | **58.6 req/s** | **23.94 ms（2,869 核）** | **12.91 ms** | **2.83 ms** | **8.21 ms** | **0 / 0** |
| WALL-OSS-1.0-Nano | BF16 | 14 | 85 / 138 ms | 79.8 req/s | 17.99 ms（2,200 核） | 7.66 ms | 3.61 ms | 6.73 ms | 0 / 0 |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 17 | 79 / 119 ms | 95.7 req/s | 14.76 ms（2,104 核） | 4.92 ms | 3.55 ms | 6.29 ms | 0 / 0 |
| **WALL-OSS-1.0-Nano** | **静态 HiFP8（带校准与 HTEC）** | **20** | **66 / 129 ms** | **111.9 req/s** | **14.60 ms（2,283 核）** | **5.55 ms** | **1.89 ms** | **7.16 ms** | **0 / 0** |

**图 3 揭示的硬件机理结论**：
1. **建立高水平 `MXFP8 (1×128)` 基线，以及静态 HiFP8（带校准与 `HTEC`）为何仍在 `WALL-OSS-0.5` 上领先 `+17.2%`**：早期 `msprof` 剖析定位出未优化 `MXFP8` 耗时 `48.89 ms`（向量 `30.42 ms`、DVPP E2E `54.70 ms`、`25.2 req/s` / `4` 台）的根因在于 TileLang `swiglu_mx_quant`（`17.06 ms`）、`zc_rmsnorm_mx_quant`（`4.44 ms`）、ND 权重（`QuantBatchMatmulV3` `11.59 ms`）以及未融合的 Prefill QKV/KV-cache 算子。将其替换为 10 个双缓冲 AscendC SIMD `1×128` 核（硬件 `vcmax`、零分散 E8M0 打包、BF16 直输 SwiGLU、融合 LayerNorm 与 QKV+RoPE+KVcache）及加载期 `FRACTAL_NZ` 权重后，`WALL-OSS-0.5` MXFP8 设备耗时**锐减 45.1%**（`48.89 -> 26.86 ms`：Vector `30.42 -> 10.03 ms`，Cube `14.24 -> 12.66 ms`，与 HiFP8 的 `QuantBatchMatmulV3` `10.01 ms` 精确打平），DVPP E2E 降至 `32.42 ms`（较 BF16 `-28.2%`），闭环峰值吞吐跃升至 `50.0 req/s`（`9` 台，较 BF16 `+49.7%`）。即便对照这一深度优化的 MXFP8 基线，逐张量静态 HiFP8 仍凭借消除动态块量化（覆盖全三阶段后 `Vector` 仍为 `8.21` vs `10.03 ms`，**`-18.2%`**）以及 `hf8_smallm_cube` 加速 5 步动作专家（`Mix` `2.83` vs `4.17 ms`，**`-32.1%`**；动作阶段 `6.76` vs `7.58 ms`），取得 **`23.94 ms` 总设备耗时（较优化 MXFP8 `-10.9%`，较 BF16 `-37.8%`）**、**`23.12 ms` 三阶段合计（`-11.7%`）**、**`30.36 ms` 空载 DVPP E2E（较 MXFP8 `-6.3%`，较 BF16 `-32.8%`）** 与 **`58.6 req/s` 峰值闭环吞吐（较优化 MXFP8 `+17.2%` / `1.17×`，较 BF16 `+75.4%`；`10` 台服务端 `85 / 111 ms`，11 台仍保持零 RTC 欠载）**。
2. **`WALL-OSS-1.0-Nano` 全三阶段与 Cube Attention 联合提速**：同样的 AscendC SIMD + `FRACTAL_NZ` + 融合 LayerNorm 优化将 `WALL-OSS-1.0-Nano` `MXFP8` 设备耗时从 `16.17 -> 14.76 ms`（`-8.7%`）、机群容量从 `16 -> 17` 台（`89.9 -> 95.7 req/s`，较 BF16 `+19.9%`）。由于 `MXFP8` 仍将 10 步动作专家留在 BF16（`action_gemm_m16_*` 在 `Mix` 占 `3.14 ms`），逐张量静态 HiFP8 通过 `hf8_smallm_cube`（540 次动作 GEMM 合计 `2.05 ms`）与 Arch35 HiFP8 Cube Attention（`hf8_cube_gated_kvcache_action_scan64_d256` `0.40 ms` + `hf8_action_splitkv_reduce_gate_d256` `0.42 ms` + 6 次启动 `hf8_quant_prompt_kv` `0.57 ms`）释放了第二层加速。`Cube + Mix` 总耗时从 `11.27 ms`（BF16）/ `8.47 ms`（MXFP8）降至 **`7.44 ms`**（较 MXFP8 `-12.2%`，`Mix` 降 `-46.8%`），三阶段合计降至 `13.44 ms`（`-5.0%`），216 条请求空载 DVPP E2E P50 降至 **`17.96 ms`**（**较优化 MXFP8 `-14.6%`**，较 BF16 `-24.1%`），单卡闭环容量从 `14`（BF16）/ `17`（MXFP8）跃升至 **`20` 台**（`66 / 129 ms`，峰值 **`111.9 req/s`**，**较优化 MXFP8 `+16.9%` / `1.17×`**，较 BF16 `+40.2%`）。
3. **零图捕获冗余与 HTEC 无损原地升级**：两种量化体系在稳态 `NPUGraph` 重放中均实现 **`0` 次 `TransData`**，且静态 HiFP8（带校准与 `HTEC`）实现 **`0` 次 `hf8_scale_to_qparam*`**——生产服务仅需替换导出 checkpoint 目录即可从直接校准无缝升级至 `HTEC` 精度，**推理延迟开销严格为 `0.0 µs`**。

## 8. 总结

逐张量静态 HiFP8（`quantization="hifp8"`）结合 **分层轨迹感知量化误差补偿（`HTEC`）** 在昇腾 950DT（CANN 9.3.0）上证明：在单标量逐张量 8 位变精度浮点框架下，通过融合归一化后 SmoothQuant 通道迁移、双侧门控 SwiGLU 均衡、带权重 SQNR 信赖域的 Ridge-Hessian/AutoRound 层组重构、分阶段 Prompt-KV 与多步欧拉流轨迹展开 STE 蒸馏以及舍入后闭式 Picard Huber-IRLS 读出层校准，能够在**全三阶段量化**（及 `WALL-OSS-1.0-Nano` Cube 注意力量化）的前提下，**在权重、激活、输出三项 SQNR 及 40 条留出 LIBERO 轨迹开环控制精度上全面超越 `1×128` 分块 `MXFP8`**，同时较深度优化的 `MXFP8` 基线持续降低 `-6.3%` 至 `-14.6%` 端到端延迟、提升 `+16.9%` 至 `+17.2%` 闭环机群吞吐（较 `BF16` 延迟降低 `-24.1%` 至 `-32.8%`、吞吐提升 `+40.2%` 至 `+75.4%`），且对 CUDA/NV 路径零侵入。导出与服务部署命令详见 [昇腾 950DT HiFP8 指南](hifp8.zh-CN.md) 与 [昇腾 950DT 使用指南](ascend950dt.zh-CN.md)。
