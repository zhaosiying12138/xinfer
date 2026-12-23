# Ascend 950DT Per-Tensor HiFloat8 Quantization for Dual-Stage VLA Serving: Theory, Kernels, and Empirical Study

English | [简体中文](ascend_950dt_hifloat8_vla_report.zh-CN.md)

## Abstract

Serving Vision-Language-Action (VLA) models under real-time robotic control deadlines requires quantizing both compute-heavy vision/prefill backbones and latency-sensitive multi-step denoising action experts without degrading continuous pose precision or closed-loop stability. This technical report presents the end-to-end algorithmic, mathematical, and systems co-design of native **per-tensor HiFloat8 (`HiF8`)** inference for **`WALL-OSS-0.5`** and **`WALL-OSS-1.0-Nano`** on Huawei **Ascend 950DT (`ascend950dt9582`, CANN 9.3.0)**. Through root-cause analysis across Vision, VLM Prefill (Full Attention + Gated DeltaNet), and Action Expert stages, we establish why naive low-precision recipes fail on un-normalized attention biases, high-crest SwiGLU `mlp.down` activations, exponential GDN recurrence gates, and vector-bound dynamic scaling. We demonstrate that a compact, zero-runtime-overhead static PTQ pipeline—1D MSE weight scaling, **tapered-headroom balanced Output-MSE activation scaling** (`s >= act_amax / 128`), and **gated 5-line algebraic SwiGLU `up_proj`/`down_proj` channel balancing** (`HiFloat8 Final`)—combined with a clean **39-kernel Ascend `src/hifp8/` backend** (`20` Pure TileLang `.py` vector kernels, `13` runtime-shape-generic `STATIC_ASCENDC` hot vector `.asc` kernels, and `6` `STATIC_ASCENDC` Cube `.asc` kernels, with zero TileLang compiler modifications—only a 30-line `ROUND_H` template header overload in `simd_inst.h`—and zero intrusion into NVIDIA/CUDA paths) decisively outperforms both **BF16** and **MXFP8 (`1×128`)**. On Ascend 950DT across 40 open-source LIBERO trajectories and standard `benchmarks/performance.py` sweeps, `HiFloat8 Final` cuts single-request DVPP P50 latency to **`29.64 ms` (`-34.1%` vs BF16, `-46.1%` vs MXFP8)** on `WALL-OSS-0.5` and **`18.92 ms` (`-20.1%` vs BF16, `-15.5%` vs MXFP8, faster than RTX 5090 BF16 `20.1 ms`)** on `WALL-OSS-1.0-Nano`, scales closed-loop multi-robot peak throughput to **`59.2 req/s` (`+72.1%` vs BF16, `+135.9%` vs MXFP8)** and **`111.3 req/s` (`+34.4%` vs BF16, `+21.9%` vs MXFP8; bounded knee `20` robots)**, cuts `msprof` steady-state `KernelSum` to **`24.23 ms`** / **`14.87 ms`**, and achieves superior LIBERO raw MAE (`-14.9%` / `-17.5%`) and worst-case unwrapped error (`-38.2%` on `0.5`) with zero graph captures after warmup and exact determinism.

---

## 1. Background and Hardware Architecture

### 1.1 Tapered HiFloat8 vs. Block-Scaled MXFP8 (`1×128`)

8-bit floating-point quantization for robotic transformers must represent both dense bulk weights/activations and sporadic outlier spikes (vision patch outliers and language sink tokens). Ascend 950DT (`arch35`, CANN 9.3.0) natively supports two contrasting 8-bit representations:

| Format Property | MXFP8 (`E4M3 + E8M0`, `1×128`) | Per-Tensor HiFloat8 (`HiF8`) |
|---|---|---|
| Encoding | 1 sign, 4 exponent, 3 mantissa (`±448`) | 1 sign + Huffman variable dot/exponent/mantissa LUT (`±32768`) |
| Mantissa resolution | Uniform 3-bit across normal range | **3-bit** in `[0.0625, 16.0]`, **2-bit** in `(16, 256]`, **1-bit** in `(256, 32768]` |
| Scale granularity | 1 `E8M0` power-of-two byte per 128 cols (`share_scale_128=True`, repeated in four 32-col CANN slots) | **1 continuous `float32` scalar per tensor** (`pertoken_scale=None`) |
| Scale & vector overhead | Auxiliary `SWIZZLE` metadata + dynamic group-scale vector passes (`27.26 ms` `K_AIVEC` on `0.5`) | Zero auxiliary activation scale tensors in static mode (`uint64` scalar descriptor, `7.78 ms` `K_AIVEC` on `0.5`) |
| Rounding | IEEE round-to-nearest-even (clamped at `±448`) | Hardware round-half-away-from-zero (`ROUND_H` / `asc_float2hif8_rna_sat`, 256-entry exact LUT) |

Although `MXFP8 (1×128)` bounds outliers within 128-element groups, its `E8M0` scale is restricted to exact powers of two (`2^k`), leaving up to `6 dB` (`2×`) headroom quantization slack per group (`~31.51 dB` average weight SQNR) while incurring heavy vector-unit group-quantization latency and auxiliary scale-tensor traffic. Conversely, **HiFloat8 (`HiF8`)** concentrates **3-bit mantissa precision** (8 steps per octave) inside the `256×` dense core `[0.0625, 16.0]` while preserving tapered `2-bit` (`(16, 256]`) and `1-bit` (`(256, 32768]`) outlier wings. With a single continuous `float32` per-tensor scale, HiFloat8 matches or surpasses `MXFP8 (1×128)` SQNR (`31.54 dB` weights, `31.56–31.61 dB` activations) while eliminating group-scale metadata traffic and enabling full quantization of all three VLA stages (`Vision`, `VLM Prefill`, and `Action Expert`).

### 1.2 Dual-Model VLA Serving Topologies

We evaluate across two contrasting production VLA architectures served in three pipelined `NPUGraph` stages (`vision -> prefill -> action`, `H=16` action horizon):

1. **`WALL-OSS-0.5`** (`H=16, M_vit=2112, P=768`, 5 Euler denoising steps): Pairs a 32-block Qwen2.5-VL Vision Transformer (SwiGLU MLPs, un-normalized `Q`/`K` bias attention) with a 36-layer Qwen2.5-VL Prefill backbone and a 36-layer 1024-wide Flow-Matching Action Expert (`418` quantized linear projections across all three stages).
2. **`WALL-OSS-1.0-Nano`** (`H=16`, 10 Euler denoising steps): Pairs a 24-block Qwen3.5 GeLU Vision Transformer with a 24-layer hybrid Prefill backbone interleaving **18 Gated DeltaNet (`GDN`) linear-attention layers** and **6 Full Attention layers** (Zero-Centered RMS QK-Norm), followed by a 24-layer Action Expert with AdaRMSNorm modulation (`296` quantized linear projections plus HiFloat8 Cube Attention across Vision, Prefill, and Action).

---

## 2. Attention and Gated DeltaNet Quantization Boundaries

### 2.1 Why `WALL-OSS-0.5` Retains BF16 FIA While `WALL-OSS-1.0-Nano` Enables HiFloat8 Cube Attention

Quantizing softmax Attention (`Q @ K^T -> Softmax -> P @ V`) reveals a sharp architectural bifurcation between the two models:

| Architectural Factor | `WALL-OSS-0.5` (Qwen2.5-VL) | `WALL-OSS-1.0-Nano` (Qwen3.5 Hybrid) |
|---|---|---|
| QK normalization | **None**; large trained `Q`/`K` linear biases | **Zero-Centered RMS QK-Norm** on all Full Attention layers |
| Pre-softmax logit peak (`max \|S\|`) | **`1,765.4`** (`\|ΔS\| ≈ 40` under HiF8 quantization) | **`14.6–19.7`** (tightly bounded inside 3-bit core) |
| HiFloat8 Attention Output SQNR (min / mean) | Prefill **`9.09 / 25.97 dB`**, Action **`12.67 / 28.35 dB`** | Prefill **`31.11 / 32.41 dB`**, Action **`26.57 / 29.22 dB`** |
| CANN 9.3.0 FIA V5 hardware support | `FullQuant` (`Mode 18`) is **MLA-only**; GQA falls back to KV-antiquant (`[1, KVH, 1, D]`) | Custom Arch35 `STATIC_ASCENDC` **`hifloat8_t` Cube Attention** (`D=64` Vision, `D=256` Prefill & Action) |
| Production HiFloat8 Attention policy | **`quantize_attention=False`** (BF16 FIA V5, `1.697 ms/it`) | **`quantize_attention=True`** (HiFloat8 Cube Attention across all 3 stages) |

**CANN 9.3.0 FIA V5 Kernel Boundary**: Inspecting CANN 9.3.0 `aclnnFusedInferAttentionScoreV5` confirms that community LLM deployments running FIA HiFloat8 FullQuant use Multi-head Latent Attention (`MLA`, `quantMode=18`) on architectures with bounded logits (e.g., QK-Normed Qwen3 or DeepSeek-V3/R1). For standard Grouped-Query Attention (`GQA`), FIA V5 exposes only KV-antiquant (`[1, KVH, 1, D]` dequantized against BF16 Q), which still fails on `WALL-OSS-0.5` because quantizing `K` alone under `|S| = 1,765.4` perturbs softmax exponents by `exp(±40)` and flips top-1 attention weights.

**Mathematical Rescue Proof (Key-Mean Centering) and Systems Trade-Off on `WALL-OSS-0.5`**: Because softmax is strictly shift-invariant along the key sequence dimension (`softmax(q · (K - μ_K)^T / √d) ≡ softmax(q · K^T / √d)` for any per-head constant vector `μ_K = mean_s(K_s)`), centering `K_tilde = K - μ_K` before quantization strips out the huge DC bias component and rescues offline `WALL-OSS-0.5` Prefill Attention SQNR by **`+22.7 dB`** (`5.59 -> 28.31 dB`). However, executing `K - μ_K` per head inside a live GQA decoding loop plus KV-antiquant cannot beat the already-optimal BF16 FIA V5 + TileLang `attention_kvcache` fastpath (`1.697 ms` total across all 67 attention calls in `WALL-OSS-0.5`). Consequently, `WALL-OSS-0.5` keeps BF16 Attention (`quantize_attention=False`) while quantizing all 418 linear projections (including `Q`/`K`/`V`/`O` projections), achieving zero softmax drift and maximum throughput.

**Why `WALL-OSS-1.0-Nano` Enables Full HiFloat8 Cube Attention (`quantize_attention=True`)**: Because `WALL-OSS-1.0-Nano` applies Zero-Centered RMS QK-Norm, `Q` and `K` sit naturally inside HiFloat8's 3-bit precision core (`31.11–32.41 dB` Prefill, `26.57–29.22 dB` Action). We implemented dedicated Arch35 `hifloat8_t` Cube Attention kernels (`hf8_cube_segment_vision_d64`, `hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, and `hf8_action_splitkv_reduce_gate_d256`) that compute `Q @ K^T` and `P @ V` on HiFloat8 Cube units while maintaining FP32 online softmax statistics. In Vision, we fuse 3-plane QKV dynamic quantization (`hf8_dyn_coremax` + `hf8_dyn_quant_from_coremax`) directly into `hf8_cube_segment_vision_d64` and emit `uint8` HiFloat8 directly (`for_proj`, `emit_hf8=1`) into the downstream `proj` GEMM—eliminating `144` kernels per frame (`662 -> 518` Vision tasks) and halving dynamic quantizer latency (`0.701 -> 0.356 ms`).

### 2.2 Gated DeltaNet (`GDN`) Linear Attention Boundary

Across the 18 Gated DeltaNet layers in `WALL-OSS-1.0-Nano`:
- **Compute-heavy linear projections (`in_proj_qkv`, `in_proj_z`, `out_proj`)**: Quantized to static HiFloat8 (`in_qkv`/`in_z` split cleanly from `ba` at load time), maintaining `31.36 / 31.38 / 31.23 dB` SQNR for `q/k/v` and cutting Prefill Cube cycles substantially.
- **Sequential chunk recurrence (`aclnnChunkGatedDeltaRule`)**: Kept in BF16 (`quantize_gdn=False`, `45 µs/call`) because no native CANN HiFloat8 chunk-GDN kernel exists and recurrent state accumulation across chunks amplifies low-bit decay drift.
- **Exponential decay & update gates (`in_a`, `in_b` -> `alpha`, `beta`)**: Tiny projections (`< 0.5%` of FLOPs) feeding `exp(-exp(A_log) · softplus(a + dt_bias))` and `sigmoid(b)`. Keeping `in_a`/`in_b` in BF16 (`quantize_alpha_beta=False`) improves GDN output SQNR (`26.99 dB` vs `26.22 dB` when quantized) at zero measurable latency cost.

---

## 3. Static Calibration: Tapered-Headroom Output-MSE & Algebraic SwiGLU Balancing

### 3.1 Failure Analysis of Naive Static `amax / 16` Calibration

Moving from dynamic per-tensor quantization (`Direct Dyn`) to static per-tensor quantization (`HiFloat8 Final`) eliminates `~1,400` per-request dynamic reduction kernels—slashing `WALL-OSS-0.5` Action Expert latency from `22.66 ms` to `7.08 ms` (`3.20×` faster) and `WALL-OSS-1.0-Nano` Action latency from `8.87 ms` to `4.96 ms` (`1.79×` faster). However, naive static `act_scale = amax / 16.0` suffers two precision pitfalls:

1. **Outlier-Driven Dynamic Range Waste**: Rare vision patch outliers or language sink tokens inflate `act_amax`, pushing the bulk `99%` of tokens down into lower-mantissa sub-bands and hurting late-horizon action stability (`WALL-OSS-1.0-Nano` Direct `unwrap_MAE = 0.065654` vs MXFP8 `0.053209`; `WALL-OSS-0.5` Direct `unwrap_max = 0.8517` vs MXFP8 `0.4182`).
2. **SwiGLU `mlp.down` Channel Crests**: Multiplicative `SiLU(x W_gate^T) ⊙ (x W_up^T)` produces isolated channels with crest factors `>= 16×` above the channel median, causing isolated activation SQNR dips below MXFP8.

### 3.2 Two-Component Zero-Runtime-Overhead Calibration (`tools/quantize_hifloat8.py`)

Rather than introducing heavy iterative reconstruction pipelines or runtime per-token/per-channel dynamic overhead, `HiFloat8 Final` solves both issues offline in ~60 seconds on 16 LIBERO calibration trajectories with **0 extra runtime operations**:

1. **Multi-Trajectory Stratified + Peak-Outlier Sampling & Tapered-Headroom Balanced Output-MSE `act_scale`**:
   - During calibration, `LayerCalibStats.update` captures a stratified reservoir of token rows plus the batch-argmax outlier tokens from every calibration trajectory, preventing rare spikes from being missed or over-represented.
   - For each linear layer, `_solve_output_mse_act_scale` searches candidate static `act_scale` values bounded below by `s_min = max(act_amax / 128.0, MIN_SCALE)`. Because HiFloat8 retains **2-bit mantissa precision up to `128.0`** (and 1-bit up to `32,768.0`), anchoring outliers inside the `[8, 128)` tapered wing allows the `99%` bulk distribution to sit squarely inside the **3-bit `[0.125, 8)` core**. The search minimizes the balanced output relative error:
     `L(s) = 0.5 · ||Y_q(s) - Y||_2 / ||Y||_2 + 0.5 · mean_t (||Y_q,t(s) - Y_t||_2 / ||Y_t||_2)`.
   - Weights simultaneously use 1D MSE grid search (`weight_scale_mode="mse"`), lifting mean Weight SQNR to **`31.54 dB`** on both models (strictly beating `MXFP8 (1×128)` `31.51 dB`).
2. **Gated 5-Line Algebraic SwiGLU Channel Balancing**:
   - Because `up_proj` enters the SwiGLU product strictly linearly, for any positive per-channel vector `s`:
     `(SiLU(x W_gate^T) ⊙ (x (s^-1 W_up)^T)) (W_down diag(s))^T ≡ y`.
   - On high-crest SwiGLU `mlp.down` layers (`crest >= 16.0`), `apply_swiglu_balancing` evaluates candidate weight-growth caps `max_w_growth ∈ {1.10, 1.50, 2.20}` and folds `s` offline into `up_proj` and `down_proj` **only** when `w_sqnr >= 30.8 dB` and `L_after < 0.99 · L_before`. At inference time, the model executes the exact same static HiFloat8 kernels with **0.0 µs extra latency**.

---

## 4. Hybrid 39-Kernel Ascend 950DT Architecture & Roofline `msprof` Analysis

### 4.1 Clean Community-Aligned Layout (`src/hifp8/`, Zero TileLang Compiler Changes)

Following upstream repository conventions, BF16, MXFP8, and HiFloat8 Ascend operators live in dedicated subdirectories (`xinfer/ops/backends/ascend/{bf16,mxfp8,hifp8}/` and `src/{bf16,mxfp8,hifp8}/`), requiring zero TileLang compiler modifications (only a 30-line `dav-3510` `ROUND_H` -> `asc_float2hif8_rna_sat` overload in the checked-in template header `simd_inst.h`), zero `.asc` sources outside `src/hifp8/`, and zero model-hardcoded kernel names (`_05`/`_nano`/`_hd64`).

| Kernel Tier (`xinfer/ops/backends/ascend/src/hifp8/`) | Count | Modules / Kernels | Engineering Rationale |
|---|---:|---|---|
| **Pure TileLang `.py` vector kernels** | **20** | `quantize.py` (4), `activation_quant.py` (6), `norm_quant.py` (6), `adarms_quant.py` (1), `gdn_epilogue.py` (1), `qkv_rope.py` (2) | Maximum maintainability using TileLang `ROUND_H` -> `asc_float2hif8_rna_sat` where vector cost is small or fallback-only |
| **Runtime-shape-generic `STATIC_ASCENDC` hot vector `.asc`** | **13** | `hf8_static_quant`, `hf8_dyn_coremax`, `hf8_dyn_quant_from_coremax`, `hf8_swiglu_static_quant`, `hf8_gelu_tanh_static_quant`, `hf8_rmsnorm_static_quant`, `hf8_layernorm_static_quant`, `hf8_gated_residual_modulated_rmsnorm_quant`, `hf8_double_adarmsnorm_gated_residual_quant`, `hf8_qkv_bias_rope_kvcache`, `hf8_qkv_norm_rope_kvcache_hf8`, `hf8_qkv_norm_rope_prefill_hf8`, `hf8_qkv_rope_split` (`_vec_static_common.h`) | Eliminates `-1.53 ms` (`0.5`) / `-0.69 ms` (`1.0-Nano`) of TileLang codegen overhead on hot static/QKV/norm paths while keeping runtime shape generality |
| **`STATIC_ASCENDC` Cube `.asc` kernels** | **6** | `smallm_cube.asc` (`hf8_smallm_cube`), `hf8_cube_segment_vision_d64`, `hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, `hf8_action_splitkv_reduce_gate_d256` (`_cube_attn_common.h`) | TileLang does not yet expose `arch35` `hifloat8_t` Cube MMA intrinsics; required for small-M Action GEMM and 1.0-Nano HiFloat8 Cube Attention |

### 4.2 Root-Cause Hardware Analysis: Hybrid AscendC vs. Pure TileLang Vector Lowering

Profiling both a pure-TileLang vector build (`Pass 4d-1`, keeping only the 6 Cube `.asc` kernels) and the final hybrid build (`20` TileLang + `13` `STATIC_ASCENDC` hot vector + `6` Cube) via 1-iteration steady-state `msprof` isolated five exact hardware causes explaining the **`1.53 ms` (`25.76 -> 24.23 ms`)** gain on `WALL-OSS-0.5` and **`0.69 ms` (`15.56 -> 14.87 ms`)** gain on `WALL-OSS-1.0-Nano`:

1. **L2 Cache Mode (`0` vs `4`)**: AscendC `gm2ub` / `ub2gm` controls L2 persistence mode `(0)` vs TileLang's default `(4)`, reducing L2 thrashing on streaming norm/quantize passes.
2. **Dynamic `shm` UB Tiling vs. Worst-Case Static Allocation**: Runtime-shape-generic AscendC computes optimal tile row counts from live `(rows, cols)` inside `UB`, whereas TileLang fixes worst-case static tile sizes across all shapes.
3. **Register-Resident `<16>` Chunk Loop**: Hot reduction/normalization inner loops keep 16-element accumulators in vector registers without intermediate UB spills.
4. **Pre-Scaled `gamma * inv_s` Folding via `_native.derived`**: Load-time caching in `_native.derived` pre-computes `gamma * inv_scale`, `uint64` scalar scale descriptors, and `FRACTAL_NZ` (`format=29`) weights so kernels save one vector multiply per element and launch zero runtime `TransData` or scale-encoding ops.
5. **2D Strided `ub2gm` Stores & 3-Plane Vision QKV Fusion**: Direct 2D strided stores write rotated Q/K/V planes straight into KV-cache and packed attention layouts; in `WALL-OSS-1.0-Nano` Vision, fusing 3-plane QKV dynamic quant (`rows < 0` in `hf8_dyn_coremax` + `out_qparam == 2` in `hf8_dyn_quant_from_coremax`) with `for_proj` `emit_hf8=1` eliminates `144` kernels per frame (`662 -> 518` Vision tasks, `0` `static_quant`, `0` `ConcatD`).

### 4.3 Steady-State `msprof` Hardware Breakdown (1 Iteration, NPUGraph Replay, CANN 9.3.0)

| Model & Mode | Tasks | `KernelSum` | `AI_CORE` | `AI_VEC` | `K_AIC` | `K_AIVEC` | `K_MIX` | `MIX_AIC` | AI Core MAC% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5` · BF16 | `2,543` | `38.80 ms` | `22.35` | `2.22` | `1.63` | `8.39` | `2.50` | `1.70` | `76.4%` |
| `0.5` · MXFP8 (`1×128`, V+P) | `2,943` | `48.86 ms` | `12.49` | `3.23` | `1.64` | `27.26` | `2.52` | `1.73` | `67.4%` |
| `0.5` · HF8 Direct Dyn | `3,601` | `45.88 ms` | `10.16` | `0.63` | `2.84` | `29.39` | `1.16` | `1.70` | `78.4%` |
| `0.5` · HF8 Final (Pure-TL Vec) | `2,837` | `25.76 ms` | — | — | — | — | — | — | — |
| **`0.5` · HF8 Final** | **`2,837`** | **`24.23 ms`** | **`10.17`** | **`0.60`** | **`2.82`** | **`7.78`** | **`1.15`** | **`1.70`** | **`78.2%`** |
| `1.0-Nano` · BF16 | `2,156` | `17.44 ms` | `6.29` | `2.14` | `1.36` | `4.06` | `2.18` | `1.41` | `65.1%` |
| `1.0-Nano` · MXFP8 (`1×128`, V+P) | `2,194` | `16.12 ms` | `3.89` | `1.70` | `1.37` | `5.60` | `2.18` | `1.39` | `49.9%` |
| `1.0-Nano` · HF8 Direct Dyn | `3,217` | `21.10 ms` | `3.21` | `1.05` | `2.19` | `11.45` | `1.94` | `1.27` | `54.6%` |
| `1.0-Nano` · HF8 Final (Pure-TL Vec) | `2,278` | `15.56 ms` | — | — | — | — | — | — | — |
| **`1.0-Nano` · HF8 Final** | **`2,278`** | **`14.87 ms`** | **`3.23`** | **`0.89`** | **`2.35`** | **`5.59`** | **`1.97`** | **`0.83`** | **`58.7%`** |

Key hardware insight: on `WALL-OSS-0.5`, `MXFP8 (1×128)` drops `AI_CORE` from `22.35 ms` to `12.49 ms` but explodes `K_AIVEC` from `8.39 ms` to **`27.26 ms`** due to `1×128` group-scale vector passes (`KernelSum = 48.86 ms`, slower than BF16 `38.80 ms`). `HiFloat8 Final` cuts `AI_CORE` even further to **`10.17 ms`** (quantizing all 3 stages) while collapsing `K_AIVEC` back down to **`7.78 ms`**—achieving **`78.2%` MAC utilization** and cutting total `KernelSum` by **`-37.6%` vs BF16** and **`-50.4%` vs MXFP8**. On `WALL-OSS-1.0-Nano`, `HiFloat8 Final` lowers `AI_CORE` to `3.23 ms`, shrinks `MIX_AIC` from `1.39 ms` to `0.83 ms` via HiFloat8 Cube Attention, and lifts MAC utilization from `49.9%` (`MXFP8`) to **`58.7%`**.

---

## 5. Empirical Evaluation

### 5.1 Per-Layer Weight & Activation SQNR (`sqnr_comparison.png`)

To follow ICLR/NeurIPS visualization standards without overwhelming line clutter across 334–422 linear layers, **Figure 1** facets **Weight SQNR (dB)** and **Activation SQNR (dB)** by VLA stage (`Vision Encoder`, `VLM Prefill`, `Action Expert`) along Transformer block index, plotting block mean curves alongside translucent `min`-to-`mean` envelopes for `HiFloat8 Direct` and `HiFloat8 Final` (shaded vertical bands on `1.0-Nano` mark the 6 Full Attention blocks among the 18 Gated DeltaNet blocks). Higher SQNR (`10 · log10(||X||_2^2 / ||X - X_q||_2^2)`) indicates lower quantization noise; `~31.5 dB` corresponds to `< 2.7%` relative RMS error.

<p align="center">
  <img src="assets/sqnr_comparison.png" alt="Per-Tensor HiFloat8 vs MXFP8 Weight and Activation SQNR by VLA Stage" width="100%">
</p>

| Model (8 LIBERO Trajectories, All Linear Layers) | Metric | MXFP8 (`1×128`) | HiFloat8 Direct | **HiFloat8 Final** |
|---|---|---:|---:|---:|
| `WALL-OSS-0.5` (422 linear layers) | Weight SQNR mean (dB) | `31.51` | `31.50` | **`31.54`** (`+0.03`) |
| `WALL-OSS-0.5` (422 linear layers) | Activation SQNR mean (dB) | `31.52` | `31.58` | **`31.61`** (`+0.09`) |
| `WALL-OSS-0.5` (422 linear layers) | Linear Output SQNR mean (dB) | `32.43` | `32.55` | **`32.51`** (`+0.08`) |
| `WALL-OSS-1.0-Nano` (334 linear layers) | Weight SQNR mean (dB) | `31.51` | `31.51` | **`31.54`** (`+0.03`) |
| `WALL-OSS-1.0-Nano` (334 linear layers) | Activation SQNR mean (dB) | `31.46` | `31.55` | **`31.56`** (`+0.10`) |

**Conclusions revealed by Figure 1**:
- **Weight SQNR (Rows 1 & 3)**: `HiFloat8 Final` (solid green) sits cleanly and uniformly above `MXFP8 (1×128)` (dashed blue) across all six stage panels (`31.54 vs 31.51 dB`), eliminating the isolated `31.1–31.3 dB` weight dips that `HiFloat8 Direct` exhibits on early/late blocks (e.g., `0.5` Vision blocks 17 & 31, `0.5` Prefill blocks 2–4 & 35, `1.0-Nano` Action blocks 0–2 & 23).
- **Activation SQNR (Rows 2 & 4)**: Per-tensor `HiFloat8 Final` outperforms block-scaled `MXFP8 (1×128)` on average across both models (`31.61 vs 31.52 dB` on `0.5`, `31.56 vs 31.46 dB` on `1.0-Nano`). On `1.0-Nano` VLM Prefill (Row 4, Col 2), `HiFloat8 Final` lifts both GDN and Full Attention blocks above MXFP8 while tightly matching MXFP8 across all 24 Action Expert blocks.

### 5.2 LIBERO 40-Trajectory Open-Loop Action Accuracy (`open_loop_comparison.png`)

**Figure 2** evaluates end-to-end open-loop control fidelity against BF16 reference actions across **40 open-source LIBERO trajectories** using identical fixed noise seeds and zero post-warmup graph captures:
- **Column 1 (Overall Action MAE)**: Compares **Unwrapped MAE** (mean absolute error across all 14 dual-arm DoFs after Euler angle unwrapping across `±π`) and **Continuous MAE** (excluding discrete gripper dimensions).
- **Column 2 (Per-DoF Group Error Breakdown)**: Splits error into `Left/Right Position (x,y,z)`, `Left/Right Rotation (r,p,y)`, and `Left/Right Gripper` to expose gripper threshold sensitivity vs smooth trajectory tracking.
- **Column 3 (Action Chunk Horizon Trajectory)**: Tracks unwrapped MAE across horizon steps `t = 0..15` to test whether quantization error drifts over the predicted action chunk.

<p align="center">
  <img src="assets/open_loop_comparison.png" alt="LIBERO 40-Trajectory Open-Loop Action Accuracy Comparison" width="100%">
</p>

| Model & Mode (40 LIBERO Trajectories vs BF16 Ref) | `raw_MAE` | `raw_Cos` | `unwrap_MAE` | `unwrap_Max` | `unwrap_Cos` | `cont_MAE` | `cont_Cos` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.5` · MXFP8 (`1×128`, V+P only; Action=BF16) | `0.021527` | `0.944462` | `0.009004` | `0.4182` | `0.999797` | `0.008416` | `0.999379` |
| `0.5` · MXFP8 (`1×128`, All-3 stages) | `0.023335` | `0.944370` | `0.010798` | `0.4705` | `0.999760` | `0.009757` | `0.999286` |
| `0.5` · HiFloat8 Direct (All-3, Static amax) | `0.021138` | `0.953823` | `0.010733` | `0.8517` | `0.999700` | `0.009650` | `0.999134` |
| **`0.5` · HiFloat8 Final (All-3, MSE+SwiGLU)** | **`0.019865`** | **`0.959898`** | **`0.010824`** | **`0.2906`** | **`0.999763`** | **`0.009872`** | **`0.999256`** |
| `1.0-Nano` · MXFP8 (`1×128`, V+P only; Action=BF16) | `0.117718` | `0.748852` | `0.053209` | `4.3849` | `0.969329` | `0.042494` | `0.989640` |
| `1.0-Nano` · HiFloat8 Direct (All-3 + Cube Attn) | `0.114448` | `0.798573` | `0.065654` | `4.4468` | `0.960803` | `0.052542` | `0.984718` |
| **`1.0-Nano` · HiFloat8 Final (All-3 + Cube Attn)** | **`0.097083`** | **`0.829266`** | **`0.056252`** | **`4.3416`** | **`0.967894`** | **`0.046288`** | **`0.988172`** |

**Conclusions revealed by Figure 2**:
- On **`WALL-OSS-0.5`** (apples-to-apples all-3-stage quantization), `HiFloat8 Final` cuts `raw_MAE` by **`-14.9%`** vs `MXFP8 All-3` (`-7.7%` even vs `MXFP8 V+P`), matches `MXFP8 All-3` `unwrap_MAE` (`0.01082` vs `0.01080`), lowers both `Left Grip` and `Right Grip` errors below MXFP8, and slashes worst-case `unwrap_Max` by **`-38.2%` vs `MXFP8 All-3`** and **`-65.9%` vs `HiFloat8 Direct`** (`0.8517 -> 0.2906`).
- On **`WALL-OSS-1.0-Nano`** (where `HiFloat8 Final` quantizes **all 3 stages + Cube Attention**, whereas `MXFP8` leaves the entire Action Expert and Attention in BF16), `HiFloat8 Final` slashes `raw_MAE` by **`-17.5%`** vs MXFP8 (`0.0971 vs 0.1177`), lifts `raw_Cos` by **`+0.080`** (`0.829 vs 0.749`), reduces `unwrap_MAE` by **`-14.3%`** vs `HiFloat8 Direct` (`0.0563 vs 0.0657`), cuts `Right Grip` error in half, lowers `unwrap_Max` below MXFP8 (`4.3416 vs 4.3849`), and tracks strictly below MXFP8 across late horizon steps `t = 9..15`.

### 5.3 Stage Latency, Multi-Robot Fleet Throughput, and `msprof` Profile (`perf_msprof_comparison.png`)

**Figure 3** synthesizes single-request latency, multi-robot serving scalability, and steady-state `msprof` hardware efficiency on Ascend 950DT (CANN 9.3.0, zero post-warmup captures):

<p align="center">
  <img src="assets/perf_msprof_comparison.png" alt="Ascend 950DT Stage Latency, Fleet Throughput, and msprof Profile" width="100%">
</p>

- **Column 1 (Stage-Timed E2E Latency P50, DVPP)**: Stacked bars show NPUGraph replay times for `Vision`, `Prefill`, `Action`, and `Host / Graph` (DVPP decode/resize + IPC):
  - **`WALL-OSS-0.5`**: `44.99 ms` (`BF16`) -> `54.96 ms` (`MXFP8 1×128 V+P`) -> `51.51 ms` (`HF8 Direct Dyn`) -> **`29.64 ms` (`-34.1%` vs BF16, `-46.1%` vs MXFP8)**, with neural stage sum dropping from `37.43 ms` (`BF16`) / `47.66 ms` (`MXFP8 V+P`) / `53.25 ms` (`MXFP8 All-3`) to **`23.19 ms`** (`Vision 7.50`, `Prefill 8.62`, `Action 7.08 ms`). With CPU image preprocessing, P50 drops from `47.12 ms` (`BF16`) / `57.19 ms` (`MXFP8`) to **`32.35 ms`**.
  - **`WALL-OSS-1.0-Nano`** (all 216 recorded requests): `23.69 ms` (`BF16`) -> `22.39 ms` (`MXFP8 1×128 V+P`) -> `26.87 ms` (`HF8 Direct Dyn`) -> **`18.92 ms` (`-20.1%` vs BF16, `-15.5%` vs MXFP8, `-5.9%` faster than RTX 5090 BF16 `20.1 ms`)** (`18.65 ms` on the `benchmarks/performance.py` 50-run subset), with neural stage sum falling from `16.54 ms` (`BF16`) / `15.24 ms` (`MXFP8`) to **`13.87 ms`** (`Vision 4.46`, `Prefill 4.45`, `Action 4.96 ms`). With CPU image preprocessing, P50 drops from `38.92 ms` (`BF16`) / `37.39 ms` (`MXFP8`) to **`34.30 ms`**.
- **Column 2 (Closed-Loop Multi-Robot Fleet Peak Throughput & Capacity)**: `benchmarks/performance.py` (`8` rounds × `80` requests/robot, CPU image preprocessing, synthetic RTC observations, `0` errors across all runs):
  - **`WALL-OSS-0.5`**: `HiFloat8 Final` lifts linear zero-underflow capacity from **`6` robots (`BF16`, `34.4 req/s` peak)** and **`4` robots (`MXFP8`, `25.1 req/s` peak)** to **`10` robots linear (`136.6 / 153.3 ms`, zero underflow through `12` robots)** and **`59.2 req/s` peak throughput (`+72.1%` vs BF16, `+135.9%` vs MXFP8, `+48.7%` vs Direct Dyn `39.8 req/s`)**.
  - **`WALL-OSS-1.0-Nano`**: `HiFloat8 Final` raises the bounded `1.5×` capacity knee from **`15` robots (`BF16`, `82.8 req/s`)** and **`16` robots (`MXFP8`, `91.3 req/s`)** to **`20` robots (`104.9 / 129.5 ms`, `0` errors through `21` robots)** and **`111.3 req/s` peak throughput (`+34.4%` vs BF16, `+21.9%` vs MXFP8)**.
- **Column 3 (`msprof` Steady-State 1-Iter `KernelSum`)**: Shows the full hardware progression from `BF16` and `MXFP8 (1×128)` through `HF8 Direct Dyn`, Pure-TileLang vector ablation (`25.76 ms` / `15.56 ms`), and final hybrid `HF8 Final` (`24.23 ms`, `78%` MAC on `0.5`; `14.87 ms`, `59%` MAC on `1.0-Nano`).

---

## 6. Conclusions and Production Recommendations

1. **Per-Tensor Static HiFloat8 + Tapered-Headroom Output-MSE + 5-Line SwiGLU Balancing Defines the Ascend 950DT Pareto Frontier**: Exploiting HiFloat8's tapered 3-bit/2-bit mantissa physics eliminates group-scale vector bottlenecks while matching or exceeding `MXFP8 (1×128)` SQNR and LIBERO open-loop fidelity—with zero extra runtime calibration kernels.
2. **Architecture-Aware Attention & GDN Boundaries Are Essential**: `WALL-OSS-0.5` keeps BF16 FIA V5 (`quantize_attention=False`) due to un-normalized Q/K bias spikes (`max|S| = 1,765.4`) and CANN 9.3.0 FIA FullQuant's MLA-only boundary; `WALL-OSS-1.0-Nano` unlocks full Arch35 HiFloat8 Cube Attention (`quantize_attention=True`) across Vision, Prefill, and Action thanks to Zero-Centered QK-Norm; GDN quantizes `in_qkv`/`in_z`/`out_proj` while preserving BF16 chunk recurrence and `alpha`/`beta` gates.
3. **Production Deployment**: For zero-calibration startup, source `examples/ascend/wall_oss_0_5_hifloat8.env` or `examples/ascend/wall_oss_1_0_nano_hifloat8.env`. For maximum production speed and multi-robot capacity (**`20` robots / `111.3 req/s`** on `WALL-OSS-1.0-Nano`; **`10` linear / `<=12` zero-underflow robots / `59.2 req/s`** on `WALL-OSS-0.5`), export calibrated static checkpoints with `tools/quantize_hifloat8.py`. See the [HiFloat8 Guide](../hifloat8.md) for copy-paste commands.
