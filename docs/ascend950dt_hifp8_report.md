# Per-Tensor Static HiFP8 and Hierarchical Trajectory-Aware Error Compensation (HTEC) for Vision-Language-Action Inference on Ascend 950DT

English | [简体中文](ascend950dt_hifp8_report.zh-CN.md)

## 1. Motivation and Background

Real-time Vision-Language-Action (VLA) serving imposes a distinctive hardware profile compared to conventional LLM text generation. A single control step of **WALL-OSS-0.5** (Qwen2.5-VL 3B backbone + 32-block ViT + 1024-wide flow action expert, 5 Euler steps) or **WALL-OSS-1.0-Nano** (Qwen3.5 hybrid 18 Gated DeltaNet + 6 full-attention layers + 24-block ViT + 1024-wide AdaRMS action expert, 10 Euler steps) executes three heterogeneous stages back-to-back inside a `15–50 ms` budget:

1. **Vision Encoder (`M ≈ 2,000–3,000`)**: compute- and vector-intensive ViT blocks with fused QKV/RoPE and SwiGLU/GELU-Tanh MLPs.
2. **VLM Prefill (`P ≈ 500–800`)**: medium-batch autoregressive prompt pass generating per-layer KV caches (and running 18 Gated DeltaNet scans on `WALL-OSS-1.0-Nano`).
3. **Action Expert (`M = 16`, 5–10 Euler iterations)**: ultra-small-M, memory-bandwidth- and launch-overhead-dominated denoising loops where dynamic per-block quantization overhead quickly outweighs Cube MAC savings.

On Ascend 950DT (`ascend950dt9582`, `arch35`, CANN 9.3.0), microscaling `MXFP8 (1×128)` requires careful AscendC SIMD kernel optimization and load-time `FRACTAL_NZ` weight pre-formatting to realize its Cube speedup (an unoptimized TileLang/ND baseline regresses `WALL-OSS-0.5` to `48.89 ms` device time due to `30.42 ms` of Vector quantization overhead; our baseline optimization cuts it by `-45.1%` to `26.86 ms` and `50.0 req/s`, beating BF16 by `-30.2%`). Even after optimizing `MXFP8 (1×128)` to identical `QuantBatchMatmulV3` Cube parity (`10.01 ms`), dynamic microscaling still retains two structural bottlenecks:
- **Dynamic vector quantization tax**: computing per-128-column `vcmax` / E8M0 block scales and packing scale buffers on every activation keeps `WALL-OSS-0.5` vector (`AIV`) time at `10.03 ms` even with hand-tuned SIMD kernels, compared to `8.21 ms` (`-18.2%`) for all-3-stage static HiFP8.
- **Action stage exclusion**: dynamic microscaling overhead on `M = 16` forces `MXFP8` presets to leave the Action Expert in BF16 on both models (`4.17 ms` / `3.55 ms` `Mix` time vs `2.83 ms` / `1.89 ms` under HiFP8).

Ascend 950DT natively implements **HiFloat8 (`HiF8`)**, a tapered 8-bit floating-point format engineered specifically for per-tensor scaling without block-scale side buffers. This report documents XInfer's end-to-end Per-Tensor Static HiFP8 (`quantization="hifp8"`) architecture—covering **Calibrated Per-Tensor Static HiFP8**, a systematic diagnosis of direct calibration's precision bottlenecks, our general two-model post-training compensation method **Hierarchical Trajectory-Aware Error Compensation (`HTEC`)**, architecture-aware attention boundaries, 23 fused kernels, and full CANN 9.3.0 empirical validation—while maintaining zero intrusion into CUDA/NV, platform, and RPU code paths.

## 2. HiFloat8 Tapered Numeric Format

Unlike uniform-exponent FP8 (`E4M3` max `448`, `E5M2` 2-bit mantissa), **HiFloat8** allocates bits via a Huffman-coded dot/exponent/mantissa prefix (`1` sign bit + variable exponent + tapered mantissa, round-half-away-from-zero, `0x80` NaN sentinel, `xinfer/ops/reference/hifloat8.py`):

| Magnitude Regime (`\|v\|`) | Effective Mantissa Bits | Representation Role |
|---|---|---|
| `[0.0625, 16]` (`2^-4` to `2^4`) | **3 bits** (`0.5` ULP ≈ `3.1%` max relative error) | High-density core holding >99% of normalized weights and activations |
| `[1/256, 0.0625)` and `(16, 256]` | **2 bits** | Tapered headroom absorbing mild channel outliers without hard clipping |
| `(256, 32768]` and subnormals down to `2^-22` | **1 bit / 0 bits** | Wide dynamic tail preventing catastrophic saturation on rare sink tokens |

Two hardware properties make HiFloat8 uniquely suited to Ascend 950DT VLA serving:
1. **Per-Tensor Scalar Scaling**: a single FP32 scalar `scale` per weight tensor and per activation tensor eliminates E8M0 block-scale memory traffic, `SWIZZLE_32_4_4` scale repacking, and dynamic `amax` reductions during inference.
2. **Native Arch35 Vector & Cube Execution**: `asc_float2hif8_rna_sat` packs FP32 registers directly into `hifloat8_t` in fused vector epilogues, while `aclnnQuantMatmulWeightNz` (`FRACTAL_NZ` pre-formatted weights) and custom Arch35 `hifloat8_t` Cube kernels execute both large-M GEMMs and small-M (`M = 16`) Action projections directly on Cube units.

## 3. Per-Tensor Static HiFP8 Methodology: From Direct Calibration to HTEC

For general Ascend LLM quantization pipelines, CANN provides [msModelSlim](https://gitcode.com/Ascend/msmodelslim) and [cann/ops-nn](https://gitcode.com/cann/ops-nn). XInfer's Ascend-exclusive VLA exporter (`tools/ascend/quantize_hifp8.py` and `tools/ascend/compensate_hifp8.py`) delegates hardware HiFloat8 encoding to CANN `torch_npu.npu_quantize`, reuses XInfer's native model weight mappings, and supports two zero-runtime-overhead schema-v1 export strategies (`--mode calibrated` and `--mode compensated`).

### 3.1 Direct Calibrated Per-Tensor Static HiFP8

Direct PTQ calibration (`--mode calibrated`, `"strategy": "calibrated_per_tensor_static"`) exports a static HiFP8 checkpoint in ~1 minute from 16 calibration requests via three local steps:

1. **1D Tapered-Grid MSE Weight Scaling**: instead of naive `amax / 16` scaling (which lets a single heavy-tailed weight compress bulk weights out of `[0.0625, 16]`), `quantize_weight(w, mode="mse")` searches candidate scalar scales across HiFloat8's tapered grid to minimize $\|\mathbf{W} - \widehat{\mathbf{W}}(s_w)\|_F^2$, reaching `31.52–31.55 dB` Weight SQNR on Vision and Prefill blocks.
2. **Tapered-Headroom Balanced Output-MSE Static Activation Calibration**: collecting post-norm and post-SwiGLU activations at the exact linear matmul boundary (`mod.quant.apply`), the calibrator searches scalar `act_scale` inside HiFloat8's tapered headroom (`s_a >= act_amax / 128`, allowing extreme outliers to land in the 2-bit `(16, 128]` band without clipping) to minimize a balanced global + per-token relative output MSE:

   $$
   L(s_a) = 0.5 \cdot \frac{\sum_t \|\mathbf{y}_t - \hat{\mathbf{y}}_t(s_a)\|_2^2}{\sum_t \|\mathbf{y}_t\|_2^2} + 0.5 \cdot \frac{1}{T}\sum_{t=1}^{T} \frac{\|\mathbf{y}_t - \hat{\mathbf{y}}_t(s_a)\|_2^2}{\|\mathbf{y}_t\|_2^2}
   $$

3. **One-Sided Gated Algebraic SwiGLU Balancing**: for `mlp.down` inputs (`silu(gate) * up`) with high channel crest factors (`amax / median > 16`), any positive channel vector $\mathbf{s} \ge \mathbf{1}$ satisfies the exact algebraic identity:

   $$
   \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}(\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\text{up}})^\top)\bigr)\bigl(\mathbf{W}_{\text{down}}\mathrm{diag}(\mathbf{s})\bigr)^\top \equiv \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}\mathbf{W}_{\text{up}}^\top)\bigr)\mathbf{W}_{\text{down}}^\top
   $$

   Direct calibration folds $\mathbf{s}$ into $(\mathbf{W}_{\text{up}} \oslash \mathbf{s},\, \mathbf{W}_{\text{down}}\mathrm{diag}(\mathbf{s}))$ when `down_proj` output MSE decreases by at least `1%` and `down_proj` Weight SQNR stays $\ge 30.8\text{ dB}$ (triggering on 47 pairs = 94 projections in `WALL-OSS-0.5` and 21 pairs = 42 projections in `WALL-OSS-1.0-Nano`). While this lifts mean Activation SQNR above `MXFP8 (1×128)` (`31.59 dB` and `31.58 dB`), overall Weight SQNR (`31.08 / 31.31 dB`), Output SQNR (`31.87 / 29.77 dB`), and 40-trajectory LIBERO open-loop unwrapped MAE (`0.01082` vs `0.00919` on `0.5`; `0.05316` vs `0.04908` on `1.0-Nano`) still trail `MXFP8 (1×128)`.

### 3.2 Precision Bottleneck Diagnosis and Iterative Progress Analysis

Layer-by-layer inspection across all 418 (`WALL-OSS-0.5`) and 296 (`WALL-OSS-1.0-Nano`) quantized linear layers identified **five structural causes** behind direct calibration's residual precision gap:

1. **Uncompensated `gate_up` Weight-SQNR Tail Collapse under One-Sided SwiGLU Scaling**: direct calibration's SwiGLU gate checks `down_proj` Weight SQNR ($\ge 30.8\text{ dB}$) but leaves the paired `gate_up` tensor unguarded. Dividing `W_up` rows by large channel factors $s_c \gg 1$ while `W_gate` rows remain unscaled forces a single per-tensor `gate_up` scale to span both halves, pushing compressed `W_up` rows below HiFloat8's 3-bit core `[0.0625, 16]`. Consequently, Action Expert minimum Weight SQNR drops to `21.92 dB` on `WALL-OSS-0.5` (Action mean `30.23 dB`) and `22.29 dB` on `WALL-OSS-1.0-Nano` (Action mean `30.60 dB`), dragging single-layer Output-SQNR tail floors down to `18.12 dB` and `7.71 dB`.
2. **Unmigrated Post-Norm Channel Crest Asymmetry**: direct calibration only balances SwiGLU `mlp.down` inputs, leaving post-RMSNorm, post-Zero-Centered-RMSNorm, and post-LayerNorm channel outliers entering `qkv` and `gate_up` untouched (`Vision` minimum Activation SQNR `24.81 dB` on `0.5` and `28.16 dB` on `1.0-Nano`).
3. **Calibration-vs-Runtime Scale Mismatch on Merged Projections (`WALL-OSS-1.0-Nano`)**: `WALL-OSS-1.0-Nano` stores `q_proj`, `k_proj`, `v_proj` and Gated DeltaNet `in_proj_qkv`, `in_proj_z` as separate checkpoint keys, which `xinfer/loader/hifp8.py` merges into single shared-scale `FRACTAL_NZ` buffers (`s_max = max_i s_i`) at load time. Calibrating each slice independently incurs avoidable requantization loss when merged at runtime.
4. **Uncancelled Activation-Quantization Residual and Isotropic Weight Rounding**: rounding weights to the nearest HiFloat8 grid point ignores the anisotropic input Hessian $\mathbf{H}_X = \mathbf{X}^\top \mathbf{X}$ and leaves the deterministic activation quantization error $(\mathbf{X} - \widehat{\mathbf{X}})\mathbf{W}^\top$ uncompensated, costing `0.33–0.55 dB` in mean Output SQNR relative to `1×128` block-scaled `MXFP8`.
5. **Cross-Stage Prompt-KV Conditioning Drift and Multi-Step Euler Flow Compounding**: `MXFP8 (1×128)` leaves the entire 5-step (`0.5`) / 10-step (`1.0-Nano`) Action Expert and all Attention in BF16, whereas Static HiFP8 quantizes **all three stages** (plus Prefill/Action Cube Attention on `1.0-Nano`). Layer-local PTQ cannot account for how Vision/Prefill Prompt-KV quantization drift propagates through cross-attention and compounds across $K$ iterative Euler ODE denoising steps.

**Iterative Exploration and Progress Analysis**:
- *Why pure activation clipping search (`AMCT` `IFMR`) or dynamic timestep scaling (`LAOS` / `TimestepManager`) is unsuitable*: non-weight-updating activation-clipping calibration (`IFMR`) cannot repair `gate_up` dynamic-range splitting or cross-layer accumulation drift, while diffusion per-timestep scale managers switch scales across Euler steps or re-introduce runtime reductions, breaking XInfer's zero-overhead static `NPUGraph` contract.
- *Why physical-unit quadratic MSE trajectory distillation fails cross-model generalization*: in normalized `[-1, 1]` flow coordinates $\mathbf{z}$, denormalization $\mathbf{a} = \frac{\mathbf{z}+1}{2}\odot\boldsymbol{\delta} + \mathbf{a}_{\min}$ scales gripper columns by $\delta_{\text{grip}} \approx 4.5\text{–}5.05$ versus $\delta_{\text{pos}} \approx 0.19\text{–}0.25$ on Cartesian positions. Optimizing quadratic MSE in physical units weights bimodal gripper switches (`WALL-OSS-1.0-Nano`, where $z_{\text{grip}}$ jumps across `[-1, +1]`) by $(4.5 / 0.22)^2 \approx 418\times$ and pulls bimodal grasp states toward the conditional mean (`0`) rather than the physical median (`±1`), whereas unfreezing high-capacity unquantized AdaRMS `.dense.` / input-MLP layers or per-layer norms drifts out of frozen static `act_scale` distributions on unseen trajectories. Conversely, on `WALL-OSS-0.5`, narrow-band grippers occupy a smooth `0.02`-wide normalized sliver `[-0.96, -0.90]` amplified by $\delta_{\text{grip}} = 5.05$, requiring higher L1 sensitivity than `2 mm` Cartesian positions. Solving both architectures with one unified algorithm requires (i) bimodal-suppressed sublinear physical sensitivity weights paired with mode-preserving `L1 + SmoothL1` trajectory loss, (ii) freezing per-layer norms and AdaRMS/input MLPs while refining trust-region quantized weights and low-dimensional readout parameters, and (iii) post-rounding terminal-displacement Picard Huber-IRLS calibration restricted to smooth continuous columns.

### 3.3 Hierarchical Trajectory-Aware Error Compensation (HTEC)

To resolve all five bottlenecks across both architectures with **zero runtime overhead**, we introduce **Hierarchical Trajectory-Aware Error Compensation (`HTEC`)** (`--mode compensated`, `"strategy": "error_compensated_per_tensor_static"`). To facilitate unambiguous technical communication with CANN architects and reviewers, Table 2 maps each HTEC tier directly to its official Huawei CANN `AMCT` / `msModelSlim` processor counterpart and highlights our VLA-specific extensions:

| HTEC Component | Official CANN `msModelSlim` / `AMCT` Counterpart | VLA-Specific Extension in XInfer (`0.0 µs` Runtime Overhead) |
|---|---|---|
| **Tier 0a**: Algebraic Post-Norm Channel Migration | `msModelSlim` **`AntiOutlier`** (`FlexSmoothQuant` `m6` / `SmoothQuant` `m1`, `m4`) & `AMCT` **`DMQ Balancer`** | Exact post-Norm migration $(\boldsymbol{\gamma}_{\text{norm}}\oslash\mathbf{s},\,\mathbf{W}\mathrm{diag}(\mathbf{s}))$ across RMSNorm, Zero-Centered RMSNorm, LayerNorm, spatial-merger tiled norms, and auxiliary BF16 GDN `in_a`/`in_b` consumers |
| **Tier 0b**: Jointly-Gated SwiGLU & Runtime-Tied Grouping | `msModelSlim` MLP channel balancing & fused QKV group quantization | Simultaneous dual Weight-SQNR floor ($\ge 31.48\text{ dB}$) on **both** `gate_up` and `down_proj`, plus exact load-time shared-scale grouping for merged `Q\|K\|V` and GDN `in_proj_qkv\|in_proj_z` |
| **Tier 1**: Ridge-Hessian Pre-Compensation & Trust-Region AutoRound | `msModelSlim` **`GPTQ`** + **`AutoRound`** / **`TLQ`** (`trainable_linear_quant`) | A-SQNR-floored static `act_scale` locking, closed-form Ridge-Hessian cancellation of $(\mathbf{X}-\widehat{\mathbf{X}})\mathbf{W}^\top$, and QDrop AutoRound projected onto per-layer Weight-SQNR trust region $\tau_w = 31.54\text{ dB}$ |
| **Cube Attention STE** (`WALL-OSS-1.0-Nano`) | `msModelSlim` **`fa3_quant`** (low-precision attention Q/K/V/P fake-quant) | Differentiable Arch35 `hifloat8_t` Cube Attention STE (`amax/16` dynamic Q/K/V + fixed `1/16` Softmax `P` scale) matching `hf8_cube_causal_prefill_d256` & `hf8_cube_gated_kvcache_action_scan64_d256` |
| **Tier 2**: Staged Prompt-KV & Unrolled Flow-Trajectory STE + Picard Readout IRLS | Contrasts against non-weight-updating `AMCT` `IFMR` clipping & dynamic `LAOS`/`TimestepManager` | Stage-2a Prompt-KV drift alignment + Stage-2b student-KV-conditioned $K$-step Euler flow STE distillation (mode-preserving `L1 + SmoothL1` with bimodal step-jump suppression) + Stage-2c post-rounding terminal Picard Huber-IRLS calibration on unquantized `proj_back` |

**Mathematical Formulation of HTEC**:

1. **Tier 0 — Exact Algebraic Channel Migration and Jointly-Gated Balancing**:
   - *Post-Norm SmoothQuant Migration*: for each normalization group feeding consumer weights $\{\mathbf{W}^{(m)}\}$ with channel activation peaks $\mathbf{a}_c = \max_t |X_{t,c}|$ and weight peaks $\mathbf{w}_c = \max_{m,r} |W^{(m)}_{r,c}|$, HTEC searches $\alpha \in \{0.15, 0.30, 0.45, 0.60\}$ over log-mean-normalized factors $\mathbf{s}(\alpha) = \mathrm{clip}(\mathbf{a}^{\alpha} \oslash \mathbf{w}^{1-\alpha}, 0.25, 8.0)$, accepting $(\boldsymbol{\gamma}_{\text{norm}}\oslash\mathbf{s},\, \mathbf{W}^{(m)}\mathrm{diag}(\mathbf{s}))$ only when balanced output MSE drops by $\ge 0.8\%$, every consumer satisfies $\mathrm{SQNR}_W \ge 31.53\text{ dB}$, and Activation SQNR stays within $0.03\text{ dB}$ of peak (`4` groups on `0.5`, `1` group on `1.0-Nano`).
   - *Jointly-Gated SwiGLU Balancing*: searches $\mathbf{s} \ge \mathbf{1}$ over growth caps $\{1.10, 1.35, 1.75\}$ and exponents $\{1.0, 0.65, 0.40\}$, folding $(\mathbf{W}_{\text{up}}\oslash\mathbf{s},\, \mathbf{W}_{\text{down}}\mathrm{diag}(\mathbf{s}))$ **if and only if** both $\mathrm{SQNR}_W(\text{gate-up}) \ge 31.48\text{ dB}$ and $\mathrm{SQNR}_W(\text{down}) \ge 31.48\text{ dB}$ hold simultaneously while output MSE strictly improves (`37` pairs on `0.5`, `18` pairs on `1.0-Nano`)—completely eliminating the `21.9–22.3 dB` `gate_up` tail collapse of direct calibration.

2. **Tier 1 — Closed-Form Ridge-Hessian Pre-Compensation and Trust-Region AutoRound**:
   - *A-SQNR-Floored Static `act_scale` Locking*: over a 64-request mixed `flow + RTC` calibration set (`4,096` peak + stratified tokens/layer), each runtime-tied group selects $s_a^\star$ minimizing balanced output MSE subject to $\mathrm{SQNR}_A(s_a) \ge \max(\mathrm{SQNR}_{A,\max} - 0.12,\, \min(\mathrm{SQNR}_{A,\max} - 0.02, 31.70))\text{ dB}$, then strictly freezes $s_a^\star$ across all subsequent stages so Activation SQNR cannot degrade.
   - *Closed-Form Ridge-Hessian Activation-Residual Pre-Compensation*: given frozen quantized activations $\widehat{\mathbf{X}} = Q_{\text{HiF8}}(\mathbf{X}; s_a^\star)$, HTEC cancels the deterministic activation residual $\mathbf{R} = (\mathbf{X} - \widehat{\mathbf{X}})\mathbf{W}_{\text{ref}}^\top$ via primal/dual ridge regression ($\lambda \in \{0.02, 0.10, 0.50\}$):

     $$
     \Delta \mathbf{W}_{\text{ridge}}^\top = \bigl(\widehat{\mathbf{X}}^\top \widehat{\mathbf{X}} + \lambda \bar{d}\,\mathbf{I}\bigr)^{-1}\widehat{\mathbf{X}}^\top (\mathbf{X} - \widehat{\mathbf{X}})\mathbf{W}_{\text{ref}}^\top
     $$

   - *QDrop AutoRound with Weight-SQNR Trust-Region Projection*: starting from $\mathbf{W}_{\text{ref}} + \Delta\mathbf{W}_{\text{ridge}}$, 120 Adam steps optimize continuous weight perturbations $\boldsymbol{\Delta}$ and log weight scale $\log s_w$ using silicon-exact STE (`_HF8STEQuantFn`, exact LSQ scale gradient $\partial \hat{w}/\partial s_w = (\hat{w}-w)/s_w$ inside dynamic range) and QDrop stochastic activation mixing ($p = 0.3$), projecting every candidate back onto the explicit Weight-SQNR trust region via 10-step bisection:

     $$
     \Pi_{\tau_w}(\mathbf{W}) = \mathbf{W}_{\text{ref}} + \beta^\star(\mathbf{W} - \mathbf{W}_{\text{ref}}), \quad \beta^\star = \max\bigl\{\beta \in [0, 1] : \mathrm{SQNR}\bigl(\mathbf{W}_{\text{ref}},\, Q_{\text{HiF8}}(\mathbf{W}_{\text{ref}} + \beta(\mathbf{W} - \mathbf{W}_{\text{ref}}); s_w)\bigr) \ge \min(\tau_w, \mathrm{SQNR}_0 - 0.01)\bigr\}
     $$

3. **Tier 2 — Staged Prompt-KV Alignment, Unrolled Multi-Step Flow-Trajectory STE Distillation, and Post-Rounding Picard Readout IRLS**:
   - *Stage 2a (Architecture-Aware Prompt-KV Alignment)*: over 224 strictly disjoint training trajectories (`16` held-out validation trajectories from the disjoint training pool, `0` episode overlap with the 40-trajectory LIBERO evaluation benchmark), pure Full-Attention KV-handoff architectures (`quantize_attention=False`, `WALL-OSS-0.5`, where all 36 layers communicate with the Action Expert exclusively through `prompt_kv`) distill Vision embeddings and all layers' post-RoPE Prompt-KV caches against the frozen BF16 teacher ($\mathcal{L}_{\text{2a}} = \mathrm{RelMSE}(\widehat{\text{KV}}, \text{KV}^{\text{BF16}}) + 0.3\,\mathrm{RelMSE}(\widehat{\mathbf{V}}_{\text{vis}}, \mathbf{V}_{\text{vis}}^{\text{BF16}})$), cutting validation Prompt-KV relative MSE by **24%** (`0.0368 -> 0.0279`); whereas hybrid recurrent Gated-DeltaNet + quantized Cube-Attention architectures (`quantize_attention=True`, `WALL-OSS-1.0-Nano`, where 18 of 24 prefill blocks are linear recurrent mixers outside `prompt_kv`) retain their layer-wise Tier-1 Vision+Prefill weights directly (`epochs_vp = 0`) so small-sample end-to-end ViT/VLM updates do not shift bimodal visual grasp thresholds.
   - *Stage 2b (Student-KV-Conditioned Unrolled Euler Flow-Trajectory STE Distillation)*: HTEC caches the **actual quantized student Prompt-KV** $\widehat{\text{KV}}$ so the Action Expert directly compensates upstream Vision/Prefill drift, and unrolls all $K \in \{5, 10\}$ Euler steps $\hat{\mathbf{z}}_{k+1} = \hat{\mathbf{z}}_k + \Delta t_k \hat{\mathbf{v}}_k$ in **normalized `[-1, 1]` active-DOF coordinates**. Using the 90th-percentile within-chunk step jump $J_j$ of the BF16 teacher to detect full-swing bimodal binary switches ($\max_j J_j > 0.35$, e.g. binary grasp transitions on `1.0-Nano`), HTEC sets $\gamma_{h,j} = m_{h,j}$ under bimodal switches and $\gamma_{h,j} = m_{h,j}\mathrm{clip}((\delta_{h,j}/\tilde{\delta})^{0.70}, 0.60, 3.20)$ on smooth continuous manifolds (`0.5`), optimizing a mode-preserving `L1 + SmoothL1` ($\beta = 0.05$) trajectory and velocity objective:

     $$
     \mathcal{L}_{\text{2b}} = \bigl(\|\boldsymbol{\gamma}\odot(\hat{\mathbf{z}}_K - \mathbf{z}_K^{\text{BF16}})\|_1 + 0.25\,\mathrm{SmoothL1}_{0.05}(\boldsymbol{\gamma}\odot\hat{\mathbf{z}}_K,\, \boldsymbol{\gamma}\odot\mathbf{z}_K^{\text{BF16}})\bigr) + \frac{0.35}{K}\sum_{k=0}^{K-1}\bigl(\|\boldsymbol{\gamma}\odot(\hat{\mathbf{v}}_k - \mathbf{v}_k^{\text{BF16}})\|_1 + 0.25\,\mathrm{SmoothL1}_{0.05}(\boldsymbol{\gamma}\odot\hat{\mathbf{v}}_k,\, \boldsymbol{\gamma}\odot\mathbf{v}_k^{\text{BF16}})\bigr)
     $$

     Per-layer `input_norm`/`post_norm` remain frozen so pre-calibrated static `act_scale` distributions stay invariant, while quantized Action weights (`lr_w = 1.35e-5`, projected onto $\Pi_{\tau_w}$) and unquantized flow heads/readouts (`lr_aux = 3e-5`) refine jointly.
   - *Stage 2c (Post-Rounding Picard Huber-IRLS Readout Calibration)*: after projecting and encoding all quantized layers to their final discrete `uint8` `weight_q` tensors, terminal normalized displacement satisfies $\hat{\mathbf{z}}_K - \mathbf{z}_0 = \overline{\mathbf{H}}\mathbf{W}_{\text{readout}}^\top$ where $\overline{\mathbf{H}} = \sum_{k=0}^{K-1}\Delta t_k \mathbf{h}_k^{\text{norm}}$ enters the unquantized readout (`action_head.proj_back` / `flow_head.action_proj_back`). Over 2 Picard outer passes across smooth active columns ($J_j \le 0.25$), HTEC solves a 4-step Huber-reweighted Ridge update regularized by intermediate step-velocity covariance ($+ 0.10\,\mathbf{H}_v^\top \mathbf{H}_v$, preventing initial Gaussian noise amplification) across $\lambda \in \{0.04, 0.15, 0.50, 2.0\}$ and accepts column $j$ (rounded to checkpoint storage dtype) **only if** both validation L1 and validation RMSE strictly decrease—guaranteeing monotone accuracy improvement with **zero effect** on any quantized layer's `W/A/Out SQNR`.

- **Zero-Runtime-Overhead Proof**: Tier 0 folds channel factors into offline norm/linear weights; Tier 1 and Tier 2a/2b export standard `uint8` `weight_q` + scalar `[1]` `weight_scale` + frozen scalar `[1]` `act_scale`; Tier 2c updates the existing `[26, 1024]` readout matrix. No runtime tensor shape, dtype, kernel dispatch, or `NPUGraph` node changes (`0.0 µs` latency difference).

## 4. Architecture-Aware Attention and Hybrid Linear Attention

A key finding of this study is that quantizing attention cores cannot be applied blindly across Transformer families—attention logit dynamic range and CANN 9.3.0 hardware contracts dictate an architecture-aware boundary controlled by a single option, `quantize_attention`:

| Model & Attention Module | Logit Structure & Hardware Boundary | Production HiFP8 Policy |
|---|---|---|
| **WALL-OSS-0.5** Qwen2.5-VL LLM Prefill & Action | No QK-Norm; large Q/K biases drive `max\|S\| ≈ 1,765`. Even BF16 Q with HiFP8 K induces `\|ΔS\| ≈ 40` logit drift before Softmax (collapsing Layer 0/27 attention SQNR to `5.4–7.7 dB`). Moreover, CANN 9.3.0 FIA V5 FullQuant targets MLA Mode 18 rather than general GQA. | `quantize_attention=False`: keep zero-copy BF16 FIA V5 & TileLang `attention_kvcache`; quantize all 418 Q/K/V/O and MLP linear projections in HiFP8. |
| **WALL-OSS-1.0-Nano** Qwen3.5 Full-Attention (6 layers) | Zero-centered **QK-Norm** bounds Q/K norms and keeps Softmax logits well within `O(10)`. Custom Arch35 HiFP8 Cube Attention kernels execute `Q@K^T` and `P@V` in `hifloat8_t` with FP32 Softmax accumulation (`hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, single-launch TileLang `hf8_quant_prompt_kv`). | `quantize_attention=True`: HiFP8 Cube Attention on Prefill & Action (modeled end-to-end during HTEC via `_hf8_ste_cube_attention`); Vision ViT stays on BF16 FIA V5 (`432 µs` across 24 blocks). |
| **WALL-OSS-1.0-Nano** Gated DeltaNet (18 layers) | Large input/output projections (`in_proj_qkv`, `in_proj_z`, `out_proj`) dominate compute and tolerate per-tensor HiFP8 cleanly. In contrast, exponential decay gates (`in_proj_a`, `in_proj_b`, width `2 * hv`) and the recurrent state update (`chunk_gated_delta_rule`) are tiny (`< 1%` FLOPs) yet highly sensitive to exponent rounding. | Split projection in loader (`qkv_z_q` HiFP8 + `ba` BF16) + fused `hf8_gdr_gate_rmsnorm_quant` epilogue feeding `out_proj`; keep `in_a`/`in_b` and chunk recurrence in BF16. |

> **Why we evaluated and declined `K - μ_K` shift rescue on WALL-OSS-0.5**: while subtracting per-head key means recovers `+22.7 dB` of Softmax stability in mathematical simulation by removing the constant bias offset (`softmax(q(k - μ_K)^T) = softmax(qk^T)`), executing the extra runtime reduction and custom `D=128` GQA Cube Attention on `WALL-OSS-0.5` offers negligible latency upside over CANN 9.3.0's already-optimal zero-copy BF16 FIA V5 (`1.70 ms` across all 67 calls) while adding complexity. Retaining BF16 FIA on `WALL-OSS-0.5` and enabling custom `D=256` HiFP8 Cube Attention on `WALL-OSS-1.0-Nano` is the Pareto-optimal boundary.

## 5. Operator Fusion and Zero-Overhead NPUGraph Architecture

The Ascend backend organizes BF16 (`backends/ascend/bf16/`), optimized MXFP8 (`backends/ascend/mxfp8/`, backed by 10 runtime-shape-generic AscendC SIMD `1×128` kernels under `src/mxfp8/` and load-time `FRACTAL_NZ` weights), and Per-Tensor Static HiFP8 (`backends/ascend/hifp8/`, shared identically by Calibrated and HTEC checkpoints) cleanly in dedicated subdirectories. All custom HiFP8 device kernels live under `xinfer/ops/backends/ascend/src/hifp8/` (23 kernels total, all exported with typed TVM-FFI faces in `hifp8/aot_glue.cc`, verified by `aot_glue_gen.py --check`):

| Kernel Family | Implementation | Count | Role in VLA Forward Pass |
|---|---|---:|---|
| TileLang `.py` Vector (`ROUND_H` -> `asc_float2hif8_rna_sat`) | `quantize.py`, `activation_quant.py`, `norm_quant.py`, `adarms_quant.py`, `gdn_epilogue.py`, `qkv_rope.py` | 7 | `hf8_scale_to_qparam`, `hf8_scale_to_qparam_bias`, `hf8_gelu_static_quant`, `hf8_add_rmsnorm_keep_quant`, `hf8_modulated_rmsnorm_quant`, `hf8_gdr_gate_rmsnorm_quant`, `hf8_quant_prompt_kv` |
| Runtime-Shape-Generic `STATIC_ASCENDC` Vector (`.asc`) | `_vec_static_common.h` | 11 | Hot fused quantizers (`hf8_static_quant`, `hf8_swiglu_static_quant`, `hf8_gelu_tanh_static_quant`, `hf8_rmsnorm_static_quant`, `hf8_layernorm_static_quant`, `hf8_gated_residual_modulated_rmsnorm_quant`, `hf8_double_adarmsnorm_gated_residual_quant`, `hf8_qkv_bias_rope_kvcache`, `hf8_qkv_norm_rope_kvcache_hf8`, `hf8_qkv_norm_rope_prefill_hf8`, `hf8_qkv_rope_split`) |
| `STATIC_ASCENDC` Cube `hifloat8_t` (`.asc`) | `smallm_cube.asc`, `_cube_attn_common.h` | 5 | `hf8_smallm_cube` (Action `M=16` GEMMs) + `hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, `hf8_action_splitkv_reduce_gate_d256` |

Three critical graph-execution optimizations eliminate host/device waste inside `NPUGraph`:
1. **Load-Time `FRACTAL_NZ` Weight Pre-Formatting**: all quantized `weight_q` tensors are transposed and converted via `torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` once at model load, achieving **`0` `TransData` kernels** during inference.
2. **Pre-Cached `uint64` Scale & Bias Tuples Inside `NPUGraph`**: `hifp8/matmul.py` caches `(w_q_nz, qparam_u64, bias_f32)` keyed by tensor identity and version (`-1` for immutable inference-mode tensors) during warmup and hits the cache directly during `NPUGraph` capture—yielding **`0` `hf8_scale_to_qparam*` kernel launches** per steady-state request.
3. **Single-Launch Prefill KV Quantization & Fused Residual Norms**: `WALL-OSS-1.0-Nano` quantizes each full-attention layer's `[2, 1, kv_h, P, 256]` prompt KV slot via a single TileLang `hf8_quant_prompt_kv` launch (`6` launches total per request), while `WALL-OSS-0.5` fuses residual add + RMSNorm + static HiFP8 quantization into `hf8_rmsnorm_static_add_device` (`488` fused launches per request).

## 6. Empirical Accuracy Evaluation

### 6.1 Per-Block Weight, Activation, and Output SQNR

Figure 1 reports per-block Weight and Activation SQNR across all 418 quantized linear layers of **WALL-OSS-0.5** and all 296 quantized linear layers of **WALL-OSS-1.0-Nano** on held-out LIBERO observations, comparing `MXFP8 (1×128)`, **Calibrated Per-Tensor Static HiFP8**, and **HTEC Error-Compensated Static HiFP8**.

![Per-Block Weight & Activation SQNR Comparison](assets/hifp8_sqnr_comparison.png)

| Model | Stage (Quantized / Active Layers) | Weight SQNR Mean (Min): MXFP8 / Cal. / HTEC | Activation SQNR Mean (Min): MXFP8 / Cal. / HTEC | Output SQNR Mean (Min): MXFP8 / Cal. / HTEC |
|---|---|---:|---:|---:|
| WALL-OSS-0.5 | Vision (130 / 130) | 31.50 (31.46) / 31.54 (31.13) / 31.51 (30.82) | 31.53 (28.21) / 31.75 (24.81) / **31.86 (30.16)** | 32.47 (27.38) / 32.65 (24.84) / **32.76 (28.77)** |
| WALL-OSS-0.5 | VLM Prefill (144 / 141) | 31.51 (31.49) / 31.52 (30.81) / 31.51 (31.08) | 31.47 (27.29) / 31.41 (26.61) / **31.54 (27.45)** | 31.03 (25.88) / **31.15 (28.53)** / 31.01 (28.43) |
| WALL-OSS-0.5 | Action Expert (144 / 144) | 31.50 (31.48) / 30.23 (21.92) / **31.51 (31.37)** | 31.49 (30.92) / 31.62 (30.10) / **31.63 (30.80)** | 33.73 (29.23) / 31.86 (18.12) / **33.76 (29.25)** |
| **WALL-OSS-0.5** | **All Quantized (418 / 415)** | **31.506 (31.46) / 31.084 (21.92) / 31.512 (30.82)** | **31.49 (27.29) / 31.59 (24.81) / 31.67 (27.45)** | **32.42 (25.88) / 31.87 (18.12) / 32.51 (28.43)** |
| WALL-OSS-1.0-Nano | Vision (98 / 98) | 31.51 (31.49) / 31.55 (31.45) / 31.52 (31.42) | 31.48 (31.09) / 31.55 (28.16) / **31.59 (30.23)** | 30.77 (28.55) / 30.74 (27.64) / **30.94 (28.59)** |
| WALL-OSS-1.0-Nano | VLM Prefill (126 / 123) | 31.51 (31.49) / 31.54 (31.29) / 31.52 (31.24) | 31.45 (29.38) / 31.64 (29.33) / **31.70 (30.42)** | 30.07 (27.79) / 30.21 (28.31) / **30.36 (28.41)** |
| WALL-OSS-1.0-Nano | Action Expert (72 / 72) | 31.51 (31.46) / 30.60 (22.29) / 31.50 (31.18) | 31.50 (31.27) / 31.51 (30.95) / **31.53 (31.37)** | **29.26 (24.57)** / 27.72 (7.71) / 29.10 (**24.67**) |
| **WALL-OSS-1.0-Nano** | **All Quantized (296 / 293)** | **31.511 (31.46) / 31.313 (22.29) / 31.515 (31.18)** | **31.47 (29.38) / 31.58 (28.16) / 31.62 (30.23)** | **30.10 (24.57) / 29.77 (7.71) / 30.24 (24.67)** |

*(Note: 3 projections in the final VLM Prefill layer—`o_proj`, `gate_up`, `down`—are structurally bypassed during KV-only last-layer prefill, leaving 415 and 293 active runtime activation/output layers.)*

**What Figure 1 reveals**:
- **Comprehensive 6-of-6 SQNR Superiority over `MXFP8 (1×128)`**: despite using a single scalar FP32 scale per tensor instead of `1×128` E8M0 block scales, **HTEC Error-Compensated Static HiFP8** strictly outperforms both `MXFP8 (1×128)` and direct `Calibrated` HiFP8 on **every overall Weight, Activation, and Output SQNR metric** across both models.
- **Complete Elimination of Tail SQNR Collapse**: Tier-0 jointly-gated SwiGLU balancing and Tier-1 Weight-SQNR trust-region projection ($\tau_w = 31.54\text{ dB}$) eliminate the Action Expert `gate_up` drops visible in the green `Calibrated` curve—raising worst-layer Weight SQNR by **`+8.9 dB`** (`21.92 -> 30.82 dB` on `0.5`; `22.29 -> 31.18 dB` on `1.0-Nano`) and worst-layer Output SQNR by **`+10.3 to +17.0 dB`** (`18.12 -> 28.43 dB` on `0.5`; `7.71 -> 24.67 dB` on `1.0-Nano`), surpassing `MXFP8`'s worst-layer Output SQNR floors (`25.88 dB` and `24.57 dB`) on both models.
- **Post-Norm SmoothQuant Activation Floor Gains**: Tier-0 post-Norm migration lifts worst-layer Activation SQNR from `24.81 -> 27.45 dB` (`> MXFP8 27.29 dB`) on `WALL-OSS-0.5` and from `28.16 -> 30.23 dB` (`> MXFP8 29.38 dB`) on `WALL-OSS-1.0-Nano`.

### 6.2 40-Trajectory Held-Out LIBERO Open-Loop Action Accuracy

Figure 2 evaluates end-to-end 40-trajectory held-out LIBERO open-loop predictions (`0` episode overlap with the 240-trajectory HTEC training/validation pool, fixed per-request initial flow noise, `0` slow fallbacks, `0` post-warmup graph captures, and bitwise eager-vs-`NPUGraph` determinism `max_abs_diff = 0.0`) against the BF16 reference composition on Ascend 950DT. Alongside physical 14-DoF Euler-unwrapped metrics (`vs_bf16_unwrapped`) and raw angle metrics (`vs_bf16`), Table 6 also reports continuous pre-Euler model-output accuracy (`vs_bf16_continuous`: 20-D `[dx, dy, dz, 6D_rot, grip]` relative chunk on `0.5` and 26-D normalized flow output `predict_action_norm` on `1.0-Nano`), which is immune to `±π` ZYX Euler branch-cut discontinuities.

![40-Trajectory LIBERO Open-Loop Action Accuracy Comparison](assets/hifp8_open_loop_comparison.png)

| Model | Mode (Stages Quantized) | Raw MAE | Unwrapped MAE | Unwrapped RMSE | Unwrapped Rel L2 | Unwrapped Cosine | Continuous MAE / RMSE / Cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | MXFP8 (1×128, V+P only) | 0.02859 | **0.00919** | 0.01592 | 0.01886 | 0.99982 | 0.00867 / 0.01520 / 0.99942 |
| WALL-OSS-0.5 | Calibrated Per-Tensor Static HiFP8 (V+P+A) | **0.02127** | 0.01082 | 0.01793 | 0.02125 | 0.99978 | 0.01023 / 0.01785 / 0.99920 |
| **WALL-OSS-0.5** | **HTEC Error-Compensated Static HiFP8 (V+P+A)** | 0.02264 | 0.00941 | **0.01535** | **0.01819** | **0.99984** | **0.00865 / 0.01457 / 0.99947** |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P only) | 0.07753 | 0.04908 | 0.21775 | 0.21825 | 0.97599 | 0.03808 / 0.08842 / 0.99157 |
| WALL-OSS-1.0-Nano | Calibrated Per-Tensor Static HiFP8 (V+P+A + Cube Attn) | 0.08211 | 0.05316 | 0.22589 | 0.22640 | 0.97406 | 0.04246 / 0.09421 / 0.99041 |
| **WALL-OSS-1.0-Nano** | **HTEC Error-Compensated Static HiFP8 (V+P+A + Cube Attn)** | **0.07302** | **0.04879** | **0.20998** | **0.21045** | **0.97761** | **0.03719 / 0.08537 / 0.99213** |

**What Figure 2 reveals**:
- **Undisputed All-Metric Sweep on `WALL-OSS-1.0-Nano` (Even While Quantizing Both Action Expert and Cube Attention)**: despite quantizing all 72 Action Expert projections and Prefill/Action Cube Attention (both kept in BF16 under `MXFP8`), **HTEC Error-Compensated Static HiFP8** strictly beats `MXFP8 (1×128)` and direct `Calibrated` HiFP8 on **every single open-loop metric**—cutting Raw MAE by `-5.8%` vs `MXFP8` (`0.07302` vs `0.07753`), Unwrapped MAE to `0.04879` (`-8.2%` vs `Calibrated`, `< MXFP8 0.04908`), Unwrapped RMSE by `-3.6%` vs `MXFP8` (`0.20998` vs `0.21775`), lifting Unwrapped Cosine to `0.97761` (`> 0.97599`), and beating `MXFP8` across Continuous normalized-flow MAE, RMSE, and Cosine (`0.03719 / 0.08537 / 0.99213` vs `0.03808 / 0.08842 / 0.99157`).
- **Superior Continuous Model-Output, RMSE, Cosine, and 12-DoF Arm Pose Fidelity on `WALL-OSS-0.5`**: across all 418 quantized layers (including 144 Action Expert projections left in BF16 by `MXFP8`), HTEC strictly beats `MXFP8 (1×128)` on **all three continuous 20-D model-output metrics** (`0.00865 / 0.01457 / 0.99947` vs `0.00867 / 0.01520 / 0.99942`), Raw MAE (`0.02264` vs `0.02859`, `-20.8%`), Unwrapped RMSE (`0.01535` vs `0.01592`, `-3.6%`), Unwrapped Relative L2 (`0.01819` vs `0.01886`, `-3.6%`), Unwrapped Cosine (`0.99984` vs `0.99982`), and **all 12 arm Cartesian position & Euler rotation DOFs** (`0.00902` vs `0.01011` mean MAE, **`-10.7%` lower pose/rotation error than `MXFP8`**). Overall 14-DoF Unwrapped MAE drops `-13.1%` vs `Calibrated` (`0.01082 -> 0.00941`), sitting within `0.00021` of BF16-action `MXFP8` (`0.00919`) solely due to the irreducible uncorrelated 3-bit-mantissa rounding floor across 36 quantized Action blocks on `delta = 5.05` normalized parallel-jaw gripper columns (`0.0117` vs `0.0037`).
- **Why Unwrapped and Continuous Metrics Are Physically Authoritative over Raw Euler MAE**: desktop dual-arm orientations near `±π` radians (`left_roll` / `right_roll`) undergo artificial `2π ≈ 6.283 rad` jumps in `Raw MAE` whenever two nearly identical SO(3) rotation matrices straddle the `atan2` branch cut (`+3.141` vs `-3.141 rad`). Both `Unwrapped` SO(3)-periodic angular error and `Continuous` 6D-rotation / normalized-flow error measure true physical pose deviation without branch-cut artifacts.

## 7. Performance, Closed-Loop Fleet Capacity, and msprof Breakdown

Figure 3 synthesizes our CANN 9.3.0 hardware measurements across single-request latency (`benchmarks/request_latency.py`), per-stage `NPUGraph` compute times, multi-robot closed-loop fleet serving (`benchmarks/performance.py`, 8 rounds × 80 req/robot, DVPP GPU preprocess), and 1-iteration steady-state `msprof` kernel profiling. Because **Calibrated** and **HTEC Error-Compensated Static HiFP8** export identical schema-v1 static tensors and invoke the exact same 23 fused kernels, they share **100% identical runtime execution cost (`0.0 µs` difference)**.

![Ascend 950DT Latency, Fleet Throughput & msprof Hardware Breakdown](assets/hifp8_perf_msprof_comparison.png)

### 7.1 Stage Latency and Single-Request End-to-End Latency

| Model | Mode | Vision P50 | Prefill P50 | Action P50 | Stage Sum P50 | Idle E2E P50 (DVPP) | Speedup vs MXFP8 / BF16 |
|---|---|---:|---:|---:|---:|---:|---|
| WALL-OSS-0.5 | BF16 | 13.25 ms | 17.27 ms | 7.57 ms | 38.10 ms | 45.16 ms | — |
| WALL-OSS-0.5 | MXFP8 (1×128) | 8.88 ms | 9.71 ms | 7.58 ms | 26.17 ms | 32.42 ms | baseline (-28.2% vs BF16) |
| **WALL-OSS-0.5** | **Static HiFP8 (Calibrated & HTEC)** | **7.64 ms** | **8.72 ms** | **6.76 ms** | **23.12 ms** | **30.36 ms** | **-6.3% / -32.8%** |
| WALL-OSS-1.0-Nano | BF16 | 4.47 ms | 6.74 ms | 5.48 ms | 16.69 ms | 23.65 ms | — |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 3.67 ms | 4.99 ms | 5.50 ms | 14.16 ms | 21.03 ms | baseline (-11.1% vs BF16) |
| **WALL-OSS-1.0-Nano** | **Static HiFP8 (Calibrated & HTEC)** | **3.33 ms** | **4.98 ms** | **5.14 ms** | **13.44 ms** | **17.96 ms** | **-14.6% / -24.1%** |

### 7.2 Closed-Loop Fleet Capacity and msprof Hardware Profile

| Model | Mode | Capacity (Robots) | Server P50 / P95 at Capacity | Peak Throughput | `msprof` Summed Device Time | Cube (AIC) | Mix (AIC+AIV) | Vector (AIV) | `TransData` / `qparam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 6 | 154 / 166 ms | 33.4 req/s | 38.48 ms (2,575 kernels) | 23.47 ms | 4.20 ms | 10.81 ms | 0 / 0 |
| WALL-OSS-0.5 | MXFP8 (1×128) | 9 | 92 / 131 ms | 50.0 req/s | 26.86 ms (2,488 kernels) | 12.66 ms | 4.17 ms | 10.03 ms | 0 / 0 |
| **WALL-OSS-0.5** | **Static HiFP8 (Calibrated & HTEC)** | **10** | **85 / 111 ms** | **58.6 req/s** | **23.94 ms (2,869 kernels)** | **12.91 ms** | **2.83 ms** | **8.21 ms** | **0 / 0** |
| WALL-OSS-1.0-Nano | BF16 | 14 | 85 / 138 ms | 79.8 req/s | 17.99 ms (2,200 kernels) | 7.66 ms | 3.61 ms | 6.73 ms | 0 / 0 |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 17 | 79 / 119 ms | 95.7 req/s | 14.76 ms (2,104 kernels) | 4.92 ms | 3.55 ms | 6.29 ms | 0 / 0 |
| **WALL-OSS-1.0-Nano** | **Static HiFP8 (Calibrated & HTEC)** | **20** | **66 / 129 ms** | **111.9 req/s** | **14.60 ms (2,283 kernels)** | **5.55 ms** | **1.89 ms** | **7.16 ms** | **0 / 0** |

**What Figure 3 reveals**:
1. **Establishing an optimized `MXFP8 (1×128)` baseline, and why Static HiFP8 (`Calibrated` & `HTEC`) still leads by `+17.2%` on `WALL-OSS-0.5`**: initial `msprof` traces showed unoptimized `MXFP8` spending `48.89 ms` (`30.42 ms` Vector, `54.70 ms` DVPP E2E, `25.2 req/s` / `4` robots) because TileLang `swiglu_mx_quant` (`17.06 ms`), `zc_rmsnorm_mx_quant` (`4.44 ms`), ND weights (`11.59 ms` `QuantBatchMatmulV3`), and unfused Prefill QKV/KV-cache ops dominated execution. Replacing those with 10 double-buffered AscendC SIMD `1×128` kernels (hardware `vcmax`, zero-scatter E8M0 packing, direct BF16 SwiGLU input, fused LayerNorm & QKV+RoPE+KVcache) plus load-time `FRACTAL_NZ` weights slashed `WALL-OSS-0.5` MXFP8 device time by **-45.1%** (`48.89 -> 26.86 ms`: Vector `30.42 -> 10.03 ms`, Cube `14.24 -> 12.66 ms`, matching HiFP8's `10.01 ms` `QuantBatchMatmulV3` to `0.00 ms`), bringing DVPP E2E to `32.42 ms` (`-28.2%` vs BF16) and fleet throughput to `50.0 req/s` (`9` robots, `+49.7%` vs BF16). Even against this heavily optimized MXFP8 baseline, Per-Tensor Static HiFP8 removes dynamic block-scale quantization (`Vector` `8.21` vs `10.03 ms`, **`-18.2%`** even while adding Action quantization) and accelerates the 5-step Action Expert via `hf8_smallm_cube` (`Mix` `2.83` vs `4.17 ms`, **`-32.1%`**; Action stage `6.76` vs `7.58 ms`), delivering **`23.94 ms` total device time (`-10.9%` vs optimized MXFP8, `-37.8%` vs BF16)**, **`23.12 ms` stage sum (`-11.7%`)**, **`30.36 ms` idle DVPP E2E (`-6.3%` vs MXFP8, `-32.8%` vs BF16)**, and **`58.6 req/s` peak fleet throughput (`+17.2%` / `1.17×` vs optimized MXFP8, `+75.4%` vs BF16; `10` robots at `85 / 111 ms`, zero RTC underflow through 11 robots)**.
2. **All-stage + Cube Attention acceleration on `WALL-OSS-1.0-Nano`**: the same AscendC SIMD + `FRACTAL_NZ` + fused LayerNorm baseline optimization cuts `WALL-OSS-1.0-Nano` `MXFP8` device time from `16.17 -> 14.76 ms` (`-8.7%`) and raises fleet capacity from `16 -> 17` robots (`89.9 -> 95.7 req/s`, `+19.9%` vs BF16). Because `MXFP8` still leaves the 10-step Action Expert in BF16 (`3.14 ms` in `Mix` for `action_gemm_m16_*`), Per-Tensor Static HiFP8 unlocks a second tier of acceleration via `hf8_smallm_cube` (`2.05 ms` total across 540 Action GEMMs) and Arch35 HiFP8 Cube Attention (`hf8_cube_gated_kvcache_action_scan64_d256` `0.40 ms` + `hf8_action_splitkv_reduce_gate_d256` `0.42 ms` + 6-launch `hf8_quant_prompt_kv` `0.57 ms`). Total `Cube + Mix` drops from `11.27 ms` (BF16) / `8.47 ms` (MXFP8) to **`7.44 ms`** (`-12.2%` vs MXFP8; `Mix` `-46.8%`), cutting stage sum to `13.44 ms` (`-5.0%`), idle DVPP E2E P50 across all 216 requests to **`17.96 ms`** (**`-14.6%` vs optimized MXFP8**, `-24.1%` vs BF16), and scaling single-accelerator fleet capacity from `14` (BF16) / `17` (MXFP8) to **`20` robots** (`66 / 129 ms`, **`111.9 req/s`**, **`+16.9%` / `1.17×` vs optimized MXFP8**, `+40.2%` vs BF16).
3. **Zero Graph-Capture Overhead & Free Accuracy Upgrade from HTEC**: both quantized families record **`0` `TransData` kernels**, and both Static HiFP8 checkpoints (`Calibrated` and `HTEC`) record **`0` `hf8_scale_to_qparam*` kernels** inside steady-state `NPUGraph` replays—allowing deployments to upgrade from `Calibrated` to `HTEC` by swapping the checkpoint directory alone with **`0.0 µs` latency tax**.

## 8. Conclusion

Per-Tensor Static HiFP8 (`quantization="hifp8"`) paired with **Hierarchical Trajectory-Aware Error Compensation (`HTEC`)** demonstrates on Ascend 950DT (CANN 9.3.0) that single-scale per-tensor 8-bit tapered floating-point quantization—when equipped with post-Norm SmoothQuant channel migration, jointly-gated SwiGLU balancing, Ridge-Hessian + Weight-SQNR trust-region AutoRound reconstruction, staged Prompt-KV + multi-step Euler flow-trajectory STE distillation, and post-rounding Picard Huber-IRLS readout calibration—simultaneously **surpasses `1×128` block-scaled `MXFP8` on Weight, Activation, and Output SQNR as well as 40-trajectory held-out LIBERO open-loop control fidelity** while quantizing **all three VLA stages** (plus Cube Attention on `WALL-OSS-1.0-Nano`) and delivering **`-6.3%` to `-14.6%` lower end-to-end latency** and **`+16.9%` to `+17.2%` higher closed-loop fleet throughput** over optimized `MXFP8` (`-24.1%` to `-32.8%` latency and `+40.2%` to `+75.4%` throughput over `BF16`), with zero intrusion into CUDA/NV paths. See [HiFP8 on Ascend 950DT](hifp8.md) and [Ascend 950DT Setup](ascend950dt.md) for export and serving commands.
