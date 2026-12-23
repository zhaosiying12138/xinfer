# HiFloat8 on Ascend 950DT

English | [简体中文](hifloat8.zh-CN.md)

XInfer provides native Ascend 950DT (`ascend950dt9582`, CANN 9.3.0) **HiFloat8 (`HiF8`)** quantization for both `WALL-OSS-0.5` and `WALL-OSS-1.0-Nano`, outperforming both **BF16** and **MXFP8 (`1×128`)** in single-request latency, multi-robot fleet throughput, hardware AI Core efficiency, and LIBERO open-loop fidelity. See the full [Technical Research Report](reports/ascend_950dt_hifloat8_vla_report.md) for mathematical derivations, `msprof` kernel traces, and visual comparisons.

## Quick start

### Out-of-the-box Direct Dynamic HiFloat8

Quantize linear weights at load time from any BF16 checkpoint without a calibration dataset by passing `quantization="hifloat8"` (or sourcing the bundled `.env` recipes):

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

Both `examples/ascend/wall_oss_0_5_hifloat8.env` and `examples/ascend/wall_oss_1_0_nano_hifloat8.env` set `ASCEND_MODEL_OPTIONS='{"quantization":"hifloat8","image_preprocess_device":"gpu"}'` for hardware DVPP image decoding and resizing.

### Static MSE + SwiGLU Balanced Checkpoint (`HiFloat8 Final`)

For maximum serving speed (`-34.1%` / `-20.1%` E2E DVPP latency vs BF16, `+135.9%` / `+21.9%` peak fleet throughput vs MXFP8) and zero dynamic per-tensor reduction overhead, export a calibrated static per-tensor checkpoint using `tools/quantize_hifloat8.py`:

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

Once exported, `quantization_config.json` (schema v1) auto-discovers static per-tensor execution (and `quantize_attention` policy) whenever that checkpoint directory is served with `--model-options '{"quantization":"hifloat8","image_preprocess_device":"gpu"}'`.

## Format physics and precision vs MXFP8 (`1×128`)

Ascend 950DT hardware stores HiFloat8 as `uint8` (`torch_npu.hifloat8`, `ACL_HIFLOAT8`) decoded from the silicon-exact 256-entry LUT (`xinfer/ops/reference/hifloat8.py`) with round-half-away-from-zero:

| Range | Precision regime | Dynamic range coverage | Role in VLA PTQ |
|---|---|---|---|
| `[0.0625, 16.0]` | **3-bit mantissa** (8 levels/octave) | Dense `256×` linear core (`HIFLOAT8_DYN_MAX = 16.0`) | ~31.5 dB local SQNR across bulk weights & activations |
| `(16.0, 256.0]` | **2-bit mantissa** | Moderate outlier tail | Preserves infrequent spikes without saturation |
| `(256.0, 32768.0]` | **1-bit mantissa** (`0x6e = 32768.0`) | Extreme outlier ceiling | Prevents `NaN`/`Inf` clamping while isolating outliers |

Unlike E4M3 `MXFP8 (1×128)` (where one power-of-two `E8M0` scale byte is shared across 128 columns and repeated into four 32-column CANN slots, adding `SWIZZLE` metadata loads and `27.3 ms` of `KERNEL_AIVEC` group-quantization traffic on `WALL-OSS-0.5`), **per-tensor HiFloat8** uses a single continuous `float32` scalar scale per tensor (`pertoken_scale=None`), eliminates auxiliary activation scale buffers in static mode, and achieves higher average Weight & Activation SQNR (`31.54 dB` weights, `31.56–31.61 dB` activations vs MXFP8 `31.51 dB` / `31.46–31.52 dB`).

## Static calibration: tapered-headroom Output-MSE & algebraic SwiGLU balancing

Pure `amax / 16.0` static calibration suffers two avoidable errors on VLA backbones:

1. **Outlier-dominated activation scaling**: Rare sink-token or vision-patch peaks push `amax / 16.0` upward, starving normal tokens of mantissa precision inside `[0.0625, 16.0]`.
2. **SwiGLU `mlp.down` activation crests**: Unbalanced `SiLU(x W_gate^T) ⊙ (x W_up^T)` channels produce extreme per-channel crests (`> 16×` median), pulling `mlp.down` activation SQNR below MXFP8.

`tools/quantize_hifloat8.py` resolves both offline with **zero extra runtime kernels**:

- **Tapered-Headroom Balanced Output-MSE `act_scale`**: Using multi-trajectory stratified + peak-outlier reservoir activation samples, each layer solves a 1D search over candidate `act_scale` values bounded below by `s_min = max(act_amax / 128.0, MIN_SCALE)`—keeping outliers cleanly inside HiFloat8's 2-bit `[8, 128)` tapered band while centering bulk tokens inside the 3-bit `[0.125, 8)` core—minimizing a balanced global + per-token relative output error `0.5 · rel_L2(Y) + 0.5 · mean_t(rel_L2(Y_t))`.
- **Gated 5-Line Algebraic SwiGLU Balancing**: For high-crest SwiGLU `mlp.down` layers (`crest >= 16.0`), the exact algebraic identity `(SiLU(x W_gate^T) ⊙ (x (s^-1 W_up)^T)) (W_down diag(s))^T ≡ y` absorbs per-channel scale factors `s_j` directly into `up_proj` and `down_proj` weights across candidate weight-growth caps (`1.10, 1.50, 2.20`), gated on `w_sqnr >= 30.8 dB` and strict output-loss improvement (`loss_after < 0.99 * loss_before`).

## Ascend 950DT 39-kernel architecture

All HiFloat8 native operators live in `xinfer/ops/backends/ascend/hifp8/` (Python routing & `_native.derived` scale/bias/gamma caching) and `xinfer/ops/backends/ascend/src/hifp8/` (C++ ABI & kernel sources), with zero modifications to the TileLang compiler (only a 30-line `dav-3510` `ROUND_H` -> `asc_float2hif8_rna_sat` overload in the checked-in template header `simd_inst.h`), zero `.asc` files outside `src/hifp8/`, and zero intrusion into NVIDIA/CUDA or shared model layers:

- **20 Pure TileLang `.py` vector kernels**: Dynamic quantizers (`hf8_dynamic_quant`, `hf8_dyn_quant_small`, `hf8_dyn_swiglu_small`, `hf8_dyn_rmsnorm_small`, coremax reducers, `hf8_scale_to_qparam{,_bias}`), `hf8_modulated_rmsnorm_quant`, `hf8_gdr_gate_rmsnorm_quant`, `hf8_qkv_norm_rope_kvcache`, and `hf8_quant_prompt_kv`.
- **13 `STATIC_ASCENDC` runtime-shape-generic hot vector `.asc` kernels** (`_vec_static_common.h`): Static quantizers and fused Norm / SwiGLU / GeLU-tanh / AdaRMSNorm / QKV-RoPE epilogues plus 3-plane Vision QKV dynamic quant (`hf8_dyn_coremax` + `hf8_dyn_quant_from_coremax`), delivering `-1.53 ms` on `WALL-OSS-0.5` and `-0.69 ms` on `WALL-OSS-1.0-Nano` over pure TileLang vector lowering via L2 cache-mode control, dynamic `shm` tiling, register-resident chunking, pre-scaled `gamma * inv_s` folding, and 2D strided `ub2gm` stores.
- **6 `STATIC_ASCENDC` Cube `.asc` kernels** (`_cube_attn_common.h`): `hf8_smallm_cube` (Action Expert small-M GEMM) and 5 Arch35 `hifloat8_t` Cube Attention kernels (`hf8_cube_segment_vision_d64` with `for_proj` `emit_hf8=1`, `hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, and `hf8_action_splitkv_reduce_gate_d256`).
- **Pre-packed `FRACTAL_NZ` + `uint64` scale ABI**: Weights are cast once at load time to `FRACTAL_NZ` (`format=29`) with pre-encoded `uint64` scalar descriptors cached in `_native.derived`, dispatching straight into CANN 9.3.0 `aclnnQuantMatmulV5` with zero runtime `TransData`.

Official unmodified CANN operators (`aclnnQuantMatmulV5`, `aclnnFusedInferAttentionScoreV5`, `aclnnChunkGatedDeltaRule`, `npu_quantize`, `npu_format_cast`) follow [cann/ops-nn](https://gitcode.com/cann/ops-nn) and [cann/ops-transformer](https://gitcode.com/cann/ops-transformer).

## Attention & GDN quantization boundary

Quantizing Attention and Gated DeltaNet (`GDN`) differs fundamentally across the two VLA architectures:

- **`WALL-OSS-0.5` (`quantize_attention=False`)**: Qwen2.5-VL lacks QK-Norm and carries large un-normalized `Q`/`K` biases (`max |S| = 1,765.4`). Per-tensor HiFloat8 shifts softmax logits by `|ΔS| ≈ 40`, collapsing Attention Output SQNR to `9.09 dB` (prefill) / `12.67 dB` (action). Furthermore, CANN 9.3.0 `aclnnFusedInferAttentionScoreV5` FullQuant supports MLA (`Mode 18`) only while GQA requires KV-antiquant. Although Key-Mean Centering (`K_tilde = K - mean(K)` via softmax shift invariance) mathematically rescues offline Attention SQNR by `+22.7 dB`, keeping `WALL-OSS-0.5` Attention on BF16 FIA V5 (`1.697 ms/it`) yields zero softmax drift and maximum throughput.
- **`WALL-OSS-1.0-Nano` (`quantize_attention=True` in `HiFloat8 Final`)**: Native Zero-Centered RMS QK-Norm tightly bounds pre-softmax logits (`max |S| = 14.6–19.7`), achieving `31.11 dB` min / `32.41 dB` mean Prefill Attention SQNR and `26.57 dB` min / `29.22 dB` mean Action Attention SQNR. `HiFloat8 Final` therefore enables our custom Arch35 HiFloat8 Cube Attention kernels across Vision (with fused 3-plane QKV dynamic quant + `for_proj` `emit_hf8=1`), Prefill, and Action.
- **Gated DeltaNet (`WALL-OSS-1.0-Nano`, 18 layers)**: `in_proj_qkv`, `in_proj_z`, and `out_proj` run in static HiFloat8 (`31.23–31.38 dB` SQNR), while the sequential recurrence scan (`quantize_gdn=False`, `aclnnChunkGatedDeltaRule`) and tiny exponential `in_a`/`in_b` (`alpha`/`beta`) projections (`quantize_alpha_beta=False`, `26.99 dB` BF16 vs `26.22 dB` quantized) stay in BF16.

## Validation and serving results

Summary on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, `captures_after_warmup == 0`, 40 LIBERO trajectories; `WALL-OSS-1.0-Nano` single-request P50 over all 216 recorded requests, `WALL-OSS-0.5` over 50 `flow` + `rtc` runs):

| Model & Mode | LIBERO `raw_MAE` | LIBERO `unwrap_MAE` | 1-Req DVPP P50 (ms) | Fleet Capacity (robots) | Peak Throughput | `msprof` KernelSum |
|---|---:|---:|---:|---:|---:|---:|
| `WALL-OSS-1.0-Nano` · BF16 | — | — | `23.69` | `15` | `82.8 req/s` | `17.44 ms` |
| `WALL-OSS-1.0-Nano` · MXFP8 (`1×128`, V+P) | `0.117718` | `0.053209` | `22.39` | `16` | `91.3 req/s` | `16.12 ms` |
| `WALL-OSS-1.0-Nano` · HiFloat8 Direct Dyn (+Attn) | `0.114448` | `0.065654` | `26.87` | `15` | `82.5 req/s` | `21.10 ms` |
| **`WALL-OSS-1.0-Nano` · HiFloat8 Final (+Cube Attn)** | **`0.097083`** (`-17.5%`) | **`0.056252`** (`-14.3%` vs Direct) | **`18.92`** (`-20.1%` / `-15.5%`) | **`20`** (`+33.3%` / `+25.0%`) | **`111.3 req/s`** (`+34.4%` / `+21.9%`) | **`14.87 ms`** |
| `WALL-OSS-0.5` · BF16 | — | — | `44.99` | `6` | `34.4 req/s` | `38.80 ms` |
| `WALL-OSS-0.5` · MXFP8 (`1×128`, V+P / All-3) | `0.021527` / `0.023335` | `0.009004` / `0.010798` | `54.96` | `4` | `25.1 req/s` | `48.86 ms` |
| `WALL-OSS-0.5` · HiFloat8 Direct Dyn | `0.021138` | `0.010733` | `51.51` | `7` | `39.8 req/s` | `45.88 ms` |
| **`WALL-OSS-0.5` · HiFloat8 Final (Static)** | **`0.019865`** (`-14.9%` vs All-3) | **`0.010824`** (`max -38.2%`) | **`29.64`** (`-34.1%` / `-46.1%`) | **`10`** (`0` uf `<=12r`) | **`59.2 req/s`** (`+72.1%` / `+135.9%`) | **`24.23 ms`** |
