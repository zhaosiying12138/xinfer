# HiFP8 on Ascend 950DT

English | [简体中文](hifp8.zh-CN.md)

XInfer supports **Calibrated Per-Tensor Static HiFP8** and **HTEC Error-Compensated Per-Tensor Static HiFP8** (*Hierarchical Trajectory-Aware Error-Compensated Per-Tensor Static HiFP8*, `quantization="hifp8"`) on Huawei Ascend 950DT (`ascend950dt9582`, CANN 9.3.0) for **WALL-OSS-0.5** and **WALL-OSS-1.0-Nano**, with zero changes to CUDA/NV, platform, or RPU code paths. Both strategies export identical schema-v1 static tensors and execute through the exact same 23 fused Ascend 950DT kernels with `0.0 µs` runtime latency difference. For full numeric bottleneck diagnosis, official CANN algorithm mapping, mathematical formulation, and empirical benchmark breakdowns, see the [Ascend 950DT HiFP8 Technical Report](ascend950dt_hifp8_report.md).

## Overview

Ascend 950DT (`arch35`) provides native silicon support for **HiFloat8 (`HiF8`)**, a tapered 8-bit floating-point format with dynamic range `[-32768, 32768]` and `3-bit` mantissa precision across the high-density core `[0.0625, 16]`. Because a single per-tensor FP32 scale covers an entire matrix without per-block E8M0 scale buffers, Per-Tensor Static HiFP8 avoids the dynamic vector quantization overhead of `1×128` MXFP8 while quantizing all three VLA stages (`vision`, `prefill`, and `action`).

| Aspect | WALL-OSS-0.5 (`hifp8`) | WALL-OSS-1.0-Nano (`hifp8`) |
|---|---|---|
| Quantized linear layers | 418 (Vision ViT + Merger + VLM Prefill + Action Expert) | 296 (Vision ViT + Merger + GDN `in_qkv`/`in_z`/`out_proj` + Full-Attn + Action Expert) |
| Attention path (`quantize_attention`) | `False` (zero-copy BF16 FIA V5 & `attention_kvcache`) | `True` (Arch35 HiFP8 Cube Attention on Prefill & Action; Vision BF16 FIA V5) |
| High-precision retained layers | `vision.patch_embed`, `embed_tokens`, `action_head`, norms | `vision.patch_embed`, `embed_tokens`, GDN `in_a`/`in_b` & recurrence, AdaRMS `dense`, `flow_head`, norms |
| Offline outlier migration & balancing | Calibrated: 47 SwiGLU pairs (94 projections); HTEC: 4 SmoothQuant norm groups + 37 jointly-gated SwiGLU pairs (74 projections) | Calibrated: 21 SwiGLU pairs (42 projections); HTEC: 1 SmoothQuant norm group + 18 jointly-gated SwiGLU pairs (36 projections) |
| Custom Ascend 950DT kernels | 23 fused kernels in `src/hifp8/` (7 TileLang `.py` + 11 vector `.asc` + 5 Cube `.asc`) | Same 23-kernel `xinfer_kernels_ascend.so` build |

## Calibration, HTEC Error Compensation, and Export

For general LLM post-training quantization workflows on Ascend, refer to CANN's official quantization and operator repositories: [msModelSlim](https://gitcode.com/Ascend/msmodelslim) and [cann/ops-nn](https://gitcode.com/cann/ops-nn). XInfer ships an Ascend-exclusive VLA exporter (`tools/ascend/quantize_hifp8.py`, backed by `tools/ascend/compensate_hifp8.py`) that delegates hardware HiFloat8 encoding to CANN `torch_npu.npu_quantize`, reuses XInfer's model weight mappings, and writes schema-v1 `quantization_config.json` plus pre-quantized safetensors (`weight_q`, scalar `[1]` `weight_scale`, and scalar `[1]` `act_scale`).

Two offline export modes share the exact same runtime contract (`quantization="hifp8"`, `0.0 µs` inference overhead difference):

1. **Direct Calibrated PTQ (`--mode calibrated`, `"strategy": "calibrated_per_tensor_static"`)**: fast 16-sample calibration combining 1D tapered MSE per-tensor `weight_scale` search, tapered-headroom balanced Output-MSE static `act_scale` selection (`s >= act_amax / 128`), and one-sided gated SwiGLU `(up_proj / s, down_proj * s)` outlier balancing.
2. **Hierarchical Trajectory-Aware Error Compensation (`--mode compensated`, `HTEC`, `"strategy": "error_compensated_per_tensor_static"`)**: a general two-model VLA post-training compensation pipeline aligned with CANN `msModelSlim` (`AntiOutlier` / `FlexSmoothQuant`, `GPTQ` / `AutoRound`, `fa3_quant`) and extended to multi-step flow-matching control:
   - **Tier 0 (Algebraic Channel Migration & Joint Balancing)**: exact post-Norm SmoothQuant migration `(norm / s, W * s)`, runtime-tied merged-projection scale grouping (`Q|K|V` and GDN `in_qkv|in_z`), and jointly-gated SwiGLU balancing guarding Weight SQNR on both `gate_up` and `down_proj`.
   - **Tier 1 (Ridge-Hessian & Trust-Region AutoRound)**: Activation-SQNR-floored static `act_scale` locking, closed-form Ridge-Hessian activation-residual pre-compensation, and QDrop-regularized AutoRound output reconstruction under an explicit per-layer Weight-SQNR trust region (`>= 31.54 dB`).
   - **Tier 2 (Staged Prompt-KV & Unrolled Flow-Trajectory Distillation + Picard Readout IRLS)**: Vision/Prefill Prompt-KV STE alignment (Stage 2a), student-KV-conditioned unrolled multi-step Euler flow-trajectory STE distillation in normalized active-DOF space (Stage 2b, including Arch35 Cube Attention STE on `WALL-OSS-1.0-Nano`), and post-rounding closed-form Picard Huber-IRLS calibration on the unquantized `proj_back` readout (Stage 2c).

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# 1. Fast Direct Calibration (--mode calibrated, 16 samples)
python tools/ascend/quantize_hifp8.py \
  --model wall-oss-0.5 \
  --mode calibrated \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hifp8-cal \
  --requests /path/to/disjoint_calibration_requests \
  --num-samples 16 --device npu:0

# 2. Recommended Production Export: HTEC Error Compensation (--mode compensated)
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

## Serving and Python Usage

Use the canonical option `quantization="hifp8"` for both calibrated and HTEC checkpoints (the legacy alias `"hifloat8"` is also accepted for backward compatibility). Build `xinfer_kernels_ascend.so` on CANN 9.3.0 first as described in the [Ascend 950DT guide](ascend950dt.md#build).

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

Allowed keys inside `QuantConfig(options={"hifp8": {...}})` are intentionally minimal: `quantize_attention` (`bool`), `quantization_config` (path or dict), `act_scales` (in-memory dict for unit tests), and `allow_cpu` (`bool`, CPU reference tests only).

## Summary Results (Ascend 950DT, CANN 9.3.0)

All measurements below were captured on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, PyTorch 2.10.0, `xinfer_kernels_ascend.so`) with `image_preprocess_device="gpu"` (DVPP), zero slow fallbacks, zero post-warmup graph captures, and bitwise eager-vs-`NPUGraph` determinism (`max_abs_diff = 0.0`). Calibration and HTEC post-training compensation used a strictly disjoint 240-trajectory training split (`0` episode overlap with the 40 held-out LIBERO evaluation trajectories).

| Model | Mode | Stage Sum P50 | Idle E2E P50 (DVPP) | Fleet Capacity | Server P50 / P95 | Peak Throughput | Mean W / A / Out SQNR | 40-Traj LIBERO Unwrapped MAE / Cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 38.10 ms | 45.16 ms | 6 robots | 154 / 166 ms | 33.4 req/s | — | Reference (0 / 1.00000) |
| WALL-OSS-0.5 | MXFP8 (1×128, V+P) | 26.17 ms | 32.42 ms | 9 robots | 92 / 131 ms | 50.0 req/s | 31.506 / 31.49 / 32.42 dB | **0.00919** / 0.99982 |
| WALL-OSS-0.5 | Calibrated Per-Tensor Static HiFP8 | **23.12 ms** | **30.36 ms** | **10 robots** | **85 / 111 ms** | **58.6 req/s** | 31.084 / 31.59 / 31.87 dB | 0.01082 / 0.99978 |
| WALL-OSS-0.5 | HTEC Error-Compensated Static HiFP8 | **23.12 ms** | **30.36 ms** | **10 robots** | **85 / 111 ms** | **58.6 req/s** | **31.512 / 31.67 / 32.51 dB** | 0.00941 / **0.99984** |
| WALL-OSS-1.0-Nano | BF16 | 16.69 ms | 23.65 ms | 14 robots | 85 / 138 ms | 79.8 req/s | — | Reference (0 / 1.00000) |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P) | 14.16 ms | 21.03 ms | 17 robots | 79 / 119 ms | 95.7 req/s | 31.511 / 31.47 / 30.10 dB | 0.04908 / 0.97599 |
| WALL-OSS-1.0-Nano | Calibrated Per-Tensor Static HiFP8 | **13.44 ms** | **17.96 ms** | **20 robots** | **66 / 129 ms** | **111.9 req/s** | 31.313 / 31.58 / 29.77 dB | 0.05316 / 0.97406 |
| WALL-OSS-1.0-Nano | HTEC Error-Compensated Static HiFP8 | **13.44 ms** | **17.96 ms** | **20 robots** | **66 / 129 ms** | **111.9 req/s** | **31.515 / 31.62 / 30.24 dB** | **0.04879 / 0.97761** |

- **WALL-OSS-0.5**: sharing the exact `30.36 ms` idle E2E P50 (`-6.3%` vs optimized `MXFP8`, `-32.8%` vs `BF16`) and `58.6 req/s` (`10` robots, `+17.2%` / `1.17×` vs `MXFP8`, `+75.4%` vs `BF16`) static HiFP8 runtime, **HTEC Error-Compensated Static HiFP8** eliminates `gate_up` tail SQNR drops (`min W SQNR` `21.92 -> 30.82 dB`, `min Out SQNR` `18.12 -> 28.43 dB`), surpasses `MXFP8 (1×128)` across all three Weight, Activation, and Output SQNR metrics, and outperforms `MXFP8` across continuous 20-D model-output MAE/RMSE/cosine (`0.00865 / 0.01457 / 0.99947` vs `0.00867 / 0.01520 / 0.99942`), raw MAE (`0.02264` vs `0.02859`), unwrapped RMSE (`0.01535` vs `0.01592`), Relative L2 (`0.01819` vs `0.01886`), unwrapped cosine (`0.99984` vs `0.99982`), and 12 of 14 physical arm DOFs (`-10.7%` lower pose/rotation MAE than `MXFP8`).
- **WALL-OSS-1.0-Nano**: sharing the exact `17.96 ms` idle E2E P50 (`-14.6%` vs optimized `MXFP8`, `-24.1%` vs `BF16`) and `111.9 req/s` (`20` robots, `+16.9%` / `1.17×` vs `MXFP8`, `+40.2%` vs `BF16`) all-3-stage + Cube Attention runtime, **HTEC Error-Compensated Static HiFP8** lifts single-layer Output-SQNR floor from `7.71` to `24.67 dB`, beats `MXFP8 (1×128)` across Weight, Activation, and Output SQNR, and sweeps every 40-trajectory LIBERO open-loop metric—including raw MAE (`0.07302 < 0.07753`), unwrapped MAE (`0.04879 < 0.04908`), unwrapped RMSE (`0.20998 < 0.21775`), unwrapped cosine (`0.97761 > 0.97599`), and continuous normalized-flow MAE/RMSE/cosine (`0.03719 / 0.08537 / 0.99213` vs `0.03808 / 0.08842 / 0.99157`).
