# WALL-OSS-1.0-Nano validation

English | [简体中文](wall_oss_1_0_nano_validation.zh-CN.md)

The sections below report BF16 measurements on an NVIDIA GeForce RTX 5090 (the November 13 single-request latency and serving capacity run, and earlier per-stage and BF16-sampler accuracy checks), followed by BF16, MXFP8, and HiFloat8 validation on [Ascend 950DT](#ascend-950dt). See the [performance table](../performance.md), [HiFloat8 guide](../hifloat8.md), and [model guide](wall_oss_1_0_nano.md).

## Single request and serving capacity

On November 13, 2026, the optimized composition ran on an otherwise idle RTX 5090 (SM120) with PyTorch 2.10.0+cu130, flash-attn 2.8.3.post1 and xcompute `7336b0d` with `layout="kn"`.

| In-process request P50 | Robots per GPU | Server P50 at capacity | Server P95 at capacity | Highest measured throughput |
|---|---|---|---|---|
| 22.3 ms | 14 | 85 ms | 107 ms | 81.3 requests/s |

For single-request latency, the benchmark processed captured requests in process, each with three camera JPEGs. Image decoding and resizing ran on the GPU. It called `Policy.warmup` with the full 216-request capture, then cycled through the requests in order, discarded the first five calls and timed the next 50.

For capacity, the service warmed up on two captured requests. Simulated robots then sent desktop observations with real-time chunking (RTC) to the service, which used CPU image preprocessing. Each robot sent 80 requests per round, with the first 20 excluded from steady-state latency, over eight rounds with randomized robot start times. The median round P50 was 85 ms at 14 robots and 170 ms at 15. The 107 ms P95 describes tail latency at 14 robots. Saturation is the highest completed request rate across measured robot counts. See the [benchmark protocol](../benchmark.md).

## Stage and end-to-end latency

Each stage entry is the median of 50 CUDA graph replays for one flow request. The last two columns include image preparation, inference and output processing, measured with 60 in-process calls after 10 warmup calls for one request of each type.

| BF16 composition | Vision | Prompt prefill | Action | Stage sum | Flow P50 | RTC delay 3 P50 |
|---|---:|---:|---:|---:|---:|---:|
| Optimized, Nov 8 | 3.55 ms | 7.81 ms | 5.55 ms | 16.9 ms | 21.8 ms | 22.0 ms |
| Reference, Nov 6 | 5.32 ms | 28.17 ms | 25.95 ms | 59.4 ms | 76.6 ms | 77.4 ms |

The optimized run used PyTorch 2.10.0+cu130, xcompute `0c48a46`, GPU image preprocessing and a 455-token flow prompt padded to 464. The reference run used PyTorch 2.9.1+cu130, reference operators, FlashAttention 2 for vision, CPU image preprocessing and exact prompt widths.

## Numerical checks against the BF16 sampler

A separate check used the checkpoint's BF16 sampler as the baseline and exact prompt widths. It exercised 72 observations in three modes (flow, RTC delay 3 and RTC delay 6). Each optimized stage received the corresponding baseline inputs, which isolates its numerical differences from those of preceding stages.

| Optimized output, Nov 7 (`651195d`) | Median relative L2 difference | Maximum |
|---|---:|---:|
| Vision embeddings | 0.90% | 1.14% |
| Prompt K/V cache | 1.65% | 2.27% |
| Action, flow | 0.15% | 0.24% |
| Action, RTC delay 3 | 0.25% | 1.66% |
| Action, RTC delay 6 | 0.25% | 0.64% |

The optimized composition preserved the pinned RTC prefix exactly. For the reference composition, prompt prefill matched the sampler's prompt-only pass bit for bit on four checked requests. Given the sampler's K/V cache, the action stage also matched bit for bit on four requests covering flow and RTC. End to end, the reference composition's mean absolute normalized-action differences were 0.0016 (flow), 0.0014 (RTC 3) and 0.0010 (RTC 6), each over 72 requests. A separate check comparing xcompute `7336b0d` with `0c48a46` found bitwise-identical optimized actions on all 216 requests.

The full-checkpoint runs used separately held weights and captured observations. The repository includes [tiny-checkpoint tests](../../tests/models/test_wall_oss_1_0_nano_tiny.py) that exercise both compositions locally. Both compositions also pass the internal precision gate on recorded robot data.

## Ascend 950DT

Measured on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, PyTorch 2.10.0, TorchNPU and `xinfer_kernels_ascend.so`, `H=16`) with [wall_oss_1_0_nano.env](../../examples/ascend/wall_oss_1_0_nano.env), [wall_oss_1_0_nano_mxfp8.env](../../examples/ascend/wall_oss_1_0_nano_mxfp8.env), [wall_oss_1_0_nano_hifloat8.env](../../examples/ascend/wall_oss_1_0_nano_hifloat8.env), and calibrated static HiFloat8 (`HiFloat8 Final`: tapered-headroom balanced Output-MSE static `act_scale`, gated algebraic SwiGLU balancing, and `quantize_attention=True` Cube Attention). Single-request DVPP and CPU P50 cover all 216 recorded requests (`benchmarks/performance.py` 50-run subset: `18.6 ms` HiFloat8 Final / `19.8 ms` MXFP8 / `21.2 ms` BF16). Closed-loop capacity uses CPU image preprocessing and 8 rounds of 80 requests per robot (first 20 excluded).

| Composition | Vision | Prefill | Action | Stage sum | DVPP P50 | CPU P50 | Capacity (robots) | Server P50 / P95 | Peak throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 4.43 ms | 6.64 ms | 5.47 ms | 16.54 ms | 23.7 ms | 38.9 ms | 15 | 122.9 / 146.3 ms | 82.8 req/s |
| MXFP8 (1×128, V+P) | 4.13 ms | 5.65 ms | 5.47 ms | 15.24 ms | 22.4 ms | 37.4 ms | 16 | 105.9 / 128.9 ms | 91.3 req/s |
| HiFloat8 Direct Dyn (+Cube Attn) | 5.63 ms | 5.43 ms | 8.87 ms | 19.93 ms | 26.9 ms | — | 15 | 132.5 / 162.7 ms | 82.5 req/s |
| HiFloat8 Final (static + Cube Attn) | 4.46 ms | 4.45 ms | 4.96 ms | 13.87 ms | 18.9 ms | 34.3 ms | 20 | 104.9 / 129.5 ms | 111.3 req/s |

On 40 open-source LIBERO trajectories against BF16 reference, all-3-stage + Cube Attention `HiFloat8 Final` achieves `0.097083` raw MAE (`-17.5%` vs `MXFP8 V+P` `0.117718`), `0.829266` raw cosine (`+0.080` vs MXFP8 `0.748852`), `0.056252` unwrapped MAE (`-14.3%` vs `HiFloat8 Direct` `0.065654`), and `4.3416` unwrapped max error (below `MXFP8 V+P` `4.3849`), with exact determinism (`max_abs_diff = 0.0`) and `captures_after_warmup == 0`. `HiFloat8 Final` reaches a bounded knee of `20` robots and `111.3 req/s` (`+34.4%` vs BF16, `+21.9%` vs MXFP8, `0` errors through 21 robots). See [Ascend 950DT HiFloat8 Report](../reports/ascend_950dt_hifloat8_vla_report.md).
