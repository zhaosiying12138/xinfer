# Performance

English | [简体中文](performance.zh-CN.md)

Single-accelerator measurements from `benchmarks/performance.py` using the production robot request format (three camera views per request). Single-request P50 and fleet-load figures come from separate runs.

<table>
  <thead>
    <tr>
      <th scope="col" rowspan="2">Model</th>
      <th scope="col" rowspan="2">Precision and stages</th>
      <th scope="col" rowspan="2">Accelerator</th>
      <th scope="col">Single-request latency</th>
      <th scope="col" colspan="3">Closed-loop fleet serving</th>
    </tr>
    <tr>
      <th scope="col">P50</th>
      <th scope="col">Capacity (robots)</th>
      <th scope="col">Server P50 / P95 at capacity</th>
      <th scope="col">Peak throughput</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>RTX 5090</td>
      <td>20.1 ms</td>
      <td>14</td>
      <td>85 / 107 ms</td>
      <td>81.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 vision and prefill</td>
      <td>RTX 5090</td>
      <td>15.1 ms</td>
      <td>25</td>
      <td>67 / 88 ms</td>
      <td>141.0 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Ascend 950DT</td>
      <td>23.7 ms</td>
      <td>15</td>
      <td>123 / 146 ms</td>
      <td>82.8 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 (1×128) vision and prefill</td>
      <td>Ascend 950DT</td>
      <td>22.4 ms</td>
      <td>16</td>
      <td>106 / 129 ms</td>
      <td>91.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>HiFloat8 Final (all linear stages + Cube Attn, static)</td>
      <td>Ascend 950DT</td>
      <td>18.9 ms</td>
      <td>20</td>
      <td>105 / 129 ms</td>
      <td>111.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>BF16</td>
      <td>Ascend 950DT</td>
      <td>45.0 ms</td>
      <td>6</td>
      <td>170 / 176 ms</td>
      <td>34.4 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>MXFP8 (1×128) vision and prefill</td>
      <td>Ascend 950DT</td>
      <td>55.0 ms</td>
      <td>4</td>
      <td>165 / 172 ms</td>
      <td>25.1 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>HiFloat8 Final (all linear stages, static)</td>
      <td>Ascend 950DT</td>
      <td>29.6 ms</td>
      <td>10</td>
      <td>137 / 153 ms</td>
      <td>59.2 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Jetson AGX Thor</td>
      <td>TBD</td>
      <td colspan="3">TBD</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>NVFP4 vision and prefill</td>
      <td>RTX 5090</td>
      <td>TBD</td>
      <td colspan="3">TBD</td>
    </tr>
  </tbody>
</table>

Capacity and server P50 / P95 describe the same robot count. Peak throughput is the highest steady-state request completion rate across all tested robot counts and rounds.

## Measurement protocol

- **Single-request P50** measures in-process latency from a serialized request to its response. It includes image decoding and resizing, model inference, and output processing.
- **Robots per accelerator**, **server P50 / P95**, and **peak throughput** report closed-loop serving load. See the [benchmark protocol](benchmark.md#performance-table) for the capacity rule and aggregation.

## RTX 5090

The two single-request P50s were measured on November 21, 2026 on one idle RTX 5090 with SM120 kernel revision `4a62de1`, PyTorch 2.10.0+cu130, and FlashAttention 2.8.3.post1. Camera views were decoded and resized on the GPU. The single-request input set contained 216 recorded requests with three camera JPEGs each.

The BF16 fleet figures are from the November 13 run on SM120 kernel revision `7336b0d`. The MXFP8 fleet figures are from the November 17 run on revision `f4cdb84`. Both used synthetic robot observations with real-time chunking. The [MXFP8 preset](models/wall_oss_1_0_nano_design.md#mxfp8) quantizes selected vision and prefill linear layers and keeps the action stage in BF16.

## Ascend 950DT

Measured on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, PyTorch 2.10.0 with TorchNPU and `xinfer_kernels_ascend.so`) with the recipes under [examples/ascend/](../examples/ascend/) and static calibrated HiFloat8 checkpoints (`tools/quantize_hifloat8.py`, `HiFloat8 Final`: tapered-headroom balanced Output-MSE activation scales and gated algebraic SwiGLU balancing). Single-request P50 figures in the table use NPU DVPP decoding and resizing (`image_preprocess_device="gpu"`) over all 216 recorded requests for WALL-OSS-1.0-Nano (`18.6 ms` HiFloat8 Final / `19.8 ms` MXFP8 / `21.2 ms` BF16 on the default 50-run subset inside `benchmarks/performance.py`) and 50 runs of `flow` + `rtc` for WALL-OSS-0.5 (`H=16, M_vit=2112, P=768`). With CPU image preprocessing (`image_preprocess_device="cpu"`), single-request P50 is 38.9 ms (BF16), 37.4 ms (MXFP8), and 34.3 ms (HiFloat8 Final) for WALL-OSS-1.0-Nano, and 47.1 ms (BF16), 57.2 ms (MXFP8), and 32.4 ms (HiFloat8 Final) for WALL-OSS-0.5. Closed-loop capacity runs use CPU image preprocessing and synthetic RTC observations over 8 rounds of 80 requests per robot (first 20 excluded); WALL-OSS-0.5 capacities report linear zero-underflow serving capacity (HiFloat8 Final sustains zero underflow through 12 robots and peaks at 59.2 req/s at 11 robots). See the [Ascend guide](ascend950dt.md), [HiFloat8 guide](hifloat8.md), and [Ascend 950DT HiFloat8 report](reports/ascend_950dt_hifloat8_vla_report.md) for build, recipe, and `msprof` details.
