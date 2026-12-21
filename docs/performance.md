# Performance

English | [简体中文](performance.zh-CN.md)

Single-accelerator measurements for WALL-OSS-1.0-Nano from `benchmarks/performance.py` using the production robot request format (three camera views per request). Single-request P50 and fleet-load figures come from separate runs.

<table>
  <thead>
    <tr>
      <th scope="col" rowspan="2">Model</th>
      <th scope="col" rowspan="2">Precision and stages</th>
      <th scope="col" rowspan="2">Accelerator</th>
      <th scope="col">Single-request latency</th>
      <th scope="col" colspan="3">Closed-loop fleet serving (FIFO)</th>
      <th scope="col">Real-time scheduler</th>
    </tr>
    <tr>
      <th scope="col">P50</th>
      <th scope="col">Capacity (robots)</th>
      <th scope="col">Server P50 / P95 at capacity</th>
      <th scope="col">Peak throughput</th>
      <th scope="col">Capacity · Server P50 / P95 · Peak</th>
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
      <td>15 · 102 / 124 ms · 87.5 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 vision and prefill</td>
      <td>RTX 5090</td>
      <td>15.1 ms</td>
      <td>25</td>
      <td>67 / 88 ms</td>
      <td>141.0 req/s</td>
      <td>28 · 116 / 146 ms · 153.2 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Ascend 950DT</td>
      <td>20.6 ms</td>
      <td>15</td>
      <td>129 / 164 ms</td>
      <td>84.5 req/s</td>
      <td>15 · 146 / 184 ms · 81.9 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 vision and prefill</td>
      <td>Ascend 950DT</td>
      <td>18.6 ms</td>
      <td>19</td>
      <td>117 / 151 ms</td>
      <td>104.5 req/s</td>
      <td>18 · 98 / 145 ms · 99.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>BF16</td>
      <td>Ascend 950DT</td>
      <td>40.0 ms</td>
      <td>5</td>
      <td>113 / 132 ms</td>
      <td>30.7 req/s</td>
      <td>5 · 117 / 130 ms · 27.5 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>MXFP8 vision and prefill</td>
      <td>Ascend 950DT</td>
      <td>30.1 ms</td>
      <td>7</td>
      <td>95 / 111 ms</td>
      <td>42.9 req/s</td>
      <td>8 · 94 / 116 ms · 43.9 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Jetson AGX Thor</td>
      <td>TBD</td>
      <td colspan="4">TBD</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>NVFP4 vision and prefill</td>
      <td>RTX 5090</td>
      <td>TBD</td>
      <td colspan="4">TBD</td>
    </tr>
  </tbody>
</table>

Capacity and server P50 / P95 describe the same robot count. Peak throughput is the highest steady-state request completion rate across all tested robot counts and rounds. Real-time scheduler entries (`--scheduler realtime`) use calibrated YAML profiles under [xinfer/config/realtime/](../xinfer/config/realtime/); see the [real-time scheduler guide](realtime_scheduler.md) for head-to-head FIFO vs. RTOS numbers (`benchmarks/rt_eval.py` with DVPP preprocessing on Ascend 950DT).

## Measurement protocol

- **Single-request P50** measures in-process latency from a serialized request to its response. It includes image decoding and resizing, model inference, and output processing.
- **Robots per accelerator**, **server P50 / P95**, and **peak throughput** report closed-loop serving load. See the [benchmark protocol](benchmark.md#performance-table) for the capacity rule and aggregation.

## RTX 5090

The two single-request P50s were measured on November 21, 2026 on one idle RTX 5090 with SM120 kernel revision `4a62de1`, PyTorch 2.10.0+cu130, and FlashAttention 2.8.3.post1. Camera views were decoded and resized on the GPU. The single-request input set contained 216 recorded requests with three camera JPEGs each.

The BF16 fleet figures are from the November 13 run on SM120 kernel revision `7336b0d`. The MXFP8 fleet figures are from the November 17 run on revision `f4cdb84`. Both used synthetic robot observations with real-time chunking. The [MXFP8 preset](models/wall_oss_1_0_nano_design.md#mxfp8) quantizes selected vision and prefill linear layers and keeps the action stage in BF16.

## Ascend 950DT

Measured on Ascend 950DT (`ascend950dt9582`, CANN 9.2.0 runtime, PyTorch 2.10.0 with TorchNPU and `xinfer_kernels_ascend.so`) with the recipes under [examples/ascend/](../examples/ascend/) and [xinfer/tuned/](../xinfer/tuned/). Single-request P50 figures in the table use NPU DVPP decoding and resizing (`image_preprocess_device="gpu"`); with CPU image preprocessing, single-request P50 is 36.0 ms (BF16) and 33.2 ms (MXFP8) for WALL-OSS-1.0-Nano, and 41.6 ms (BF16) and 31.4 ms (MXFP8) for WALL-OSS-0.5. Closed-loop capacity runs use CPU image preprocessing and synthetic RTC observations over 8 rounds of 80 requests per robot (first 20 excluded). See the [Ascend guide](ascend950dt.md) for build and recipe details.
