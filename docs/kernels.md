# Kernels

English | [简体中文](kernels.zh-CN.md)

The default compositions for WALL-OSS-0.5 and WALL-OSS-1.0-Nano use fused operators on CUDA. Their kernels are in this repository (`xinfer/ops/backends/cuda/src`) and build into one library, `xinfer_kernels.so`. XInfer runs the same compositions on PyTorch reference implementations when the library is not built. Install the optional `flash-attn` package for vision and prompt attention.

The built-in `cuda` backend modules (`xinfer/ops/backends/cuda/`) call the kernel library and flash-attn and load the same way as extensions in the `xinfer.ops` entry point group ([registration](design.md#142-backend-registration-and-selection)). Operators whose library does not load run on their torch references, and a warning lists the slow ones; `XINFER_OPS_STRICT=1` makes that warning an error. For example, set `XINFER_FLASH_ATTN=0` to skip flash-attn at load time.

## GPU support

The kernel library is built for one GPU architecture and registers its operators on that architecture only. This repository has kernels for SM120 (RTX 50 series) and SM110 (Jetson Thor).

A GEMM runs on a kernel written for its architecture when the call is one that kernel was tuned on, and otherwise on cuBLASLt with the epilogue as a separate kernel. Each kernel lists the shapes it takes next to the code that launches it (`xinfer/ops/backends/cuda/gemm_sm120.py`, `gemm_sm110.py`): on an RTX 5090 the ranges of rows over which it was measured not slower than the cuBLASLt path; on a Jetson AGX Thor the ranges over which it was measured at least 5% faster at three or more consecutive scan points, matching the reference SM110 kernel build's selection and its bitwise outputs on the reference requests. On SM110 the library covers the BF16 compositions of WALL-OSS-0.5 and WALL-OSS-1.0-Nano. The attention and flow kernels list their measured shapes in `attn.py` and `flow.py`.

Outside the native attention shapes, segment and gated causal attention can use flash-attn, prefix KV-cache attention with or without an output gate can use compiled FlexAttention, and the gated delta rule can use FLA. Optional libraries are tried on the first eager call for a device, shape, dtype, stride and option set. A confirmed route can run during graph capture. A cold capture uses the reference without probing. Set `XINFER_FLASH_ATTN=0`, `XINFER_FLEX_ATTENTION=0` or `XINFER_FLA=0` before startup to disable a library. The `routes` field in `xinfer-profile check` reports which libraries ran for each observed attention signature.

By default, prefix KV-cache attention (with or without an output gate) compares the split-KV kernel and FlexAttention for shapes outside the measured ranges when both implementations are available. Set `XINFER_OP_TUNING=0` before startup to use the compatible native kernel directly. The dispatch checks every input layout before launch, including V-cache strides. If the kernel declines the call it tries FlexAttention, then PyTorch. During eager warmup, both implementations read the same cache and write separate outputs. A native result must agree with FlexAttention within 1% relative L2 error. The faster eligible implementation is reused for the same device, layout and options within the process. CUDA Graph capture uses an existing choice or follows the static order on a miss.

On Jetson Thor, FlexAttention needs a PTX assembler that recognizes `sm_110a`. If Triton 3.6 reports that its bundled `ptxas-blackwell` rejects this target, set `TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"` before starting XInfer, with `CUDA_HOME` pointing to a toolkit that supports Thor.

## Build

Building needs the CUDA 13 toolkit, CMake 3.24 or later (3.28 for SM110), the `apache-tvm-ffi` Python package and the CUTLASS headers (a submodule):

```bash
git submodule update --init third_party/cutlass
pip install -e ".[kernels]"
cmake -S xinfer/ops/backends/cuda/src -B build/kernels
cmake --build build/kernels -j
```

This writes `xinfer/ops/backends/cuda/xinfer_kernels.so`. The target architecture is the first GPU of the build machine; `-DXINFER_CUDA_ARCH=120` (or `110`) sets it on a machine without that GPU.

## Run

```bash
xinfer-serve --model wall-oss-0.5 --checkpoint /path/to/checkpoint --device cuda \
  --warmup observation.msgpack --port 33985
```

XInfer loads `xinfer_kernels.so` from its package directory. `XINFER_KERNELS_LIBRARY=/path/to/xinfer_kernels.so` loads a library built elsewhere from the same sources. `XINFER_KERNELS=0` turns the backend off. The same variables apply to `Policy`, the tests and the benchmarks.

## Flow kernel coverage

On a supported GPU, `flow_input_embed` and `flow_velocity_euler` run the native kernel whenever it accepts the input shapes, dtypes, layouts and optional operands. This includes compatible shapes outside the measured ranges. Flow has no external library candidate to time, so this rule also applies with `XINFER_OP_TUNING=0`. Unsupported inputs use the torch reference and follow the usual strict-mode diagnostics. `xinfer-profile check` reports the tier and kernel entry, for example `measured (denoise_input_embed)` or `can_run (denoise_output_euler)`.

## Check

`xinfer-serve` logs each operator's backend when the model is loaded:

```
xinfer.serve INFO model loaded in 7.2s on cuda-sm120; ops {..., 'gemm_epilogue': 'kernels', 'gemm_glu_epilogue': 'kernels', ...}
```

`--resolved-config FILE` writes the same list to `FILE`, and in Python `Policy.describe()["ops"]` lists it. With the library loaded the fused operators (`gemm_epilogue`, `gemm_glu_epilogue`, `qkv_rope_kvcache` and the other operators of `xinfer/ops/reference/` that the model uses) report `kernels`. `reference` for them means XInfer did not load it:

- `xinfer/ops/backends/cuda/xinfer_kernels.so` is not built, or `XINFER_KERNELS_LIBRARY` points to a missing file;
- the `apache-tvm-ffi` package is not installed;
- the library was built for another GPU architecture.

`Policy` and `xinfer-serve` then log a warning when they load WALL-OSS-0.5 on a GPU:

```
wall-oss-0.5: 7 operators have no fast kernel loaded and fall back to slow torch code (add_rms_norm, ...). Build the
CUDA kernel library for this GPU: docs/kernels.md
```

`pytest tests/kernels` runs every kernel on the shapes it takes against FP32 torch; it needs the GPU and the built library.

## Ascend

The [Ascend backend](../xinfer/ops/backends/ascend/) organizes BF16, MXFP8 (`1×128`, 10 runtime-shape-generic AscendC SIMD kernels in `src/mxfp8/` + load-time `FRACTAL_NZ` weights), and Per-Tensor Static HiFP8 (`hifp8/`, shared identically by Calibrated and HTEC Error-Compensated checkpoints; 23 kernels: 7 TileLang `.py` vector + 11 `STATIC_ASCENDC` hot vector `.asc` + 5 `STATIC_ASCENDC` Cube `.asc`) operators into dedicated subdirectories and builds them into `xinfer_kernels_ascend.so`. See the [Ascend guide](ascend950dt.md) and [HiFP8 guide](hifp8.md) for build and usage.

## Tuning generic GEMMs

Generic GEMM times eligible cuBLASLt algorithms on the first eager call by default. Set `XINFER_GEMM_TUNING=0` to use the first heuristic. A candidate must match the heuristic output and beat its median time by 5%; it must also match the outputs and avoid a slowdown at both ends of the 64-row bucket. In-place residual updates use the heuristic. `XINFER_GEMM_TUNING_FILE` shares choices across processes. Use `XINFER_GEMM_TUNING_READONLY=1` for deployment: missing choices use the heuristic. Existing exact-shape records are accepted. Strict replay with `XINFER_GEMM_TUNING=frozen` reports missing or incompatible records. Warm up before graph capture.
