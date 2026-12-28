# Ascend kernel library

The WALL-OSS-0.5 and WALL-OSS-1.0-Nano AOT entries build into `xinfer_kernels_ascend.so`, next to
the Python backend. TVM-FFI and the C-ABI launch adapters use the same library.

Optional JIT projection entries (`gemm/jit_projections.py`) compile during warmup when the TileLang compiler is available in the runtime environment and fall back to AOT / CANN projections otherwise.

## Build

Build on aarch64 with TorchNPU, the TileLang Ascend compiler and `apache-tvm-ffi`.
Use one CANN 9.3 Toolkit installation with the matching 950DT operator package.

```bash
CANN_ROOT=${CANN_ROOT:-/usr/local/Ascend/cann}
source "$CANN_ROOT/set_env.sh"
python -m pip install -e '.[kernels]'
cmake -S xinfer/ops/backends/ascend/src -B build/kernels-ascend \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DXINFER_TILELANG_PYTHON="$(command -v python)" \
  -DXINFER_ASCEND_SOC=ascend950dt \
  -DXINFER_CANN_RUNTIME="$CANN_ROOT" \
  -DXINFER_BISHENG_HOME="$CANN_ROOT"
cmake --build build/kernels-ascend --parallel "${BUILD_JOBS:-4}"
```

All AOT objects are generated from the checked-in TileLang source with the
included template headers. No precompiled objects or external operator checkout
are needed. The TileLang compiler and standard Ascend SDK remain toolchain dependencies.

## Source layout

| Directory | Operations |
|---|---|
| `gemm` | projections and fused projection finishes |
| `attn` | unified split-KV cache attention (`attention_kvcache`) and gated packing |
| `gdn` | Gated DeltaNet preparation and convolution |
| `norm` | normalization and rotary/split layouts |
| `mxfp8` | MXFP8 group-scale quantization and fused quantization epilogues |
| `bf16` | BF16 fused epilogues such as GDN gate, Q/K norm and gated RMSNorm |
| `hifp8` | 23 Per-Tensor Static HiFP8 kernels (shared identically by Calibrated and HTEC Error-Compensated checkpoints): 7 TileLang `.py` vector kernels (`ROUND_H` -> `asc_float2hif8_rna_sat`), 11 runtime-shape-generic `STATIC_ASCENDC` hot vector `.asc` kernels (`_vec_static_common.h`), and 5 `STATIC_ASCENDC` Cube `hifloat8_t` small-M GEMM and Cube Attention kernels (`_cube_attn_common.h`) |
| `denoise` | flow input and output |
| `elem`, `finish` | elementwise and GEMM epilogues |
| `common` | CANN bridges and build information |

The build links the entries listed in `CMakeLists.txt`. The backend adapters
define the launch ABIs and supported layouts. Each per-operator Python module
under a family directory (such as `mxfp8/quantize.py`) exports `build_programs()`. Kernel names describe their
operation and, where needed, their specialization: `m16` means 16 rows,
`h1024` a hidden width of 1024, and `rows8` an eight-row tile.
FIA V5 names the version of the CANN API.
See [kernel integration](../../../../../docs/kernels.md) for registration,
graph lifetime and validation requirements.
