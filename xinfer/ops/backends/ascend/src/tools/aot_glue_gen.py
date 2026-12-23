#!/usr/bin/env python3
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Write the per-family TVM-FFI faces (the ``aot_glue.cc`` files) from the generator ABI.

Each AOT kernel's typed function marshals ``TensorView`` arguments and ``int64`` scalars
onto the kernel's packed-launch C ABI and launches on the current NPU stream - the face
the backend's unified launch boundary (``_native.launch_kernel``) calls instead of the
ctypes binding, with the python envelopes (and their validation) unchanged.

The signature table is the generator's own record: the ``launcher_abi`` string each
``tools/generate.py`` run writes into the object tree's ``manifest.json`` (typed pointers,
int64 scalars, the trailing stream). Regenerate the table from an object tree with:

    for m in <out>/*/manifest.json; do ...   # family|kernel|launcher_abi lines
    find <out> -name '*.asc' | ...           # kernels predating the manifests

(the extraction is mechanical - see src/README.md, "the glue faces"); the committed faces
are reviewed artifacts, and ``--check`` verifies a regeneration reproduces them byte for
byte.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# The src family directory of every kernel of the family-library map (src/FAMILIES.md):
# the library groups (core, action_gemm_m16, ...) mix modules; the glue faces live beside the
# kernel sources, so the map goes kernel -> directory.
_DIRECTORIES = {
    "gemm": (
        "gemm_qkv_2b_norm_gate_cache_bnsdq", "bnsd_o_proj_m768_bf16", "smallm_bnsd_o_proj",
        "smallm_bnsd_o_proj_m32", "smallm_bnsd_o_proj_m64", "gemm_qkv_cache_bias_rope_m16",
        "gemm_qkv_cache_bias_rope_prefill", "gemm_qkv_vision_rope_finish",
        "gemm_glu_fp32_finish_split_2048", "gemm_glu_fp32_finish_split_11008", "gemm_glu_fp32_finish_split_6144",
        "action_gemm_m16_gateup_glu", "action_gemm_m16_down"),
    "norm": (
        "rms_apply_rstd_h2048", "rms_consistent_ubv_h1280", "rms_consistent_generic_h1024_f32in",
        "rms_consistent_ub_h1280", "rms_consistent_generic_h1280", "rms_consistent_ub_h2048",
        "rms_consistent_generic_h1024", "adarmsnorm_action_double_bf16_f32",
        "adarmsnorm_action_gated_bf16_f32", "adarmsnorm_action_double_bf16_f32_pinned",
        "adarmsnorm_action_gated_bf16_f32_pinned", "rmsnorm_full_c2048", "normprep_c2048",
        "apply_rstd_c2048", "zbasplit_c8224", "vision_qkv_rope_packed",
        "add_rmsnorm_h1280_double_buffer_fp32_weight", "add_rmsnorm_h2048_double_buffer_fp32_weight", "rmsnorm_m16_h1024", "rmsnorm_m16_h1024_fp32_input", "rmsnorm_unified_buffer_h2048_fp32_weight",
        "qkv_split_vec_bhsd_h256", "rope_half_d64_bhsd"),
    "attn": (
        "gated_attn_bnsd_pack_pow2",
        "attention_kvcache_scan_h16_kv2_d128", "attention_kvcache_reduce_h16_kv2_d128",
        "attention_kvcache_scan_h8_kv2_d256", "attention_kvcache_reduce_h8_kv2_d256"),
    "finish": (
        "bias_residual_cast_c1024", "glu_split_bf16_c6144", "zbasplit_bf16_c8224",
        "bias_add_cast_simd_rows8_c1280", "bias_add_cast_simd_rows4_c2048"),
    "gdn": ("gdrprep_bf16", "gdrapply_bf16", "gdrtailmix_bf16", "dconv4_c6144"),
    "denoise": ("denoise_input_embed", "denoise_fp32head_cube", "denoise_fp32head_prep"),
    "elem": ("qksq_c6144", "rawsq_r128"),
    "mxfp8": (        "gelu_tanh_mx_quant",        "mask_mx_rows",        "mx_quant",        "mx_quant_fp32",        "qkv_rope_split_bf16",        "swiglu_mx_quant",        "zc_rmsnorm_mx_quant",    ),
    "bf16": (        "gdn_beta_decay", "gdn_gated_rmsnorm", "gdn_silu_qkv_norm",    ),
    "hifp8": (
        "hf8_action_splitkv_reduce_gate_d256",
        "hf8_add_rmsnorm_keep_quant",
        "hf8_cube_causal_prefill_d256",
        "hf8_cube_gated_kvcache_action_d256",
        "hf8_cube_gated_kvcache_action_scan64_d256",
        "hf8_cube_segment_vision_d64",
        "hf8_double_adarmsnorm_gated_residual_quant",
        "hf8_dyn_coremax",
        "hf8_dyn_gelu_tanh_coremax",
        "hf8_dyn_layernorm_coremax",
        "hf8_dyn_quant_from_coremax",
        "hf8_dyn_quant_small",
        "hf8_dyn_rmsnorm_coremax",
        "hf8_dyn_rmsnorm_small",
        "hf8_dyn_swiglu_coremax",
        "hf8_dyn_swiglu_small",
        "hf8_dynamic_quant",
        "hf8_gated_residual_modulated_rmsnorm_quant",
        "hf8_gdr_gate_rmsnorm_quant",
        "hf8_gelu_static_quant",
        "hf8_gelu_tanh_dynamic_quant",
        "hf8_gelu_tanh_static_quant",
        "hf8_layernorm_dynamic_quant",
        "hf8_layernorm_static_quant",
        "hf8_modulated_rmsnorm_quant",
        "hf8_qkv_bias_rope_kvcache",
        "hf8_qkv_norm_rope_kvcache",
        "hf8_qkv_norm_rope_kvcache_hf8",
        "hf8_qkv_norm_rope_prefill_hf8",
        "hf8_qkv_rope_split",
        "hf8_quant_prompt_kv",
        "hf8_rmsnorm_dynamic_quant",
        "hf8_rmsnorm_static_quant",
        "hf8_scale_to_qparam",
        "hf8_scale_to_qparam_bias",
        "hf8_smallm_cube",
        "hf8_static_quant",
        "hf8_swiglu_dynamic_quant",
        "hf8_swiglu_static_quant",
    ),
}

_HEADER = """\
// The TVM-FFI faces of the {title} AOT kernels: per-kernel typed functions that marshal
// TensorView arguments and int64 scalars onto the packed-launch C ABI and launch on the
// current NPU stream. Generated by tools/aot_glue_gen.py from the generator manifests
// (tools/generate.py's own ``launcher_abi`` record); the python envelopes that call these
// faces own the validation - the ctypes bindings they replace had no checks of their own
// either. The declarations follow the packed-launch contract: void* per tensor, int64 per
// scalar, the stream last (the aarch64 C ABI passes pointers type-agnostically; the
// generated host code spells the same parameters with its typed pointers).
#include "common/aot_glue.h"

#include <cstdint>

namespace xinfer::aot::{ns}_glue {{
using xinfer::aot::glue::TensorView;

"""


def _parse(abi: str):
    """``(pointers, scalars)`` names of one launcher ABI string (the stream dropped)."""
    pointers, scalars = [], []
    for parameter in (part.strip() for part in abi.split(",")):
        if "stream" in parameter:
            continue
        name = parameter.split()[-1]
        (pointers if "*" in parameter else scalars).append(name)
    if not pointers:
        raise ValueError(f"every launcher takes a tensor first: {abi}")
    return pointers, scalars


def _face(kernel: str, abi: str) -> str:
    pointers, scalars = _parse(abi)
    cpp_params = "".join(f", TensorView {name}" for name in pointers)
    cpp_params += "".join(f", int64_t {name}" for name in scalars)
    c_params = "".join(", void*" for _ in pointers) + "".join(", int64_t" for _ in scalars)
    rest = "".join(f", {name}" for name in pointers[1:] + scalars)
    return f"""\
extern "C" {{
int32_t xinfer_aot_{kernel}_call({c_params.lstrip(", ")}, void* stream);
const char* xinfer_aot_{kernel}_get_last_error();
}}

void {kernel}({cpp_params.lstrip(", ")}) {{
  xinfer::aot::glue::Launch("{kernel}", xinfer_aot_{kernel}_call,
                            xinfer_aot_{kernel}_get_last_error, {pointers[0]}{rest});
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True,
                        help="family|kernel|launcher_abi lines (the generator manifests' record)")
    parser.add_argument("--src", type=Path, required=True, help="the src/ tree to write into")
    parser.add_argument("--check", action="store_true",
                        help="verify the committed faces match a regeneration instead of writing")
    args = parser.parse_args()

    abis: dict[str, str] = {}
    for line in args.table.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            family, kernel, abi = line.split("|", 2)
            abis[kernel] = abi
    where = {kernel: directory
             for directory, kernels in _DIRECTORIES.items() for kernel in kernels}
    unknown = set(abis) - set(where)
    missing = set(where) - set(abis)
    if unknown or missing:
        raise SystemExit(f"table mismatch: unknown={sorted(unknown)} missing={sorted(missing)}")

    for directory, kernels in _DIRECTORIES.items():
        chunks = [_HEADER.format(title=directory, ns=directory)]
        for kernel in sorted(kernels):
            chunks.append(_face(kernel, abis[kernel]))
            chunks.append(f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({kernel}, "
                          f"xinfer::aot::{directory}_glue::{kernel});\n\n")
        chunks.append(f"}}  // namespace xinfer::aot::{directory}_glue\n")
        text = "".join(chunks)
        target = args.src / directory / "aot_glue.cc"
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                raise SystemExit(f"{target} does not match the table's regeneration")
        else:
            target.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {target} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
