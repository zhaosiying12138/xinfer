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

"""Dense HiFloat8 Cube Attention AOT driver (``STATIC_ASCENDC``) for ``quantize_attention=True``.

TileLang Ascend does not yet expose ``asc_enable_hif8()`` or
``ascend_gemm_l1<..., hifloat8_t, float>`` Cube MMA instructions; this module registers
the hand-written AscendC Cube Attention kernels under the standard ``xinfer_aot_*`` ABI.
"""

from pathlib import Path

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_cube_causal_prefill_d256": str(_HERE / "hf8_cube_causal_prefill_d256.asc"),
    "hf8_cube_gated_kvcache_action_d256": str(_HERE / "hf8_cube_gated_kvcache_action_d256.asc"),
    "hf8_cube_segment_vision_d64": str(_HERE / "hf8_cube_segment_vision_d64.asc"),
    "hf8_cube_gated_kvcache_action_scan64_d256": str(_HERE / "hf8_cube_gated_kvcache_action_scan64_d256.asc"),
    "hf8_action_splitkv_reduce_gate_d256": str(_HERE / "hf8_action_splitkv_reduce_gate_d256.asc"),
}


def build_programs():
    return ()
