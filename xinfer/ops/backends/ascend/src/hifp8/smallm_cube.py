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

"""Pure-Cube small-M HiFloat8 GEMM AOT driver (``STATIC_ASCENDC``).

TileLang Ascend does not yet expose ``asc_enable_hif8()`` or
``ascend_gemm_l1<..., hifloat8_t, float>`` Cube MMA instructions; this module registers
the hand-written AscendC Cube kernel under the standard ``xinfer_aot_*`` packed-launch ABI.
"""

from pathlib import Path

_HERE = Path(__file__).resolve().parent

STATIC_ASCENDC = {
    "hf8_smallm_cube": str(_HERE / "smallm_cube.asc"),
}


def build_programs():
    return ()
