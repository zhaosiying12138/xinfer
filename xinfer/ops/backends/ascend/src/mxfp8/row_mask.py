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

"""Mask FP8 rows by a float32 ``row_mask`` vector without altering kept row bytes.

Runtime contract:
- ``x`` and ``out`` (``uint8``): flat ``(rows * k,)`` byte buffers holding E4M3 bytes;
  copied byte-for-byte (FP8 NaN bit patterns on kept rows are preserved verbatim).
- ``m`` (``float32``): ``(rows,)`` mask values; row ``r`` of ``out`` is all zeros when
  ``m[r] == 0.0`` and an exact byte copy of row ``r`` of ``x`` otherwise.
- ``rows >= 1`` arbitrary (no upper cap, no read of ``m`` at index ``>= rows``) and
  ``k >= 32`` with ``k % 32 == 0``. Only bytes inside ``[0, rows * k)`` are read or written.
"""

import tilelang.ascend.language as T

CORES = 64
STRIP_BYTES = 2048
STAGES = 2


def mask_mx_rows(strip_bytes=STRIP_BYTES, cores=CORES, stages=STAGES):
    """Zero FP8 rows with zero ``row_mask`` entries over runtime ``rows`` and ``k``."""
    block_words = strip_bytes // 4

    @T.prim_func
    def main(oh: T.handle, xh: T.handle, mh: T.handle, rows: T.int64, k: T.int64):
        out = T.match_buffer(oh, (rows * (k // 4),), "uint32")
        x = T.match_buffer(xh, (rows * (k // 4),), "uint32")
        m = T.match_buffer(mh, (rows,), "float32")
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((block_words + 64,), "uint32")
            o_ub = T.alloc_shared((block_words + 64,), "uint32")
            T.annotate_buffer_versions({x_ub: stages, o_ub: stages})

            rem_b = k - (k // strip_bytes) * strip_bytes
            if rem_b == 0:
                bpr_loc = T.alloc_local((1,), "int64")
                bpr_loc[0] = k // strip_bytes
                bpr = bpr_loc[0]
                total_blocks = rows * bpr
                for step in T.Pipelined((total_blocks + cores - 1) // cores, num_stages=stages):
                    bid = step * cores + core
                    if bid < total_blocks:
                        row = bid // bpr
                        w_off = bid * block_words
                        mv = m[row]
                        T.copy(x[w_off : w_off + block_words], x_ub[0 : block_words])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            kv = T.simd.vdup(mv, "float32")
                            mkeep = T.simd.vcmp(kv, T.simd.vdup(0.0, "float32"), m32, "ne")
                            vzero_u = T.simd.vdup(0, "uint32")
                            for w in range(block_words // 64):
                                wbase = w * 64
                                xv = T.simd.vld(x_ub[wbase])
                                ov = T.simd.vsel(xv, vzero_u, mkeep)
                                T.simd.vsts(o_ub[wbase], ov, m32, dist="NORM_B32")
                        T.copy(o_ub[0 : block_words], out[w_off : w_off + block_words])
            else:
                # Per-row 32-byte (8-word) blocks for any k % 32 == 0 (including non-2048 multiples).
                tx_ub = T.alloc_shared((128,), "uint32")
                to_ub = T.alloc_shared((128,), "uint32")
                nblk32 = T.cast(k // 32, "int32")
                row_steps = T.cast((rows + cores - 1) // cores, "int32")
                rows32 = T.cast(rows, "int32")
                for rstep in T.serial(row_steps):
                    mrow32 = rstep * cores + core
                    if mrow32 < rows32:
                        mrow = T.cast(mrow32, "int64")
                        mv = m[mrow]
                        mw_off = mrow * (k // 4)
                        for cb in T.serial(nblk32):
                            bw_off = mw_off + T.cast(cb, "int64") * 8
                            T.copy(x[bw_off : bw_off + 8], tx_ub[0 : 8])
                            with T.SimdVF():
                                tm32 = T.simd.pset(32, "PAT_ALL")
                                tkv = T.simd.vdup(mv, "float32")
                                tmkeep = T.simd.vcmp(tkv, T.simd.vdup(0.0, "float32"), tm32, "ne")
                                tvz = T.simd.vdup(0, "uint32")
                                txv = T.simd.vld(tx_ub[0])
                                tov = T.simd.vsel(txv, tvz, tmkeep)
                                T.simd.vsts(to_ub[0], tov, tm32, dist="NORM_B32")
                            T.copy(to_ub[0 : 8], out[bw_off : bw_off + 8])
    return main


def build_programs():
    yield "mask_mx_rows", mask_mx_rows()
