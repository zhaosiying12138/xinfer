#include "common/aot_glue.h"

#include <cstdint>

namespace xinfer::aot::elem_glue {
using xinfer::aot::glue::TensorView;

extern "C" {
int32_t xinfer_aot_pack_swizzle_32_4_4_u32_call(void*, void*, int64_t, int64_t, void* stream);
const char* xinfer_aot_pack_swizzle_32_4_4_u32_get_last_error();
}

void pack_swizzle_32_4_4_u32(TensorView out, TensorView inp, int64_t rows, int64_t b4) {
  xinfer::aot::glue::Launch("pack_swizzle_32_4_4_u32", xinfer_aot_pack_swizzle_32_4_4_u32_call,
                            xinfer_aot_pack_swizzle_32_4_4_u32_get_last_error, out, inp, rows, b4);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pack_swizzle_32_4_4_u32, xinfer::aot::elem_glue::pack_swizzle_32_4_4_u32);

}  // namespace xinfer::aot::elem_glue
