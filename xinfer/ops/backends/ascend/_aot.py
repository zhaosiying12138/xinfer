"""Shared launcher for the TileLang AOT kernels of this backend.

Tries the cached TVM-FFI face first (``_native.launch_kernel``) and falls back to the
packed C-ABI entry (``xinfer_aot_<name>_call``), cached per signature. Both forms launch
on the current NPU stream and work under NPUGraph capture after warmup. Returns False
when the kernel library or entry point is not built, so callers can use a general path.
"""

from __future__ import annotations

from xinfer.ops.backends.ascend import _native

_ENTRIES: dict[tuple[str, int, int], object] = {}


def launch(name: str, tensors: tuple, scalars: tuple) -> bool:
    """Launch ``name`` with ``tensors`` (pointer operands) and ``scalars`` (int64 operands)."""
    if _native.launch_kernel(name, tensors, scalars):
        return True
    key = (name, len(tensors), len(scalars))
    pair = _ENTRIES.get(key)
    if pair is None:
        lib = _native.core_library()
        if lib is None:
            return False
        pair = _native.aot_entry(lib, name, key[1], key[2])
        if pair is None:
            _ENTRIES[key] = False
            return False
        _ENTRIES[key] = pair
    if pair is False:
        return False
    _native.launch(pair, tensors, scalars)
    return True
