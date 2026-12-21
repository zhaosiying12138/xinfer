"""Torch accelerator APIs used by the shared engine.

Each torch-vendor package mirrors the ``torch.cuda`` API (``torch.npu`` does). ``device_module_for``
is the one lookup: the engine holds ``self._device_module`` and calls ``.Stream`` / ``.Event`` /
``.stream(...)`` on it instead of writing ``torch.cuda.X`` directly, so a new vendor needs only
this function plus its ``platforms/<device>.py``. Platforms whose numbering is not torch's (RPU)
return ``None``.
"""

from __future__ import annotations

from functools import partial
import inspect
import re
from types import SimpleNamespace


def device_module_for(device):
    """Return the torch stream and event API for a device, or None on CPU or a non-torch platform (RPU)."""
    kind = str(device).partition(":")[0]
    if kind == "cuda":
        import torch

        return torch.cuda
    if kind == "npu":
        import torch
        import torch_npu  # noqa: F401 - registers the npu device and torch.npu

        return torch.npu
    return None


def graph_api_for(device):
    """Return the graph class, pool and capture context for an accelerator.

    CUDA answers with ``torch.cuda``. A vendor whose graph API is named differently
    (``NPUGraph`` on Ascend) is adapted once here so the rest of the engine can keep
    the same call shape as ``CUDAGraph``. Returns ``None`` on CPU / RPU where there is no graph.
    """
    module = device_module_for(device)
    if module is None:
        return None
    import torch

    if module is torch.cuda:
        return module
    return SimpleNamespace(
        CUDAGraph=module.NPUGraph,
        graph_pool_handle=module.graph_pool_handle,
        graph=partial(module.graph, auto_dispatch_capture=True),
    )


def jpeg_decoder_for(device, *, image_quantize=None, max_num_cpu_threads: int = 2):
    """Create the selected platform's JPEG decoder, loading no other platform's codec.

    The decoder has a canonical, indexed ``device``, is called with a list of CPU uint8 JPEG tensors,
    and returns CHW uint8 RGB tensors safe to consume on the caller's current device stream. It owns
    any codec resources and stream ordering; ``close()`` is idempotent and runs on the owning thread.
    """
    module = device_module_for(device)
    if module is None:
        raise ValueError('DeviceImage inputs (image_preprocess_device "gpu") '
                         f'need a CUDA or NPU device, not {device}')
    import torch

    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, module.current_device())
    if device.type == "cuda":
        from xinfer.platforms.cuda import CudaJpegDecoder

        return (CudaJpegDecoder(device, max_num_cpu_threads=max_num_cpu_threads)
                if max_num_cpu_threads != 2 else CudaJpegDecoder(device))
    from xinfer.platforms.npu import NpuJpegDecoder

    return NpuJpegDecoder(device) if image_quantize is None else NpuJpegDecoder(device, quantize=image_quantize)


def image_pipeline_for(decoder, resize_image, upload):
    """A platform's optional decode-wave/graph pipeline, using caller-supplied tensor operations."""
    if decoder.device.type != "npu":
        return None
    if not (hasattr(decoder, "acl") and hasattr(decoder, "quantize")):
        return None
    himpi = getattr(decoder.acl, "himpi", None)
    runtime = getattr(decoder.acl, "rt", None)
    if not (callable(getattr(himpi, "dvpp_get_image_info", None))
            and callable(getattr(runtime, "memcpy", None))):
        return None
    try:
        params = inspect.signature(decoder.__call__).parameters
    except (TypeError, ValueError):
        return None
    if "prestarted" not in params:
        return None
    from xinfer.platforms.npu_images import NpuImagePipeline

    return NpuImagePipeline(decoder, resize_image, upload)


def device_properties_for(device) -> SimpleNamespace:
    """Return normalized device properties (``name``, ``arch``, ``compute_units``, ``sm_count``).

    Cross-platform (CUDA & Ascend): normalizes CUDA ``multi_processor_count`` / ``sm{major}{minor}``
    and Ascend NPU ``cube_core_num`` / canonicalized chip architecture tag behind one query.
    """
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        idx = torch.cuda.current_device() if dev.index is None else dev.index
        props = torch.cuda.get_device_properties(idx)
        cu = int(props.multi_processor_count)
        return SimpleNamespace(
            name=str(props.name), arch=f"sm{props.major}{props.minor}",
            compute_units=cu, sm_count=cu, total_memory=int(props.total_memory),
        )
    if dev.type == "npu":
        mod = device_module_for(device)
        idx = mod.current_device() if dev.index is None else dev.index
        props = mod.get_device_properties(idx)
        name = str(getattr(props, "name", "") or "Ascend")
        arch = re.sub(r"[^a-z0-9]", "", name.lower()) or "ascend"
        cu = int(getattr(props, "cube_core_num", None) or getattr(props, "multi_processor_count", None) or 0)
        return SimpleNamespace(
            name=name, arch=arch, compute_units=cu, sm_count=cu,
            total_memory=int(getattr(props, "total_memory", 0) or 0),
        )
    return SimpleNamespace(name=str(device), arch="cpu", compute_units=0, sm_count=0, total_memory=0)


def warm_clocks(device, *, iters: int = 100) -> None:
    """Run a brief device GEMM warmup to stabilize accelerator clocks before microbenchmarking."""
    mod = device_module_for(device)
    if mod is None:
        return
    import torch

    a = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    for _ in range(iters):
        torch.mm(a, b)
    mod.synchronize(device)
