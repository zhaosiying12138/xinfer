"""Map request-owned DeviceImage values to resized device tensors.

Platform pipelines own codec resources, stream ordering and optional image-graph replay. The
selected image_resize operator supplies the numerical resize contract for both raw and decoded views.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
from typing import Any

import torch
import torch.nn.functional as F

from xinfer.engine.executor import _to_device
from xinfer.models.interface import DeviceImage
from xinfer.platforms.devices import image_pipeline_for, jpeg_decoder_for
from xinfer.platforms.images import resize_image


class DeviceImageDecoder:
    """Decode views on the engine's image thread, using the selected platform and resize operator."""

    def __init__(self, device, image_resize=None, prefetch=None, image_quantize=None, *, max_num_cpu_threads: int = 2):
        decoder_kwargs = {}
        try:
            params = inspect.signature(jpeg_decoder_for).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if image_quantize is not None and (accepts_kw or "image_quantize" in params):
            decoder_kwargs["image_quantize"] = image_quantize
        if max_num_cpu_threads != 2 and (accepts_kw or "max_num_cpu_threads" in params):
            decoder_kwargs["max_num_cpu_threads"] = max_num_cpu_threads
        self._decode = jpeg_decoder_for(device, **decoder_kwargs)
        self.device = self._decode.device
        self._resize = image_resize or resize_image
        self._pipeline = image_pipeline_for(self._decode, self._resize, _to_device)
        self._prefetch = prefetch

    def decode_batch(self, inputs_list: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Decode and resize a batch of requests together in one platform JPEG submission."""
        if len(inputs_list) <= 1:
            return [self(inp) for inp in inputs_list]
        per_req = [{k: v for k, v in inp.items() if isinstance(v, DeviceImage)} for inp in inputs_list]
        if self._pipeline is not None:
            outs = [dict(inp) for inp in inputs_list]
            pending_slots: list[tuple[int, str]] = []
            pending_images: list[DeviceImage] = []
            for idx, imgs in enumerate(per_req):
                for name, image in imgs.items():
                    slot = image.prefetch
                    if (slot is not None and slot.owner is self._prefetch and slot.device == self.device
                            and (slot.view is not None or slot.error is not None)):
                        if slot.error is not None:
                            raise slot.error
                        outs[idx][name] = slot.view
                    else:
                        pending_slots.append((idx, name))
                        pending_images.append(
                            image if image.prefetch is None or image.prefetch.owner is self._prefetch
                            else DeviceImage(image.data, image.sizes, image.resize)
                        )
            if pending_images:
                views = self._pipeline.decode_many(pending_images)
                for (idx, name), view in zip(pending_slots, views):
                    outs[idx][name] = view
            return outs
        jpeg_slots: list[tuple[int, str]] = []
        jpeg_bufs: list[torch.Tensor] = []
        for idx, imgs in enumerate(per_req):
            for name, img in imgs.items():
                if img.data.dim() == 1:
                    jpeg_slots.append((idx, name))
                    jpeg_bufs.append(img.data)
        decoded = dict(zip(jpeg_slots, self._decode(jpeg_bufs))) if jpeg_bufs else {}
        outs = [dict(inp) for inp in inputs_list]
        groups: dict[tuple, list[tuple[int, str, torch.Tensor]]] = {}
        for idx, imgs in enumerate(per_req):
            for name, img in imgs.items():
                view = (decoded[(idx, name)] if (idx, name) in decoded
                        else _to_device(img.data, self.device).permute(2, 0, 1))
                groups.setdefault((tuple(view.shape), view.dtype, img.sizes, img.resize), []).append((idx, name, view))
        for items in groups.values():
            img = per_req[items[0][0]][items[0][1]]
            if len(items) == 1:
                idx, name, view = items[0]
                outs[idx][name] = self._resize(view, img.sizes, img.resize)
            else:
                resized = _resize(torch.stack([v for _, _, v in items], dim=0), img)
                for (idx, name, _), out_view in zip(items, resized):
                    outs[idx][name] = out_view
        return outs

    def close(self) -> None:
        close = getattr(self._decode, "close", None)
        if callable(close):
            close()

    def capture_image_graphs(self) -> int:
        return 0 if self._pipeline is None else self._pipeline.capture_image_graphs()

    @property
    def image_graph_stats(self) -> dict:
        return {} if self._pipeline is None else self._pipeline.image_graph_stats

    def __call__(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        images = {name: value for name, value in inputs.items() if isinstance(value, DeviceImage)}
        out = dict(inputs)
        if self._pipeline is not None:
            pending = []
            for name, image in images.items():
                slot = image.prefetch
                if (slot is not None and slot.owner is self._prefetch and slot.device == self.device
                        and (slot.view is not None or slot.error is not None)):
                    if slot.error is not None:
                        raise slot.error
                    out[name] = slot.view
                else:
                    pending.append(name)
            if pending:
                # A prepared request may be replayed through another engine. Its outstanding codec
                # transactions and stream-local results still belong to the original engine.
                views = self._pipeline.decode_many([
                    image if image.prefetch is None or image.prefetch.owner is self._prefetch
                    else DeviceImage(image.data, image.sizes, image.resize)
                    for image in (images[name] for name in pending)])
                out.update(zip(pending, views))
            return out
        jpegs = [name for name, image in images.items() if image.data.dim() == 1]
        decoded = {}
        if jpegs:
            decoded = dict(zip(jpegs, self._decode([images[name].data for name in jpegs])))
        for name, image in images.items():
            view = decoded[name] if name in decoded else _to_device(image.data, self.device).permute(2, 0, 1)
            out[name] = self._resize(view, image.sizes, image.resize)
        return out

    def start(self, image):
        return None if self._pipeline is None else self._pipeline.start(image)

    def start_batch(self, images):
        return None if self._pipeline is None else self._pipeline.start_batch(images)

    def decode_many(self, images):
        if self._pipeline is not None:
            return self._pipeline.decode_many(images)
        raise RuntimeError("the platform has no per-view decode pipeline")

    def decode_one(self, image):
        if self._pipeline is not None:
            return self._pipeline.decode_one(image)
        raise RuntimeError("the platform has no per-view decode pipeline")


def _resize(view: torch.Tensor, image: DeviceImage) -> torch.Tensor:
    """``[3, H, W]`` (or ``[N, 3, H, W]``) uint8 → ``[h, w, 3]`` (or ``[N, h, w, 3]``) uint8."""
    batched = view.dim() == 4
    x = view if batched else view.unsqueeze(0)
    for (mode, antialias), size in zip(image.resize, image.sizes):
        if tuple(size) != tuple(x.shape[-2:]):
            x = F.interpolate(x.float(), size=tuple(size), mode=mode, antialias=antialias, align_corners=False)
            x = x.add_(0.5).floor_().clamp_(0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous() if batched else x[0].permute(1, 2, 0).contiguous()
