"""Map request-owned DeviceImage values to resized device tensors.

The selected image_resize and image_quantize operators supply the numerical resize contract
for both raw and decoded views.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
from typing import Any

from xinfer.engine.executor import _to_device
from xinfer.models.interface import DeviceImage
from xinfer.platforms.devices import jpeg_decoder_for
from xinfer.platforms.images import resize_image


class DeviceImageDecoder:
    """Decode views on the engine's image thread, using the selected platform and resize operator."""

    def __init__(self, device, image_resize=None, image_quantize=None):
        decoder_kwargs = {}
        if image_quantize is not None:
            try:
                params = inspect.signature(jpeg_decoder_for).parameters
            except (TypeError, ValueError):
                params = {}
            if "image_quantize" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                decoder_kwargs["image_quantize"] = image_quantize
        self._decode = jpeg_decoder_for(device, **decoder_kwargs)
        self.device = self._decode.device
        self._resize = image_resize or resize_image

    def close(self) -> None:
        close = getattr(self._decode, "close", None)
        if callable(close):
            close()

    def __call__(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        images = {name: value for name, value in inputs.items() if isinstance(value, DeviceImage)}
        out = dict(inputs)
        jpegs = [name for name, image in images.items() if image.data.dim() == 1]
        decoded = dict(zip(jpegs, self._decode([images[name].data for name in jpegs]))) if jpegs else {}
        for name, image in images.items():
            view = decoded[name] if name in decoded else _to_device(image.data, self.device).permute(2, 0, 1)
            out[name] = self._resize(view, image.sizes, image.resize)
        return out
