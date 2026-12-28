"""Pre-quantized Per-Tensor Static HiFP8 checkpoint target preparation for ``load_mapped``."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from xinfer.loader.mapping import Source
from xinfer.loader.safetensors import SafetensorsCheckpoint
from xinfer.ops.reference import hifloat8 as hifloat8_ref

_HIFP8_ALIASES = frozenset({"hifp8", "hifloat8"})


def _find_scale_key(key: str, available: set[str]) -> str | None:
    for suffix in (".weight_scale", ".weight_scales"):
        cand = f"{key}{suffix}"
        if cand in available:
            return cand
    return None


def _owner_consumes_weight_q(owner: torch.nn.Module) -> bool:
    quant = getattr(owner, "quant", None)
    if getattr(quant, "name", None) in _HIFP8_ALIASES:
        return True
    return not hasattr(owner, "quant")


def _combine_scalar_scales(keys: tuple[str, ...]) -> Source:
    if len(keys) == 1:
        return Source.one(keys[0], torch.float32)
    return Source(keys, torch.float32, combine=lambda w: torch.stack([t.reshape(1) for t in w]).amax(0))


def _rescaled_uint8_source(
    q_keys: tuple[str, ...],
    s_keys: tuple[str, ...],
    checkpoint: SafetensorsCheckpoint,
    combine_fn,
) -> Source:
    """Dequantize each per-tensor slice with its scalar scale, combine, and requantize to ``amax(scales)``."""
    s_vals = tuple(checkpoint.get(sk, torch.float32).reshape(1) for sk in s_keys)
    s_max = torch.stack(s_vals).amax(0)

    def combine_quantized(
        tensors: list[torch.Tensor],
        scales: tuple[torch.Tensor, ...] = s_vals,
        target_scale: torch.Tensor = s_max,
        fn=combine_fn,
    ) -> torch.Tensor:
        deq = [hifloat8_ref.dequantize(t, s) for t, s in zip(tensors, scales)]
        combined = fn(deq)
        return hifloat8_ref.quantize_values(combined, scale=target_scale, per_tensor=True)[0]

    return Source(q_keys, torch.uint8, combine=combine_quantized)


def prepare_prequantized_targets(
    module: torch.nn.Module,
    mapping: Mapping[str, Source],
    checkpoint: SafetensorsCheckpoint,
    quant_cfg: Mapping,
) -> dict[str, Source]:
    """Rewrite meta targets and ``mapping`` for pre-quantized per-tensor HiFP8 checkpoints."""
    if quant_cfg.get("quant_method") not in _HIFP8_ALIASES:
        raise ValueError(f"unsupported pre-quantized format {quant_cfg.get('quant_method')!r}")
    available = set(checkpoint.keys())
    targets = dict(module.named_parameters())
    targets.update(dict(module.named_buffers()))
    new_mapping: dict[str, Source] = {}

    for target_name, source in mapping.items():
        if target_name in ("embed_tokens", "vision.pos_embed") or target_name.startswith(
            ("action.projections.", "vision.patch.")
        ):
            new_mapping[target_name] = source
            continue

        q_keys = tuple(f"{k}.weight_q" for k in source.keys)
        s_keys = tuple(_find_scale_key(k, available) for k in source.keys)
        if all(k in available for k in q_keys) and all(sk is not None for sk in s_keys):
            s_keys_clean = tuple(sk for sk in s_keys if sk is not None)
            if any(checkpoint.shape(sk) != (1,) for sk in s_keys_clean):
                raise ValueError(f"{target_name}: Per-Tensor Static HiFP8 requires scalar [1] weight scales")
            owner_name, _, attr = target_name.rpartition(".")
            owner = module.get_submodule(owner_name) if owner_name else module
            target_tensor = targets[target_name]
            if attr == "weight" and hasattr(owner, "quant") and not _owner_consumes_weight_q(owner):
                if all(k in available for k in source.keys):
                    new_mapping[target_name] = source
                else:
                    n_q = len(q_keys)

                    def _combine_deq(tensors, n_q: int = n_q, fn=source.combine):
                        qs, ss = tensors[:n_q], tensors[n_q:]
                        deq = [hifloat8_ref.dequantize(q, s) for q, s in zip(qs, ss)]
                        return fn(deq) if fn is not None else deq[0]

                    new_mapping[target_name] = Source((*q_keys, *s_keys_clean), source.dtype, combine=_combine_deq)
                continue

            shape = checkpoint.shape(q_keys[0]) if len(q_keys) == 1 else tuple(target_tensor.shape)
            if attr == "weight" and hasattr(owner, "quant"):
                q_attr, s_attr, a_attr = "weight_q", "weight_scales", "act_scale"
            else:
                q_attr, s_attr, a_attr = f"{attr}_q", f"{attr}_scales", f"{attr}_act_scale"
            if attr in owner._parameters:
                del owner._parameters[attr]
            elif attr in owner._buffers:
                del owner._buffers[attr]
            owner.register_buffer(q_attr, torch.empty(shape, dtype=torch.uint8, device="meta"), persistent=True)
            owner.register_buffer(s_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)

            q_dotted = f"{owner_name}.{q_attr}" if owner_name else q_attr
            s_dotted = f"{owner_name}.{s_attr}" if owner_name else s_attr
            is_action_qkv = False
            if len(q_keys) == 3 and target_name.endswith(".qkv") and hasattr(module, "config"):
                cfg_m = getattr(module.config, "model", module.config)
                heads = getattr(cfg_m, "num_attention_heads", 0) or 0
                head_dim = getattr(cfg_m, "head_dim", 0)
                kv_heads = getattr(cfg_m, "num_key_value_heads", 0)
                is_action_qkv = (
                    heads > 0
                    and shape[0] == (2 * heads + 2 * kv_heads) * head_dim
                    and "action." in target_name
                )

            if len(q_keys) == 1 and source.combine is None:
                new_mapping[q_dotted] = Source.one(q_keys[0], torch.uint8)
                new_mapping[s_dotted] = Source.one(s_keys_clean[0], torch.float32)
            else:
                combine_fn = (
                    source.combine
                    if (is_action_qkv and source.combine is not None)
                    else (lambda w: torch.cat(w, 0).contiguous())
                )
                new_mapping[q_dotted] = _rescaled_uint8_source(q_keys, s_keys_clean, checkpoint, combine_fn)
                new_mapping[s_dotted] = _combine_scalar_scales(s_keys_clean)

            a_keys = tuple(f"{k}.act_scale" for k in source.keys)
            if all(k in available for k in a_keys):
                owner.register_buffer(a_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)
                a_dotted = f"{owner_name}.{a_attr}" if owner_name else a_attr
                new_mapping[a_dotted] = _combine_scalar_scales(a_keys)
        elif (
            target_name.endswith(".qkv_zba")
            and len(source.keys) == 4
            and all(k in available for k in q_keys[:2])
            and all(sk is not None for sk in s_keys[:2])
            and all(k in available for k in source.keys[2:])
        ):
            # Split GDN projections: in_proj_qkv + in_proj_z in HiFP8, sensitive 2*hv in_proj_b/a in BF16.
            owner_name, _, attr = target_name.rpartition(".")
            owner = module.get_submodule(owner_name) if owner_name else module
            if attr in owner._parameters:
                del owner._parameters[attr]
            elif attr in owner._buffers:
                del owner._buffers[attr]
            qkvz_q_keys = q_keys[:2]
            qkvz_s_keys = tuple(sk for sk in s_keys[:2] if sk is not None)
            if any(checkpoint.shape(sk) != (1,) for sk in qkvz_s_keys):
                raise ValueError(f"{target_name}: Per-Tensor Static HiFP8 requires scalar [1] weight scales")
            qkvz_rows = sum(checkpoint.shape(qk)[0] for qk in qkvz_q_keys)
            qkvz_cols = checkpoint.shape(qkvz_q_keys[0])[1]
            ba_rows = checkpoint.shape(source.keys[2])[0] + checkpoint.shape(source.keys[3])[0]
            owner.register_buffer(
                "qkv_z_q", torch.empty((qkvz_rows, qkvz_cols), dtype=torch.uint8, device="meta"), persistent=True
            )
            owner.register_buffer(
                "qkv_z_scales", torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True
            )
            owner.register_buffer(
                "ba", torch.empty((ba_rows, qkvz_cols), dtype=torch.bfloat16, device="meta"), persistent=True
            )

            qz_dotted = f"{owner_name}.qkv_z_q" if owner_name else "qkv_z_q"
            sz_dotted = f"{owner_name}.qkv_z_scales" if owner_name else "qkv_z_scales"
            ba_dotted = f"{owner_name}.ba" if owner_name else "ba"
            new_mapping[qz_dotted] = _rescaled_uint8_source(
                qkvz_q_keys, qkvz_s_keys, checkpoint, lambda w: torch.cat(w, 0).contiguous()
            )
            new_mapping[sz_dotted] = _combine_scalar_scales(qkvz_s_keys)
            new_mapping[ba_dotted] = Source(
                source.keys[2:], torch.bfloat16, combine=lambda w: torch.cat(w, 0).contiguous()
            )
            a_keys = tuple(f"{k}.act_scale" for k in source.keys[:2])
            if all(k in available for k in a_keys):
                owner.register_buffer(
                    "qkv_z_act_scale", torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True
                )
                az_dotted = f"{owner_name}.qkv_z_act_scale" if owner_name else "qkv_z_act_scale"
                new_mapping[az_dotted] = _combine_scalar_scales(a_keys)
        else:
            new_mapping[target_name] = source
    return new_mapping
