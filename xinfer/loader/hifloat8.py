"""Pre-quantized HiFloat8 checkpoint target preparation for ``load_mapped``."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from xinfer.loader.mapping import Source
from xinfer.loader.safetensors import SafetensorsCheckpoint
from xinfer.ops.reference import hifloat8 as hifloat8_ref


def _find_scale_key(key: str, available: set[str]) -> str | None:
    for suffix in (".weight_scale", ".weight_scales"):
        cand = f"{key}{suffix}"
        if cand in available:
            return cand
    return None


def explicit_hf8_options(quantization) -> dict:
    """Extract user-supplied ``options["hifloat8"]`` dict from raw ``quantization`` ({} when absent)."""
    opts = quantization.get("options") if isinstance(quantization, Mapping) else getattr(quantization, "options", None)
    if not isinstance(opts, Mapping):
        return {}
    hf8 = opts.get("hifloat8") or {}
    return dict(hf8) if isinstance(hf8, Mapping) else {}


def validate_prequantized_layout(
    checkpoint: SafetensorsCheckpoint,
    quant_cfg: dict,
    hf8_opts: Mapping,
    *,
    user_hf8_explicit: Mapping | None = None,
    path=None,
) -> None:
    """Validate merged structural HiFloat8 options against the offline-quantized tensor layout.

    Raises ``ValueError`` before model construction/loading when ``quantize_alpha_beta`` or
    ``quantize_action_head`` conflicts with the pre-quantized weights (missing BF16 fallback weights
    or missing static ``act_scale`` calibration scales). Checkpoint weight codes use keys
    ``<base_key>.weight_q`` where ``base_key`` ends with ``.weight``.
    """
    available = set(checkpoint.keys())
    user_explicit = dict(user_hf8_explicit or {})
    hf8_opts = dict(hf8_opts or {})

    q_base_keys = {k[:-len(".weight_q")] for k in available if k.endswith(".weight_q")}
    w_base_keys = {k for k in available if k.endswith(".weight")}
    has_qkv_q = any(k.endswith("linear_attn.in_proj_qkv.weight") for k in q_base_keys)
    has_z_q = any(k.endswith("linear_attn.in_proj_z.weight") for k in q_base_keys)
    has_b_q = any(k.endswith("linear_attn.in_proj_b.weight") for k in q_base_keys)
    has_a_q = any(k.endswith("linear_attn.in_proj_a.weight") for k in q_base_keys)
    has_b_w = any(k.endswith("linear_attn.in_proj_b.weight") for k in w_base_keys)
    has_a_w = any(k.endswith("linear_attn.in_proj_a.weight") for k in w_base_keys)

    exp_qab = quant_cfg.get("quantize_alpha_beta")
    qab_eff = bool(hf8_opts.get("quantize_alpha_beta", bool(exp_qab) if exp_qab is not None else False))
    if (exp_qab is not None or "quantize_alpha_beta" in user_explicit) and has_qkv_q and has_z_q:
        exp_label = bool(exp_qab) if exp_qab is not None else (has_b_q and has_a_q)
        if has_b_w and has_a_w and not has_b_q and qab_eff:
            raise ValueError(
                f"checkpoint {path} pre-quantized layout has quantize_alpha_beta=False (partial: only in_proj_qkv and "
                f"in_proj_z are quantized, in_proj_b/in_proj_a are BF16); incompatible with quantize_alpha_beta=True "
                f"(exported quantize_alpha_beta={exp_label}, current quantize_alpha_beta={qab_eff}; "
                "missing qkv_zba 4-way layout / calibrated qkv_zba act_scale)"
            )
        if has_b_q and not qab_eff:
            raise ValueError(
                f"checkpoint {path} pre-quantized layout has quantize_alpha_beta=True (full qkv_zba offline "
                f"quantization, no BF16 in_proj_a/in_proj_b weights); incompatible with quantize_alpha_beta=False "
                f"(exported quantize_alpha_beta={exp_label}, current quantize_alpha_beta={qab_eff}; "
                "cannot restore BF16 in_proj_a/b from HiFloat8 weight_q)"
            )

    raw_groups = quant_cfg.get("groups")
    exported_groups = raw_groups if isinstance(raw_groups, Mapping) else {}
    exported_head_hf8 = (
        exported_groups.get("action_head") == "hifloat8"
        if "action_head" in exported_groups
        else bool(quant_cfg.get("quantize_action_head", False))
    )
    qah_eff = bool(hf8_opts.get("quantize_action_head", exported_head_hf8))
    head_all = [
        k for k in available
        if k.startswith(("model.action_processor.", "action_preprocessor."))
        and "time_mlp" not in k and "normalizer" not in k
    ]
    if head_all:
        has_hq = any(k.endswith(".weight_q") for k in head_all)
        has_hw = any(k.endswith(".weight") for k in head_all)
        if not qah_eff and has_hq and not has_hw:
            exp_qah_label = bool(quant_cfg.get("quantize_action_head", True))
            raise ValueError(
                f"checkpoint {path} action_head weights are offline-quantized to HiFloat8 (no BF16 action_head .weight "
                f"in checkpoint); incompatible with quantize_action_head=False (exported quantize_action_head="
                f"{exp_qah_label}, current quantize_action_head={qah_eff})"
            )
        is_static_act = str(hf8_opts.get("act_quant") or "dynamic") in ("static", "static_per_tensor")
        if qah_eff and is_static_act:
            has_h_act = any(".act_scale" in k or k.endswith("act_scale") for k in head_all)
            if not has_h_act:
                raise ValueError(
                    f"checkpoint {path} lacks calibrated action_head static act_scale tensors (act_quant='static'); "
                    f"incompatible with quantize_action_head=True (exported quantize_action_head={exported_head_hf8}, "
                    f"current quantize_action_head={qah_eff}; missing action_head act_scale)"
                )


def _owner_consumes_weight_q(module: torch.nn.Module, owner: torch.nn.Module, target_name: str) -> bool:
    quant = getattr(owner, "quant", None)
    if getattr(quant, "name", None) == "hifloat8":
        return True
    if not hasattr(owner, "quant"):
        return True
    if getattr(module, "numerics", "optimized") == "optimized" and target_name.startswith(
        ("flow_head.", "action_head.")
    ):
        return True
    return False


def _combine_scales(
    keys: tuple[str, ...],
    source: Source,
    model_attrs: dict[str, int],
    shapes: list[tuple[int, ...]],
    row_counts: list[int] | None = None,
):
    """Build a ``Source`` combining per-tensor ``[1]`` or per-channel ``[N]`` float32 weight scales."""
    if len(keys) == 1 and source.combine is None:
        return Source.one(keys[0], torch.float32)
    if all(s == (1,) for s in shapes):
        return Source(keys, torch.float32, combine=lambda w: torch.stack([t.reshape(1) for t in w]).amax(0))

    def _expand_per_channel(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        if row_counts is None:
            return [t.reshape(-1) for t in tensors]
        return [
            t.reshape(1).expand(rows) if t.numel() == 1 else t.reshape(-1)
            for t, rows in zip(tensors, row_counts)
        ]

    if "num_heads" in model_attrs:
        heads = model_attrs["num_heads"]

        def combine_qkv_scales(tensors: list[torch.Tensor], h: int = heads) -> torch.Tensor:
            q_s, k_s, v_s = _expand_per_channel(tensors)
            pairs = q_s.view(h, 2, -1)
            return torch.cat((pairs[:, 0].flatten(), k_s, v_s, pairs[:, 1].flatten())).contiguous()

        return Source(keys, torch.float32, combine=combine_qkv_scales)
    return Source(
        keys,
        torch.float32,
        combine=lambda w: torch.cat(_expand_per_channel(w), 0).contiguous(),
    )


def _rescaled_uint8_source(
    q_keys: tuple[str, ...],
    s_keys: tuple[str, ...],
    checkpoint: SafetensorsCheckpoint,
    combine_fn,
) -> Source:
    """Dequantize each per-tensor slice with its own scalar scale, combine, and requantize to ``amax(scales)``."""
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
        return hifloat8_ref.quantize_values(combined, scale=target_scale)[0]

    return Source(q_keys, torch.uint8, combine=combine_quantized)


def prepare_prequantized_targets(
    module: torch.nn.Module,
    mapping: Mapping[str, Source],
    checkpoint: SafetensorsCheckpoint,
    quant_cfg: dict,
) -> dict[str, Source]:
    """Rewrite meta targets and ``mapping`` for pre-quantized HiFloat8 checkpoints without BF16 allocation."""
    if quant_cfg.get("quant_method") != "hifloat8":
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
            s_shapes = [checkpoint.shape(sk) for sk in s_keys_clean]
            q_rows = [checkpoint.shape(qk)[0] for qk in q_keys]
            owner_name, _, attr = target_name.rpartition(".")
            owner = module.get_submodule(owner_name) if owner_name else module
            target_tensor = targets[target_name]
            if (
                attr == "weight" and hasattr(owner, "quant")
                and not _owner_consumes_weight_q(module, owner, target_name)
            ):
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
            per_tensor_all = all(s == (1,) for s in s_shapes)
            scale_shape = (1,) if per_tensor_all else (shape[0],)
            owner.register_buffer(q_attr, torch.empty(shape, dtype=torch.uint8, device="meta"), persistent=True)
            owner.register_buffer(s_attr, torch.empty(scale_shape, dtype=torch.float32, device="meta"), persistent=True)

            q_dotted = f"{owner_name}.{q_attr}" if owner_name else q_attr
            s_dotted = f"{owner_name}.{s_attr}" if owner_name else s_attr
            is_action_qkv = False
            heads = 0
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
            elif per_tensor_all:
                combine_fn = (
                    source.combine
                    if (is_action_qkv and source.combine is not None)
                    else (lambda w: torch.cat(w, 0).contiguous())
                )
                new_mapping[q_dotted] = _rescaled_uint8_source(q_keys, s_keys_clean, checkpoint, combine_fn)
                new_mapping[s_dotted] = _combine_scales(
                    s_keys_clean, source, {"num_heads": heads} if is_action_qkv else {}, s_shapes, q_rows
                )
            elif is_action_qkv:
                new_mapping[q_dotted] = Source(q_keys, torch.uint8, combine=source.combine)
                new_mapping[s_dotted] = _combine_scales(s_keys_clean, source, {"num_heads": heads}, s_shapes, q_rows)
            else:
                new_mapping[q_dotted] = Source(q_keys, torch.uint8, combine=lambda w: torch.cat(w, 0).contiguous())
                new_mapping[s_dotted] = _combine_scales(s_keys_clean, source, {}, s_shapes, q_rows)

            a_keys = tuple(f"{k}.act_scale" for k in source.keys)
            if all(k in available for k in a_keys):
                owner.register_buffer(a_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)
                a_dotted = f"{owner_name}.{a_attr}" if owner_name else a_attr
                if len(a_keys) == 1:
                    new_mapping[a_dotted] = Source.one(a_keys[0], torch.float32)
                else:
                    new_mapping[a_dotted] = Source(
                        a_keys, torch.float32, combine=lambda w: torch.stack([t.reshape(1) for t in w]).amax(0)
                    )
        elif (
            target_name.endswith(".qkv_zba")
            and len(source.keys) == 4
            and all(k in available for k in q_keys[:2])
            and all(sk is not None for sk in s_keys[:2])
            and all(k in available for k in source.keys[2:])
        ):
            # Partial qkv_zba (in_proj_qkv + in_proj_z quantized, in_proj_b + in_proj_a BF16)
            owner_name, _, attr = target_name.rpartition(".")
            owner = module.get_submodule(owner_name) if owner_name else module
            if attr in owner._parameters:
                del owner._parameters[attr]
            elif attr in owner._buffers:
                del owner._buffers[attr]
            qkvz_q_keys = q_keys[:2]
            qkvz_s_keys = tuple(sk for sk in s_keys[:2] if sk is not None)
            qkvz_s_shapes = [checkpoint.shape(sk) for sk in qkvz_s_keys]
            qkvz_rows = [checkpoint.shape(qk)[0] for qk in qkvz_q_keys]
            qkvz_cols = checkpoint.shape(qkvz_q_keys[0])[1]
            qkvz_per_tensor = all(s == (1,) for s in qkvz_s_shapes)
            qkvz_scale_shape = (1,) if qkvz_per_tensor else (sum(qkvz_rows),)
            owner.register_buffer(
                "qkv_z_q",
                torch.empty((sum(qkvz_rows), qkvz_cols), dtype=torch.uint8, device="meta"),
                persistent=True,
            )
            owner.register_buffer(
                "qkv_z_scales",
                torch.empty(qkvz_scale_shape, dtype=torch.float32, device="meta"),
                persistent=True,
            )

            ba_rows = checkpoint.shape(source.keys[2])[0] + checkpoint.shape(source.keys[3])[0]
            owner.register_buffer(
                "ba",
                torch.empty((ba_rows, qkvz_cols), dtype=torch.bfloat16, device="meta"),
                persistent=True,
            )

            qz_dotted = f"{owner_name}.qkv_z_q" if owner_name else "qkv_z_q"
            sz_dotted = f"{owner_name}.qkv_z_scales" if owner_name else "qkv_z_scales"
            ba_dotted = f"{owner_name}.ba" if owner_name else "ba"
            if qkvz_per_tensor:
                new_mapping[qz_dotted] = _rescaled_uint8_source(
                    qkvz_q_keys, qkvz_s_keys, checkpoint, lambda w: torch.cat(w, 0).contiguous()
                )
            else:
                new_mapping[qz_dotted] = Source(
                    qkvz_q_keys, torch.uint8, combine=lambda w: torch.cat(w, 0).contiguous()
                )
            new_mapping[sz_dotted] = _combine_scales(qkvz_s_keys, source, {}, qkvz_s_shapes, qkvz_rows)
            new_mapping[ba_dotted] = Source(
                source.keys[2:], torch.bfloat16, combine=lambda w: torch.cat(w, 0).contiguous()
            )
            a_keys = tuple(f"{k}.act_scale" for k in source.keys[:2])
            if all(k in available for k in a_keys):
                owner.register_buffer(
                    "qkv_z_act_scale", torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True
                )
                az_dotted = f"{owner_name}.qkv_z_act_scale" if owner_name else "qkv_z_act_scale"
                new_mapping[az_dotted] = Source(
                    a_keys, torch.float32, combine=lambda w: torch.stack([t.reshape(1) for t in w]).amax(0)
                )
        else:
            new_mapping[target_name] = source
    return new_mapping
