"""Unit tests for Le13 stage-specific HiFloat8 attention options pass-through and defaults."""

from __future__ import annotations

from xinfer import ops
from xinfer.models.layers.quantization import QuantConfig
from xinfer.models.layers.quantization.hifloat8 import (
    ALLOWED_HIFLOAT8_OPTIONS,
    HiFloat8,
    resolve_prequantized_config,
)
from xinfer.platforms import resolve_platform


def _base_cfg(**extra) -> dict:
    cfg = {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "granularity": "per_tensor",
        "act_quant": "static_per_tensor",
        "quantize_attention": False,
        "quantize_gdn": False,
        "quantize_alpha_beta": False,
        "quantize_action_head": False,
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8", "action_head": "bf16"},
    }
    cfg.update(extra)
    return cfg


def _resolve(cfg: dict, quantization=None):
    presets = {"hifloat8": QuantConfig(groups={"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"})}
    return resolve_prequantized_config(
        None, cfg, quantization, presets, ("vision", "prefill", "action", "action_head")
    )


def test_stage_attention_options_in_allowed_and_hi_float8_init():
    assert "quantize_vision_attention" in ALLOWED_HIFLOAT8_OPTIONS
    assert "quantize_action_attention" in ALLOWED_HIFLOAT8_OPTIONS
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        m = HiFloat8(quantize_vision_attention=True, quantize_action_attention=False)
    assert m.quantize_vision_attention is True
    assert m.quantize_action_attention is False
    with ops.use_ops(table):
        m_def = HiFloat8()
    assert m_def.quantize_vision_attention is False
    assert m_def.quantize_action_attention is None


def test_resolve_prequantized_config_pass_through_and_old_ckpt_defaults():
    cfg = _base_cfg(quantize_vision_attention=True, quantize_action_attention=False)
    res = _resolve(cfg, "hifloat8")
    opts = res.options["hifloat8"]
    assert opts["quantize_vision_attention"] is True
    assert opts["quantize_action_attention"] is False
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        m = HiFloat8(**opts)
    assert m.quantize_vision_attention is True and m.quantize_action_attention is False

    # Older exported checkpoints without these keys do not set them; downstream defaults apply.
    res_old = _resolve(_base_cfg(), None)
    opts_old = res_old.options["hifloat8"]
    assert "quantize_vision_attention" not in opts_old
    assert "quantize_action_attention" not in opts_old
    with ops.use_ops(table):
        m_old = HiFloat8(**opts_old)
    assert m_old.quantize_vision_attention is False and m_old.quantize_action_attention is None


def test_user_override_static_ckpt_stage_options_allowed_without_hard_reject():
    """Static exported ckpt allows explicit quantize_attention / stage option overrides without re-calibration bans."""
    cfg = _base_cfg(act_quant="static_per_tensor", quantize_attention=False)
    user_q = {
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "options": {"hifloat8": {
            "quantize_attention": True,
            "quantize_vision_attention": True,
            "quantize_action_attention": False,
        }},
    }
    res = _resolve(cfg, user_q)
    opts = res.options["hifloat8"]
    assert opts["quantize_attention"] is True
    assert opts["quantize_vision_attention"] is True
    assert opts["quantize_action_attention"] is False

def test_qwen35_dynamic_hifloat8_preset_decouples_vision_attention():
    """Non-prequant dynamic hifloat8 preset enables prefill/action HF8 attention, keeps Vision BF16 FIA."""
    from xinfer.models.wallx.qwen35 import QUANT_PRESETS

    preset = QUANT_PRESETS["hifloat8"]
    assert preset.options["hifloat8"]["quantize_attention"] is True
    assert "quantize_vision_attention" not in preset.options["hifloat8"]
    assert "act_quant" not in preset.options["hifloat8"]  # stays default dynamic
    # Static prequantized config ignores preset options (uses exported quantize_attention).
    cfg = _base_cfg(quantize_attention=False, act_quant="static_per_tensor")
    res = resolve_prequantized_config(None, cfg, "hifloat8", QUANT_PRESETS, ("vision", "prefill", "action"))
    assert res.options["hifloat8"]["quantize_attention"] is False
    # Explicit user option still overrides preset default.
    user_override = {
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "options": {"hifloat8": {"quantize_attention": False}},
    }
    res_u = resolve_prequantized_config(None, cfg, user_override, QUANT_PRESETS, ("vision", "prefill", "action"))
    assert res_u.options["hifloat8"]["quantize_attention"] is False
