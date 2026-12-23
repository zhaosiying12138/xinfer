"""WALL-OSS-1.0-Nano on the CUDA backend's kernels (``numerics="optimized"``, the default).

The ViT and the prompt stream are the shared ``xinfer/models/wallx/optimized.py``. The action stage runs the steps
of the reference composition (``numerics="reference"``, the wall-x model under autocast) on operators of
``xinfer/ops/reference/`` (each a kernel call) chosen for its 16 rows and width 1024, where the GEMMs with
fused norms and residuals have no fast kernel: the adaptive norms are separate calls that also add the gated residual
(the two norms of a linear layer, around its identity mixer, in one call), and the GEMMs are plain (the output
projections and the MLP down projection read ``[K, N]`` weights, which select the small-M kernel).
Differences to the reference:

- conditioning: the flow condition and every adaptive norm's modulation are computed in FP32 once at load, for the
  fixed flow times (``t_k`` of the generated rows, 1 of the pinned RTC rows), and the norms take them in FP32. The
  reference projects the modulations in BF16;
- each step embeds ``[z | dof mask]`` in FP32 in one call; the full layers' ``[q | k | v | gate]`` GEMM, q/k norms,
  RoPE and K/V append are one call, and attention reads the prompt K/V and the action keys from the head-major
  cache, with the action mask as per-column row ranges;
- the readout uses the FP32 weight on the normed rows (FP32 accumulation) and the velocity stays FP32; the
  readout, the velocity of the uncommanded dimensions, the Euler step and the pinned rows are one call. The
  reference reads out with a BF16 GEMM and rounds the velocity to BF16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from xinfer.loader import Source
from xinfer.models.layers.quantization.hifloat8 import (
    act_granularity_str,
    lookup_layer_override,
    normalize_act_quant,
    normalize_granularity,
    validate_layer_granularities,
)
from xinfer.models.wallx.optimized import (PREFILL_STAGE_OPS, VISION_STAGE_OPS, ParamGroup, column_ranges,
                                           q_k_v_gate, vision_prompt_weight_mapping)
from xinfer.ops import active_ops
from xinfer.ops.reference import hifloat8 as hifloat8_ref

DTYPE = torch.bfloat16

OPTIMIZED_STAGE_OPS = {
    "vision": VISION_STAGE_OPS,
    "prefill": PREFILL_STAGE_OPS,
    "action": ("gemm_epilogue", "gemm_glu_epilogue", "qkv_norm_rope_kvcache", "gated_kvcache_attention",
               "modulated_rms_norm", "gated_residual_modulated_rms_norm", "identity_layer_norms_", "flow_input_embed",
               "flow_velocity_euler"),
}
ACTION_STAGE_OPS_HIFLOAT8 = (
    "hifloat8_quantize", "hifloat8_gemm_epilogue", "hifloat8_gemm_glu_quantize", "zero_centered_rms_norm", "rope_full",
    "gated_kvcache_attention", "modulated_rms_norm", "gated_residual_modulated_rms_norm",
    "identity_layer_norms_", "hifloat8_modulated_rms_norm_quantize",
    "hifloat8_gated_residual_modulated_rms_norm_quantize", "hifloat8_identity_layer_norms_quantize",
    "flow_input_embed", "flow_velocity_euler",
)


def _is_hf8_kv_launch_error(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    return (
        "hf8_qkv_norm_rope_kvcache_hf8" in msg
        or "hf8_cube_gated_kvcache_action" in msg
        or "hf8_action_splitkv" in msg
        or "hf8_quant_prompt_kv" in msg
        or "xinfer_aot launcher failed" in msg
        or "launcher failed" in msg
    )


def _hf8_action_kv_native_ready(ep) -> bool:
    """Check host attrs and native entry symbols for the HF8 KV + Cube action chain without launching."""
    if not (
        hasattr(ep, "kvcache_norm_rope_hf8")
        and hasattr(ep, "cube_action_splitkv")
        and hasattr(ep, "quant_prompt_kv")
    ):
        return False
    try:
        from xinfer.ops.backends.ascend import _native
    except ImportError:
        return False
    if not _native.enabled():
        return False
    lib = _native.core_library()
    if lib is None:
        return False
    tvm_lib = _native.lib
    for name in (
        "hf8_quant_prompt_kv",
        "hf8_qkv_norm_rope_kvcache_hf8",
        "hf8_cube_gated_kvcache_action_scan64_d256",
        "hf8_cube_gated_kvcache_action_d256",
        "hf8_action_splitkv_reduce_gate_d256",
    ):
        has_c = _native.has_symbol(lib, f"xinfer_aot_{name}_call")
        has_ffi = tvm_lib is not None and hasattr(tvm_lib, name)
        if not (has_c or has_ffi):
            return False
    return True


class OptimizedAction(nn.Module):
    """The action stream over the ``H`` action rows and the model's FP32 flow head.

    GEMM weights are ``[N, K]``; the output and down projections are stored ``[K, N]`` (``o_t``, ``down_t``).
    ``prepare``
    builds the modulation tables after the weights are loaded and releases the FP32 projections.

    Args:
        config: ``WallOSS10NanoConfig`` of the checkpoint.
        flow_head: The model's ``FlowHead`` (input projection, flow-time condition, readout).
    """

    def __init__(self, config, flow_head, quant: str | None = None, *, hf8_opts: dict | None = None):
        super().__init__()
        if quant not in (None, "hifloat8"):
            raise ValueError(f"OptimizedAction: quant must be None or 'hifloat8', got {quant!r}")
        self.quant = quant
        opts = dict(hf8_opts or {}) if quant == "hifloat8" else {}
        self.granularity, self.weight_scale_mode = (
            normalize_granularity(opts.get("granularity"), opts.get("weight_scale_mode"))
            if quant == "hifloat8" else ("per_tensor", "amax")
        )
        raw_act_q = opts.get("act_quant") if quant == "hifloat8" else None
        self.act_quant = normalize_act_quant(raw_act_q) if quant == "hifloat8" else "dynamic"
        self.act_granularity = (
            (opts.get("act_granularity") or act_granularity_str(raw_act_q)) if quant == "hifloat8" else None
        )
        self.act_per_tensor_default = (
            (self.act_granularity == "per_tensor")
            if self.act_granularity is not None else self.granularity == "per_tensor"
        )
        self.quantize_attention = bool(opts.get("quantize_attention", False))
        qaa_opt = opts.get("quantize_action_attention") if quant == "hifloat8" else None
        if qaa_opt is not None:
            self.quantize_attention = bool(qaa_opt)
        self.quantize_action_attention = self.quantize_attention
        self.quantize_action_head = bool(opts.get("quantize_action_head", False))
        self.layer_granularities = (
            validate_layer_granularities(opts.get("layer_granularities") or {}) if quant == "hifloat8" else {}
        )
        self.allow_cpu = bool(opts.get("allow_cpu", False))
        if quant == "hifloat8":
            stage_ops = ACTION_STAGE_OPS_HIFLOAT8
            if self.quantize_attention:
                stage_ops = tuple(
                    "hifloat8_gated_kvcache_attention" if op == "gated_kvcache_attention" else op
                    for op in stage_ops
                )
            self.stage_ops = stage_ops
        else:
            self.stage_ops = OPTIMIZED_STAGE_OPS["action"]
        self.config = config
        m = config.model
        a, i, cond = m.action_hidden_size, m.action_intermediate_size, m.adarms_cond_dim
        heads, kv, d = m.num_attention_heads, m.num_key_value_heads, m.head_dim
        self.layers = nn.ModuleList()
        for kind in m.layer_types:
            shapes = dict(gate_up=(2 * i, a), down_t=(i, a))
            if kind == "full_attention":  # qkv rows [q | k | v | gate]
                shapes.update(qkv=((2 * heads + 2 * kv) * d, a), q_norm=(d,), k_norm=(d,), o_t=(heads * d, a))
            self.layers.append(ParamGroup(**shapes))
        # The adaptive norms' projections in call order (layer i input, then post; the final norm), FP32.
        self.projections = nn.ModuleList(ParamGroup(weight=(3 * a, cond), bias=(3 * a,))
                                         for _ in range(2 * len(m.layer_types) + 1))
        self.flow_head = flow_head
        self.ops = active_ops()
        self.host_steps: list[float] = []

    def _per_tensor_for(self, layer_prefix: str | None, kind: str) -> bool:
        aliases: list[str] = []
        if layer_prefix:
            if layer_prefix.endswith(".proj_back"):
                aliases.append(f"{layer_prefix[:-10]}.action_proj_back")
            elif layer_prefix.endswith(".action_proj_back"):
                aliases.append(f"{layer_prefix[:-17]}.proj_back")
        default_pt = (
            self.act_per_tensor_default if kind == "activation" else (self.granularity == "per_tensor")
        )
        return lookup_layer_override(
            self.layer_granularities, layer_prefix, kind, aliases=aliases, default_per_tensor=default_pt
        )

    def _scale_kw(self, group: nn.Module, name: str, *, layer_prefix: str | None = None) -> dict:
        if self.quant != "hifloat8":
            return {}
        pt = self._per_tensor_for(layer_prefix, "activation")
        if self.act_quant != "static":
            return {"per_tensor": pt}
        candidates = [f"{name}_act_scale"]
        if name == "proj_back":
            candidates.append("action_proj_back_act_scale")
        scale = None
        for attr in candidates:
            scale = getattr(group, attr, None)
            if scale is not None:
                break
        if scale is None and group is self:
            sub = getattr(self.flow_head, "w1" if name == "w1" else "action_proj_back", None)
            if sub is not None:
                scale = getattr(sub, "act_scale", None)
        if scale is None:
            raise ValueError(
                f"hifloat8 act_quant='static' requires calibrated '{name}_act_scale' buffers"
            )
        return {"scale": scale, "per_tensor": pt}

    def quantize_weights(self, mode: str = "amax") -> None:
        """After loading, quantize action weights to HiFloat8 (transposing ``o_t``/``down_t`` to ``[N, K]``)."""
        if self.quant != "hifloat8":
            return
        m = self.config.model
        for idx, (kind, layer) in enumerate(zip(m.layer_types, self.layers)):
            for t_name in ("o_t", "down_t"):
                if hasattr(layer, t_name) and not hasattr(layer, f"{t_name}_q"):
                    w_nk = getattr(layer, t_name).t().contiguous()
                    delattr(layer, t_name)
                    setattr(layer, t_name, torch.nn.Parameter(w_nk, requires_grad=False))
            names = ("qkv", "o_t", "gate_up", "down_t") if kind == "full_attention" else ("gate_up", "down_t")
            for name in names:
                g = "per_tensor" if self._per_tensor_for(f"action.layers.{idx}.{name}", "weight") else "per_channel"
                layer.quantize(self.quant, self.ops, name, granularity=g, mode=mode, allow_cpu=self.allow_cpu)
        if self.quantize_action_head:
            head_targets = (
                ("w1", self.flow_head.w1),
                ("proj_back", self.flow_head.action_proj_back),
            )
            for attr, sub in head_targets:
                if hasattr(sub, "weight_q") and hasattr(sub, "weight_scales"):
                    self.register_buffer(f"{attr}_q", sub.weight_q, persistent=False)
                    self.register_buffer(f"{attr}_scales", sub.weight_scales, persistent=False)
                    if hasattr(sub, "act_scale"):
                        self.register_buffer(f"{attr}_act_scale", sub.act_scale, persistent=False)
                    continue
                w_bf16 = sub.weight.to(DTYPE).contiguous()
                if w_bf16.device.type != "npu" and not (w_bf16.device.type == "cpu" and self.allow_cpu):
                    raise RuntimeError(
                        f"HiFloat8 quantization is Ascend-exclusive and requires an NPU device, got {w_bf16.device}"
                    )
                gran = "per_tensor" if self._per_tensor_for(f"action.flow_head.{attr}", "weight") else "per_channel"
                if mode == "mse":
                    q, s = hifloat8_ref.quantize_weight(w_bf16, mode="mse", granularity=gran)
                else:
                    q, s = self.ops.hifloat8_quantize(w_bf16, per_tensor=(gran == "per_tensor"))
                self.register_buffer(f"{attr}_q", q, persistent=False)
                self.register_buffer(f"{attr}_scales", s, persistent=False)
                if hasattr(sub, "act_scale"):
                    self.register_buffer(f"{attr}_act_scale", sub.act_scale, persistent=False)

    def times(self, device) -> torch.Tensor:
        """FP32 flow times ``linspace(0, 1, steps + 1)``, shifted, times ``s`` (as ``WallOSS10Nano.denoise``)."""
        m = self.config.model
        times = torch.linspace(0.0, 1.0, self.config.num_steps + 1, device=device, dtype=torch.float32)
        if m.time_shift != 1.0:
            times = (m.time_shift * times) / (1 + (m.time_shift - 1) * times)
        return times * m.flow_time_scale

    @torch.no_grad()
    def prepare(self) -> None:
        """After loading, on the weights' device: the modulations of every step and norm, the step sizes on the
        host and the stacked input projection; then the FP32 projections are released.

        Each step holds one FP32 view of shape ``[1, 3 * hidden]`` per norm.
        The last step holds the modulation for pinned RTC rows.
        """
        from xinfer.models.layers.quantization.base import Unquantized

        head = self.flow_head

        def _linear_fp32_weight(lin) -> torch.Tensor:
            if hasattr(lin, "weight") and lin.weight is not None:
                return lin.weight.float()
            return hifloat8_ref.dequantize(lin.weight_q, lin.weight_scales).float()

        for cond_lin in (head.time_mlp_in, head.time_mlp_out):
            if not hasattr(cond_lin, "weight") and hasattr(cond_lin, "weight_q"):
                cond_lin.register_parameter(
                    "weight",
                    torch.nn.Parameter(_linear_fp32_weight(cond_lin), requires_grad=False),
                )
                cond_lin.quant = Unquantized()
        w1_dev = head.w1.weight.device if hasattr(head.w1, "weight") else head.w1.weight_q.device
        times = self.times(w1_dev)
        conditions = head.condition(torch.cat((times[:-1], times.new_ones(1))))  # [steps + 1, cond] FP32
        mods = torch.stack([F.linear(conditions, p.weight, p.bias) for p in self.projections], dim=1)
        mods = mods.unsqueeze(2).contiguous()
        self.modulations = tuple(step.unbind(0) for step in mods.unbind(0))
        self.host_steps = (times[1:] - times[:-1]).tolist()
        self.embed_weight = _linear_fp32_weight(head.w1)[None].contiguous()
        if (
            not (self.quant == "hifloat8" and self.quantize_action_head)
            and not hasattr(head.action_proj_back, "weight")
            and hasattr(head.action_proj_back, "weight_q")
        ):
            head.action_proj_back.register_parameter(
                "weight",
                torch.nn.Parameter(_linear_fp32_weight(head.action_proj_back), requires_grad=False),
            )
        del self.projections

    def forward(self, x, prompt_kv, cos, sin, out):
        """Euler flow over the action rows; writes ``out`` ``[1, H, D]`` FP32 (inputs as in ``WallOSS10Nano.denoise``).

        Args:
            x: The stage inputs.
            prompt_kv: ``[full-attention layers, 2, 1, kv_heads, P, head_dim]`` BF16.
            cos: FP32 ``[H, rotary_dim / 2]`` compact cosines of the action positions.
            sin: FP32 ``[H, rotary_dim / 2]`` compact sines.
            out: Output ``[1, H, D]`` FP32.
        """
        c, ops, m = self.config, self.ops, self.config.model
        heads, kv_heads, d, eps = m.num_attention_heads, m.num_key_value_heads, m.head_dim, m.rms_norm_eps
        noise, dof = x["noise"].to(torch.float32), x["dof_mask"].to(torch.float32)
        rows, p = noise.shape[1], prompt_kv.shape[-2]
        dof_mask = padding = pinned = prefix = None
        if not x["dof_mask_all"]:
            dof_mask, padding = dof, x["padding_action"].to(torch.float32) - noise
        z = noise
        if "rtc_actions" in x:
            pinned = x["inference_delay"].reshape(1).to(torch.int32)
            prefix = x["rtc_actions"].to(torch.float32)
            z = torch.where((torch.arange(rows, device=noise.device) < pinned)[None, :, None], prefix, noise)
        full = m.full_attention_layers
        ep = ops.hifloat8_qkv_rope_epilogue
        base_hf8_kv = (
            self.quant == "hifloat8"
            and self.quantize_attention
            and hasattr(ep, "kvcache_norm_rope_hf8")
            and hasattr(ep, "cube_action_splitkv")
            and heads == 8 and kv_heads == 2 and d == 256 and m.rotary_dim == 64
        )
        qkv_res = None
        if base_hf8_kv and _hf8_action_kv_native_ready(ep):
            try:
                qkv_res = ep.quant_prompt_kv(prompt_kv, rows)
            except RuntimeError as exc:
                if not _is_hf8_kv_launch_error(exc):
                    raise
                qkv_res = None
        use_hf8_kvcache = bool(base_hf8_kv and qkv_res is not None)
        cache_hf8 = kv_scales_list = None
        cache = start = None
        if use_hf8_kvcache:
            cache_hf8, kv_scales_all, scales_5_all = qkv_res
            kv_scales_list = [
                (kv_scales_all[slot, 0:1], kv_scales_all[slot, 1:2], kv_scales_all[slot], scales_5_all[slot])
                for slot in range(len(full))
            ]
        else:
            cache = torch.empty((*prompt_kv.shape[:-2], p + rows, prompt_kv.shape[-1]), dtype=prompt_kv.dtype,
                                device=prompt_kv.device)
            cache[..., :p, :].copy_(prompt_kv)
            start = torch.full((1,), p, dtype=torch.int32, device=noise.device)

        def ensure_bf16_cache() -> None:
            nonlocal cache, start
            if cache is None:
                cache = torch.empty((*prompt_kv.shape[:-2], p + rows, prompt_kv.shape[-1]), dtype=prompt_kv.dtype,
                                    device=prompt_kv.device)
                cache[..., :p, :].copy_(prompt_kv)
                start = torch.full((1,), p, dtype=torch.int32, device=noise.device)

        def run_bf16_cache_attn(slot, i, layer, nq, qkv_w, o_w, o_kw):
            """Run one full-attention layer on the verified BF16 cache branch and return quantized ``o``."""
            ensure_bf16_cache()
            keys, vals = cache[slot, 0], cache[slot, 1]  # [1, KV, P + H, D]
            attn_op = (
                ops.hifloat8_gated_kvcache_attention
                if self.quantize_attention
                else ops.gated_kvcache_attention
            )
            if hasattr(ops.hifloat8_qkv_rope_epilogue, "kvcache_norm_rope"):
                q_bnsd, gate_out = ops.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
                    nq, qkv_w, layer.q_norm, layer.k_norm, cos, sin,
                    keys[0], vals[0], p, heads, kv_heads, d, m.rotary_dim, eps,
                )
                o = attn_op(
                    q_bnsd.transpose(0, 1)[None], keys.transpose(1, 2), vals.transpose(1, 2),
                    start, p, gate_out[None], flash_mask=flash_mask, scale=d ** -0.5,
                )
            else:
                packed = ops.hifloat8_gemm_epilogue(nq, qkv_w)
                qd, kvd = heads * d, kv_heads * d
                q_raw, k_raw, v_raw, gate_rows = packed.split((qd, kvd, kvd, qd), dim=-1)
                q_normed = ops.zero_centered_rms_norm(
                    q_raw.reshape(-1, d).contiguous(), layer.q_norm, eps,
                )
                k_normed = ops.zero_centered_rms_norm(
                    k_raw.reshape(-1, d).contiguous(), layer.k_norm, eps,
                )
                q_attn, k_attn = ops.rope_full(
                    q_normed.view(1, rows, heads, d),
                    k_normed.view(1, rows, kv_heads, d),
                    cos[None],
                    sin[None],
                    m.rotary_dim,
                )
                keys[:, :, p : p + rows, :].copy_(k_attn.transpose(1, 2))
                vals[:, :, p : p + rows, :].copy_(v_raw.view(1, rows, kv_heads, d).transpose(1, 2))
                o = attn_op(
                    q_attn, keys.transpose(1, 2), vals.transpose(1, 2), start, p, gate_rows[None],
                    flash_mask=flash_mask, scale=d ** -0.5,
                )
            return (
                quant_for_gemm(ops, o[0], o_w, **o_kw)
                if quant_for_gemm is not None
                else ops.hifloat8_quantize(o[0], **o_kw)
            )

        flash_mask = column_ranges(x["action_mask"])
        pinned_mods = self.modulations[c.num_steps]

        def mod(step_mods, j, name="modulation"):
            """The modulation arguments of norm ``j``: the step's, and the pinned rows' with RTC."""
            if pinned is None:
                return {name: step_mods[j]}
            return {name: step_mods[j], f"pinned_{name}": pinned_mods[j], "pinned_rows": pinned}

        gemm_epilogue = ops.gemm_epilogue
        gemm_glu_epilogue = ops.gemm_glu_epilogue
        identity_layer_norms_ = ops.identity_layer_norms_
        gated_residual_modulated_rms_norm = ops.gated_residual_modulated_rms_norm
        quant_for_gemm = getattr(ops.hifloat8_quantize, "for_gemm", None) if self.quant == "hifloat8" else None
        glu_for_gemm = getattr(ops.hifloat8_gemm_glu_quantize, "for_gemm", None) if self.quant == "hifloat8" else None
        for step in range(c.num_steps):
            mods = self.modulations[step]
            if self.quant == "hifloat8" and self.quantize_action_head:
                x_cat = torch.cat([z, dof], dim=-1).to(DTYPE)
                xq, xs = ops.hifloat8_quantize(
                    x_cat.reshape(-1, x_cat.shape[-1]),
                    **self._scale_kw(self, "w1", layer_prefix="action.flow_head.w1"),
                )
                h = ops.hifloat8_gemm_epilogue((xq, xs), (self.w1_q, self.w1_scales)).view(z.shape[0], rows, -1)
            else:
                h = ops.flow_input_embed(z, self.embed_weight, extra=dof)
            branch = gate = None
            for i, layer in enumerate(self.layers):
                if i in full:
                    slot = full.index(i)
                    if self.quant == "hifloat8":
                        qkv_w = layer.quantized("qkv")
                        qkv_kw = self._scale_kw(layer, "qkv", layer_prefix=f"action.layers.{i}.qkv")
                        if qkv_kw.get("scale") is not None:
                            if branch is None:
                                nq, gate_in = ops.hifloat8_modulated_rms_norm_quantize(
                                    h, eps=eps, **mod(mods, 2 * i), **qkv_kw
                                )
                            else:
                                nq, gate_in, h = ops.hifloat8_gated_residual_modulated_rms_norm_quantize(
                                    h, branch, gate, eps=eps, **mod(mods, 2 * i), **qkv_kw
                                )
                        else:
                            if branch is None:
                                normed, gate_in = ops.modulated_rms_norm(h, eps=eps, **mod(mods, 2 * i))
                            else:
                                normed, gate_in, h = gated_residual_modulated_rms_norm(h, branch, gate, eps=eps,
                                                                                       **mod(mods, 2 * i))
                            nq = (
                                quant_for_gemm(ops, normed[0], qkv_w, **qkv_kw)
                                if quant_for_gemm is not None
                                else ops.hifloat8_quantize(normed[0], **qkv_kw)
                            )
                        o_w = layer.quantized("o_t")
                        o_kw = self._scale_kw(layer, "o_t", layer_prefix=f"action.layers.{i}.o_t")
                        if use_hf8_kvcache:
                            try:
                                k_s, v_s, kv_s_vec, s5 = kv_scales_list[slot]
                                keys_hf8, vals_hf8 = cache_hf8[slot, 0], cache_hf8[slot, 1]
                                res = ep.kvcache_norm_rope_hf8(
                                    nq, qkv_w, layer.q_norm, layer.k_norm, cos, sin,
                                    keys_hf8[0], vals_hf8[0], kv_s_vec, p, heads, kv_heads, d, m.rotary_dim, eps,
                                )
                                oq = None
                                if res is not None:
                                    q_bnsd_hf8, q_row_scales, gate_out = res
                                    oq = ep.cube_action_splitkv(
                                        q_bnsd_hf8, q_row_scales, keys_hf8, vals_hf8, k_s, v_s, gate_out,
                                        seq_len=p + rows, flash_mask=flash_mask, scale=d ** -0.5, scales_5=s5,
                                        emit_hf8=True, out_scale=o_kw.get("scale"),
                                    )
                            except RuntimeError as exc:
                                if not _is_hf8_kv_launch_error(exc):
                                    raise
                                oq = None
                            if oq is None:
                                use_hf8_kvcache = False
                        if not use_hf8_kvcache:
                            oq = run_bf16_cache_attn(slot, i, layer, nq, qkv_w, o_w, o_kw)
                        mixed = ops.hifloat8_gemm_epilogue(oq, o_w)[None]
                    else:
                        keys, vals = cache[slot, 0], cache[slot, 1]  # [1, KV, P + H, D]
                        if branch is None:
                            normed, gate_in = ops.modulated_rms_norm(h, eps=eps, **mod(mods, 2 * i))
                        else:
                            normed, gate_in, h = gated_residual_modulated_rms_norm(h, branch, gate, eps=eps,
                                                                                   **mod(mods, 2 * i))
                        packed = ops.qkv_norm_rope_kvcache(normed[0], layer.qkv, layer.q_norm, layer.k_norm, cos, sin,
                                                           keys[0], vals[0], p, heads, kv_heads, d, eps)
                        if isinstance(packed, tuple):
                            # Normalize the native head-major query to the OpSpec layout by view.
                            q_attn, gate_rows = packed
                            o = ops.gated_kvcache_attention(q_attn.transpose(1, 2), keys.transpose(1, 2),
                                                            vals.transpose(1, 2), start, p, gate_rows,
                                                            flash_mask=flash_mask, scale=d ** -0.5)
                        else:
                            o = ops.gated_kvcache_attention(packed[:, :heads * d].view(1, rows, heads, d),
                                                            keys.transpose(1, 2), vals.transpose(1, 2), start, p,
                                                            packed[None, :, heads * d:], flash_mask=flash_mask,
                                                            scale=d ** -0.5)
                        mixed = gemm_epilogue(o[0], layer.o_t.t())[None]
                    if self.quant == "hifloat8":
                        gu_w = layer.quantized("gate_up")
                        gu_kw = self._scale_kw(layer, "gate_up", layer_prefix=f"action.layers.{i}.gate_up")
                        if gu_kw.get("scale") is not None:
                            nq, gate, h = ops.hifloat8_gated_residual_modulated_rms_norm_quantize(
                                h, mixed, gate_in, eps=eps, **mod(mods, 2 * i + 1), **gu_kw
                            )
                        else:
                            normed, gate, h = gated_residual_modulated_rms_norm(h, mixed, gate_in, eps=eps,
                                                                                **mod(mods, 2 * i + 1))
                            nq = (
                                quant_for_gemm(ops, normed[0], gu_w, **gu_kw)
                                if quant_for_gemm is not None
                                else ops.hifloat8_quantize(normed[0], **gu_kw)
                            )
                    else:
                        normed, gate, h = gated_residual_modulated_rms_norm(h, mixed, gate_in, eps=eps,
                                                                            **mod(mods, 2 * i + 1))
                elif branch is None:
                    normed, gate_in = ops.modulated_rms_norm(h, eps=eps, **mod(mods, 2 * i))
                    if self.quant == "hifloat8":
                        gu_w = layer.quantized("gate_up")
                        gu_kw = self._scale_kw(layer, "gate_up", layer_prefix=f"action.layers.{i}.gate_up")
                        if gu_kw.get("scale") is not None:
                            nq, gate, h = ops.hifloat8_gated_residual_modulated_rms_norm_quantize(
                                h, normed, gate_in, eps=eps, **mod(mods, 2 * i + 1), **gu_kw
                            )
                        else:
                            normed, gate, h = gated_residual_modulated_rms_norm(h, normed, gate_in, eps=eps,
                                                                                **mod(mods, 2 * i + 1))
                            nq = (
                                quant_for_gemm(ops, normed[0], gu_w, **gu_kw)
                                if quant_for_gemm is not None
                                else ops.hifloat8_quantize(normed[0], **gu_kw)
                            )
                    else:
                        normed, gate, h = gated_residual_modulated_rms_norm(h, normed, gate_in, eps=eps,
                                                                            **mod(mods, 2 * i + 1))
                else:
                    if self.quant == "hifloat8":
                        gu_w = layer.quantized("gate_up")
                        gu_kw = self._scale_kw(layer, "gate_up", layer_prefix=f"action.layers.{i}.gate_up")
                        if gu_kw.get("scale") is not None:
                            gate, nq = ops.hifloat8_identity_layer_norms_quantize(
                                h, branch, gate, eps=eps,
                                **{**mod(mods, 2 * i, "input_modulation"),
                                   **mod(mods, 2 * i + 1, "post_modulation")},
                                **gu_kw,
                            )
                        else:
                            gate = identity_layer_norms_(h, branch, gate, eps=eps,
                                                         **{**mod(mods, 2 * i, "input_modulation"),
                                                            **mod(mods, 2 * i + 1, "post_modulation")})
                            nq = (
                                quant_for_gemm(ops, branch[0], gu_w, **gu_kw)
                                if quant_for_gemm is not None
                                else ops.hifloat8_quantize(branch[0], **gu_kw)
                            )
                    else:
                        gate = identity_layer_norms_(h, branch, gate, eps=eps,
                                                     **{**mod(mods, 2 * i, "input_modulation"),
                                                        **mod(mods, 2 * i + 1, "post_modulation")})
                        normed = branch
                if self.quant == "hifloat8":
                    gu_w = layer.quantized("gate_up")
                    down_w = layer.quantized("down_t")
                    down_kw = self._scale_kw(layer, "down_t", layer_prefix=f"action.layers.{i}.down_t")
                    hidden = (
                        glu_for_gemm(ops, nq, gu_w, down_w, **down_kw)
                        if glu_for_gemm is not None
                        else ops.hifloat8_gemm_glu_quantize(nq, gu_w, **down_kw)
                    )
                    branch = ops.hifloat8_gemm_epilogue(hidden, down_w)[None]
                else:
                    hidden = gemm_glu_epilogue(normed[0], layer.gate_up)
                    branch = gemm_epilogue(hidden, layer.down_t.t())[None]
            if self.quant == "hifloat8" and self.quantize_action_head:
                nq, _, h = ops.hifloat8_gated_residual_modulated_rms_norm_quantize(
                    h, branch, gate, eps=eps, **mod(mods, -1),
                    **self._scale_kw(self, "proj_back", layer_prefix="action.flow_head.proj_back"),
                )
                vel = ops.hifloat8_gemm_epilogue(nq, (self.proj_back_q, self.proj_back_scales)).to(torch.float32)
                vel = vel.view(z.shape)
                if dof_mask is not None:
                    vel = padding * (1.0 - dof_mask) + vel * dof_mask
                if pinned is not None:
                    pin_mask = (torch.arange(rows, device=z.device) < pinned)[None, :, None]
                    vel = torch.where(pin_mask, torch.zeros_like(vel), vel)
                z = z + self.host_steps[step] * vel
                if pinned is not None:
                    z = torch.where((torch.arange(rows, device=z.device) < pinned)[None, :, None], prefix, z)
            else:
                normed, _, h = gated_residual_modulated_rms_norm(h, branch, gate, eps=eps, **mod(mods, -1))
                z = ops.flow_velocity_euler(z, normed, self.flow_head.action_proj_back.weight, self.host_steps[step],
                                            dof_mask, padding, pinned, prefix)
        out.copy_(z)


def optimized_weight_mapping(model) -> dict[str, Source]:
    """Checkpoint key → tensor of the optimized composition, in its dtypes and orientations.

    The ViT, prompt stream and token embedding load as ``vision_prompt_weight_mapping`` gives them; the flow head as
    for the reference composition, except the readout in FP32. The action stream takes ``[N, K]`` BF16 GEMM weights
    (``[q | k | v | gate]`` concatenated), the output and down projections ``[K, N]``, the q/k norms BF16 and raw,
    and the adaptive norms' projections FP32.

    Args:
        model: The ``WallOSS10Nano`` shell built with ``numerics="optimized"``.

    Returns:
        ``{model parameter name: Source}``.
    """
    from xinfer.models.wall_oss_1_0_nano.model import flow_head_mapping

    bf16, fp32 = torch.bfloat16, torch.float32
    m = model.config.model
    lm = "model.language_model"
    one = lambda key: Source.one(key, bf16)  # noqa: E731
    t = lambda key: Source((key,), bf16, combine=lambda w: w[0].t().contiguous())  # noqa: E731
    mapping = flow_head_mapping()
    mapping["flow_head.action_proj_back.weight"] = Source.one("model.action_processor.action_proj_back.weight", fp32)
    mapping.update(vision_prompt_weight_mapping(m.vision.depth, m.layer_types, len(model.prefill_stack.layers)))
    norms = []
    for i, kind in enumerate(m.layer_types):
        source, action = f"{lm}.layers.{i}", f"action.layers.{i}"
        attn = f"{source}.self_attn"
        norms += [f"{source}.input_layernorm_action", f"{source}.post_attention_layernorm_action"]
        mapping[f"{action}.gate_up"] = one(f"{source}.mlp_action_expert.gate_up_proj.weight")
        mapping[f"{action}.down_t"] = t(f"{source}.mlp_action_expert.down_proj.weight")
        if kind == "full_attention":  # [q·gate per head | k | v] → [q | k | v | gate]
            mapping[f"{action}.qkv"] = Source(
                (f"{attn}.q_proj_action.weight", f"{attn}.k_proj_action.weight", f"{attn}.v_proj_action.weight"), bf16,
                combine=lambda w, h=m.num_attention_heads: q_k_v_gate(*w, h))
            mapping[f"{action}.o_t"] = t(f"{attn}.o_proj_action.weight")
            mapping[f"{action}.q_norm"] = one(f"{attn}.q_norm_action.weight")
            mapping[f"{action}.k_norm"] = one(f"{attn}.k_norm_action.weight")
    for j, norm in enumerate(norms + [f"{lm}.norm_action"]):
        for part in ("weight", "bias"):
            mapping[f"action.projections.{j}.{part}"] = Source.one(f"{norm}.dense.{part}", fp32)
    return mapping
