"""WALL-OSS-0.5 on the CUDA backend's kernels (``numerics="optimized"``, the default), BF16.

Each stage runs the steps of the reference composition (``numerics="reference"``, the Wall-X eager model) on
operators of ``xinfer/ops/reference/`` (each a kernel call where the CUDA backend lists a kernel, else its torch
reference). GEMM weights are ``[N, K]``; the action stage's output and down projections are stored ``[K, N]``,
which selects the small-M kernel. Differences to the reference:

- every residual add and the RMSNorm after it are one call (``add_rms_norm``), the sum rounded to BF16 as before;
  in the ViT the projection before it joins them (``gemm_add_rms_norm``), which on integrated GPUs adds the residual
  to the FP32 product (one rounding);
- the QKV projections add their bias and rotate q and k on the FP32 accumulator (one rounding); in the prefill and
  action stages the same call writes K and V to the head-major cache;
- the gated MLPs apply SiLU-mul to the FP32 accumulator (one rounding); the merger's GELU is the fc1 epilogue;
- the action stage attends to the prompt K/V and its own keys from one head-major cache, with prompt padding and
  the RTC visibility as per-column row ranges, and reads out, blends the uncommanded dimensions and steps the
  actions in one call; one request per dispatch.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn

from xinfer.models.layers.basic import ParamGroup
from xinfer.models.layers.quantization.base import Unquantized
from xinfer.models.layers.rotary import inverse_frequencies, mrope_cos_sin, vision_rotary_angles
from xinfer.models.wallx.optimized import _FormatStage
from xinfer.loader import Source
from xinfer.ops import active_ops

DTYPE = torch.bfloat16
FLOW_TIME_SCALE = 0.999

VISION_STAGE_OPS = ("gemm_epilogue", "gemm_glu_epilogue", "gemm_add_rms_norm", "qkv_rope_split", "rms_norm",
                    "varlen_attention")
PREFILL_STAGE_OPS = ("gemm_epilogue", "qkv_rope_kvcache", "mlp_add_rms_norm", "rms_norm", "add_rms_norm",
                     "causal_attention")
VISION_STAGE_OPS_MXFP8 = ("gemm_epilogue", "add_rms_norm", "varlen_attention", "mxfp8_quantize",
                          "mxfp8_rmsnorm_quantize", "mxfp8_add_rms_norm_quantize", "mxfp8_qkv_rope_epilogue",
                          "mxfp8_gemm_epilogue", "mxfp8_silu_mul_quantize")
PREFILL_STAGE_OPS_MXFP8 = ("causal_attention", "rope_full", "mxfp8_quantize", "mxfp8_rmsnorm_quantize",
                           "mxfp8_add_rms_norm_quantize", "mxfp8_gemm_epilogue", "mxfp8_gemm_glu_quantize")
QUANT_METHODS = ("mxfp8",)

OPTIMIZED_STAGE_OPS = {
    "vision": VISION_STAGE_OPS,
    "prefill": PREFILL_STAGE_OPS,
    "action": ("gemm_epilogue", "gemm_glu_epilogue", "qkv_rope_kvcache", "rope_full",
               "prefix_kvcache_attention", "rms_norm", "add_rms_norm", "flow_velocity_euler",
               "linear", "silu", "prefetch_weights", "join_prefetch"),
}


def compact_rope(inv_freq: torch.Tensor, positions: torch.Tensor, section) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 ``(cos, sin)`` ``[L, D/2]`` (or ``[B, L, D/2]`` for ``positions`` ``[3, B, L]``), rounded through BF16."""
    cos, sin = mrope_cos_sin(inv_freq, positions, torch.float32)
    tables = []
    single = positions.shape[1] == 1
    for table in (cos, sin):
        half = table.to(DTYPE).float()[..., : table.shape[-1] // 2]
        if single:
            half = half[:, 0]  # [3, L, D/2]
        parts = half.split(list(section), dim=-1)
        tables.append(torch.cat([part[i % 3] for i, part in enumerate(parts)], dim=-1).contiguous())
    return tables[0], tables[1]


class OptimizedVision(_FormatStage):
    """The Qwen2.5-VL ViT and patch merger (BF16 weights, ``[out, in]`` as in the checkpoint).

    Args:
        config: ``VisionTowerConfig`` of the checkpoint.
        quant: None (BF16) or ``"mxfp8"``; ``quantize_weights`` after loading.
    """

    def __init__(self, config, quant: str | None = None):
        if quant not in (None, *QUANT_METHODS):
            raise ValueError(f"OptimizedVision: quant must be None or one of {QUANT_METHODS}, got {quant!r}")
        super().__init__(quant)
        self.config = c = config
        self.stage_ops = VISION_STAGE_OPS_MXFP8 if self.fmt == "mxfp8" else VISION_STAGE_OPS
        h, i = c.hidden_size, c.mlp_size
        self.patch = ParamGroup(weight=(h, c.in_features))
        self.blocks = nn.ModuleList(ParamGroup(norm1=(h,), qkv_weight=(3 * h, h), qkv_bias=(3 * h,),
                                               proj_weight=(h, h), proj_bias=(h,), norm2=(h,),
                                               gate_up_weight=(2 * i, h), gate_up_bias=(2 * i,),
                                               down_weight=(h, i), down_bias=(h,))
                                    for _ in range(c.depth))
        self.merge_width = width = h * c.spatial_merge_size ** 2
        self.merger = ParamGroup(norm=(h,), fc1_weight=(width, width), fc1_bias=(width,),
                                 fc2_weight=(c.out_hidden_size, width), fc2_bias=(c.out_hidden_size,))
        half = c.head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (c.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float) / half)),
                             persistent=False)

    def forward(self, pixel_values, layout):
        """Image token embeddings (see ``VisionTower.forward``; the same layout and output order).

        Args:
            pixel_values: ``[N, in_features]`` FP32 patch rows.
            layout: ``vision_layout`` of the images.

        Returns:
            ``[N / merge², out_hidden_size]`` BF16.
        """
        c, ops = self.config, self.ops
        unit, eps, heads, d = c.spatial_merge_size ** 2, c.eps, c.num_heads, c.head_dim
        x = ops.gemm_epilogue(pixel_values.to(DTYPE), self.patch.weight)
        n = x.shape[0]
        window_index = layout["window_index"]
        angles = vision_rotary_angles(self.inv_freq, layout["positions"])
        x = x.reshape(n // unit, unit, -1)[window_index].reshape(n, -1)
        angles = angles.reshape(n // unit, unit, -1)[window_index].reshape(n, -1)
        cos, sin = angles.cos(), angles.sin()
        if self.fmt is None:
            normed = ops.rms_norm(x, self.blocks[0].norm1, eps)
            for i, block in enumerate(self.blocks):
                cu_seqlens = layout["cu_full"] if i in c.fullatt_block_indexes else layout["cu_window"]
                q, k, v = ops.qkv_rope_split(normed, block.qkv_weight, block.qkv_bias, cos, sin, heads, d,
                                             qk_order="any")
                o = ops.varlen_attention(q, k, v, cu_seqlens).reshape(n, -1)
                x, normed = ops.gemm_add_rms_norm(o, block.proj_weight, x, block.norm2, eps, bias=block.proj_bias)
                hidden = ops.gemm_glu_epilogue(normed, block.gate_up_weight, bias=block.gate_up_bias)
                following = self.blocks[i + 1].norm1 if i + 1 < len(self.blocks) else self.merger.norm
                x, normed = ops.gemm_add_rms_norm(hidden, block.down_weight, x, following, eps, bias=block.down_bias)
            merged = ops.gemm_epilogue(normed.reshape(-1, self.merge_width), self.merger.fc1_weight,
                                       self.merger.fc1_bias, activation="gelu")
            return ops.gemm_epilogue(merged, self.merger.fc2_weight, self.merger.fc2_bias)[layout["reverse_index"]]
        scope = getattr(ops.mxfp8_quantize, "unswizzled_scope", nullcontext)
        with scope():
            normed = ops.mxfp8_rmsnorm_quantize(x, self.blocks[0].norm1, eps)
            for i, block in enumerate(self.blocks):
                cu_seqlens = layout["cu_full"] if i in c.fullatt_block_indexes else layout["cu_window"]
                qkv = ops.mxfp8_qkv_rope_epilogue(normed, block.quantized("qkv_weight"), block.qkv_bias,
                                                  cos, sin, heads, d)
                q, k, v = qkv.view(n, 3, heads, d).unbind(1)
                o = ops.varlen_attention(q, k, v, cu_seqlens).reshape(n, -1)
                o_proj = ops.mxfp8_gemm_epilogue(ops.mxfp8_quantize(o), block.quantized("proj_weight"), block.proj_bias)
                x, normed = ops.mxfp8_add_rms_norm_quantize(o_proj, x, block.norm2, eps)
                gu = ops.mxfp8_gemm_epilogue(normed, block.quantized("gate_up_weight"), block.gate_up_bias)
                hidden = ops.mxfp8_silu_mul_quantize(gu)
                down_proj = ops.mxfp8_gemm_epilogue(hidden, block.quantized("down_weight"), block.down_bias)
                if i + 1 < len(self.blocks):
                    x, normed = ops.mxfp8_add_rms_norm_quantize(down_proj, x, self.blocks[i + 1].norm1, eps)
                else:
                    _, normed = ops.add_rms_norm(down_proj, x, self.merger.norm, eps)
            merged = self._gemm(normed.reshape(-1, self.merge_width), self.merger, "fc1_weight",
                                self.merger.fc1_bias, activation="gelu", out_quant=True)
            return self._gemm(merged, self.merger, "fc2_weight", self.merger.fc2_bias)[layout["reverse_index"]]

    def quantize_weights(self) -> None:
        """After loading: convert the blocks' and merger's GEMM weights to the stage's format."""
        for block in self.blocks:
            block.quantize(self.quant, self.ops, "qkv_weight", "proj_weight", "gate_up_weight", "down_weight")
        self.merger.quantize(self.quant, self.ops, "fc1_weight", "fc2_weight")


def _layer_params(hidden, intermediate, qkv_rows, q_width, down_t=False):
    """Parameters of one decoder layer; action output/down weights are physically ``[K, N]``."""
    shapes = dict(input_norm=(hidden,), qkv=(qkv_rows, hidden), qkv_bias=(qkv_rows,), post_norm=(hidden,),
                  gate_up=(2 * intermediate, hidden))
    if down_t:
        shapes.update(o_t=(q_width, hidden), down_t=(intermediate, hidden))
    else:
        shapes.update(o=(hidden, q_width), down=(hidden, intermediate))
    return ParamGroup(**shapes)


class OptimizedPrefill(_FormatStage):
    """Expert 0 over the prompt: every layer's post-RoPE K and V.

    Args:
        config: ``WallOSS05Config`` of the checkpoint.
        quant: None (BF16) or ``"mxfp8"``; ``quantize_weights`` after loading.
    """

    def __init__(self, config, quant: str | None = None):
        if quant not in (None, *QUANT_METHODS):
            raise ValueError(f"OptimizedPrefill: quant must be None or one of {QUANT_METHODS}, got {quant!r}")
        super().__init__(quant)
        self.config = c = config
        self.stage_ops = PREFILL_STAGE_OPS_MXFP8 if self.fmt == "mxfp8" else PREFILL_STAGE_OPS
        expert = c.experts[0]
        q_width = c.num_attention_heads * c.head_dim
        rows = q_width + 2 * c.num_key_value_heads * c.head_dim
        self.layers = nn.ModuleList(_layer_params(expert.hidden_size, expert.intermediate_size, rows, q_width)
                                    for _ in range(c.num_hidden_layers))

    def forward(self, h, cos, sin, prompt_kv):
        """Run expert 0 and write ``prompt_kv`` ``[layers, 2, 1, kv_heads, P, head_dim]``.

        Args:
            h: ``[1, P, hidden]`` BF16 prompt embeddings.
            cos: FP32 ``[P, head_dim / 2]`` compact cosines (``compact_rope``).
            sin: FP32 ``[P, head_dim / 2]``.
            prompt_kv: The output.
        """
        c, ops = self.config, self.ops
        heads, kv_heads, d, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        p = h.shape[1]
        last = len(self.layers) - 1
        if self.fmt is not None:
            scope = getattr(ops.mxfp8_quantize, "unswizzled_scope", nullcontext)
            with scope():
                normed = ops.mxfp8_rmsnorm_quantize(h.view(p, -1), self.layers[0].input_norm, eps)
                cos_r, sin_r = cos[None], sin[None]
                for i, layer in enumerate(self.layers):
                    keys, values = prompt_kv[i, 0, 0], prompt_kv[i, 1, 0]  # [KV, P, D]
                    qkv = self._gemm(normed, layer, "qkv", layer.qkv_bias)
                    q, k, v = qkv.split((heads * d, kv_heads * d, kv_heads * d), dim=-1)
                    q, k = ops.rope_full(q.view(1, p, heads, d), k.view(1, p, kv_heads, d), cos_r, sin_r, d)
                    keys.copy_(k[0].transpose(0, 1))
                    values.copy_(v.view(p, kv_heads, d).transpose(0, 1))
                    if i == last:
                        return
                    o = ops.causal_attention(q, k, v.view(1, p, kv_heads, d))
                    o_proj = self._gemm(o.reshape(p, -1), layer, "o")
                    h, normed = ops.mxfp8_add_rms_norm_quantize(o_proj.view(1, p, -1), h, layer.post_norm, eps)
                    hidden = ops.mxfp8_gemm_glu_quantize(normed, layer.quantized("gate_up"))
                    down_proj = self._gemm(hidden, layer, "down")
                    h, normed = ops.mxfp8_add_rms_norm_quantize(down_proj.view(1, p, -1), h,
                                                                self.layers[i + 1].input_norm, eps)
            return
        normed = ops.rms_norm(h, self.layers[0].input_norm, eps)
        for i, layer in enumerate(self.layers):
            keys, values = prompt_kv[i, 0, 0], prompt_kv[i, 1, 0]  # [KV, P, D]
            q = ops.qkv_rope_kvcache(normed.view(p, -1), layer.qkv, layer.qkv_bias, cos, sin,
                                     keys, values, 0, heads, kv_heads, d)
            if i == last:
                return
            o = ops.causal_attention(q.view(1, p, heads, d), keys.transpose(0, 1)[None], values.transpose(0, 1)[None])
            h, normed = ops.add_rms_norm(ops.gemm_epilogue(o.reshape(p, -1), layer.o).view(1, p, -1), h,
                                         layer.post_norm, eps)
            h, normed = ops.mlp_add_rms_norm(normed.view(p, -1), layer.gate_up, layer.down, h,
                                             self.layers[i + 1].input_norm, eps)

    def quantize_weights(self) -> None:
        """After loading: convert every GEMM weight in the prefill layers to the stage's format."""
        for layer in self.layers:
            layer.quantize(self.quant, self.ops, "qkv", "o", "gate_up", "down")


class OptimizedAction(nn.Module):
    """Expert 1 over the ``H`` action tokens and the model's FP32 ``ActionHead``; one request per dispatch.

    Args:
        config: ``WallOSS05Config`` of the checkpoint.
        action_head: The model's ``ActionHead``.
    """

    def __init__(self, config, action_head):
        super().__init__()
        self.config = c = config
        expert = c.experts[1]
        q_width = c.num_attention_heads * c.head_dim
        rows = q_width + 2 * c.num_key_value_heads * c.head_dim
        self.layers = nn.ModuleList(_layer_params(expert.hidden_size, expert.intermediate_size, rows, q_width, True)
                                    for _ in range(c.num_hidden_layers))
        self.final_norm = nn.Parameter(torch.empty(expert.hidden_size, device="meta"), requires_grad=False)
        self.action_head = action_head
        self.register_buffer("inv_freq", inverse_frequencies(c.head_dim, c.rope_theta), persistent=False)
        self.ops = active_ops()
        self._steps: dict[int, list[float]] = {}

    def step_sizes(self, steps: int, device) -> list[float]:
        """``t[k + 1] − t[k]`` of the FP32 flow times ``linspace(0, 1, steps + 1) · 0.999`` on ``device``."""
        if steps not in self._steps:
            times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32) * FLOW_TIME_SCALE
            self._steps[steps] = (times[1:] - times[:-1]).tolist()
        return self._steps[steps]

    def _folded_embed_plan(self, steps: int, device):
        """Fold bias-free FP32 ``ActionHead`` ``w1`` + ``w2`` into per-step constants in FP64.

        Cross-platform (CUDA & Ascend): ``ActionHead.embed`` computes
        ``w3(silu(w2([w1([x, dof]), time_embedding(tau)])))`` with no nonlinearity between ``w1`` and ``w2``.
        Splitting ``w2 = [W2a | W2b]`` and ``w1 = [W1_x | W1_dof]`` folds ``W12 = W2a @ W1`` and
        ``T_step = time_embedding(t_step) @ W2b.T`` once in FP64 on CPU (then casts to FP32 on ``device``),
        eliminating both ``torch.cat`` launches, ``torch.linspace`` schedule construction, and the
        ``[H, 2048] x [2048, 1024]`` ``w2`` GEMM on every Euler step while staying within ~1e-6 FP32
        (~99.93% bit-exact after the BF16 entry cast). Returns ``None`` if ``w1``/``w2`` are biased,
        non-FP32, or quantized.
        """
        ah = self.action_head
        w1, w2 = ah.w1, ah.w2
        q1, q2 = getattr(w1, "quant", None), getattr(w2, "quant", None)
        if (w1.bias is not None or w2.bias is not None
                or w1.weight.dtype != torch.float32 or w2.weight.dtype != torch.float32
                or (q1 is not None and not isinstance(q1, Unquantized))
                or (q2 is not None and not isinstance(q2, Unquantized))):
            return None
        w1_w, w2_w = w1.weight, w2.weight
        w1_ver = None if w1_w.is_inference() else w1_w._version
        w2_ver = None if w2_w.is_inference() else w2_w._version
        sig = (id(w1_w), id(w2_w), w1_w.data_ptr(), w2_w.data_ptr(), w1_ver, w2_ver)
        if getattr(self, "_embed_sig", None) != sig:
            self._embed_cache = {}
            self._embed_weights = (w1_w, w2_w)
            self._embed_sig = sig
        key = (steps, device)
        plan = self._embed_cache.get(key)
        if plan is None:
            hidden = ah.hidden
            d_act = w1_w.shape[1] // 2
            with torch.no_grad():
                # Fold in FP64 on CPU so accumulation error stays ~1e-6 and NPU never runs FP64 matmul.
                w1_64 = w1_w.detach().to(device="cpu", dtype=torch.float64)
                w2_64 = w2_w.detach().to(device="cpu", dtype=torch.float64)
                w2_a, w2_b = w2_64[:, :hidden], w2_64[:, hidden:]
                w12_64 = w2_a @ w1_64
                w12_x = w12_64[:, :d_act].to(device=device, dtype=torch.float32).contiguous()
                w12_dof = w12_64[:, d_act:].to(device=device, dtype=torch.float32).contiguous()
                dof_ones_64 = w12_64[:, d_act:].sum(dim=-1)
                times_cpu = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32) * FLOW_TIME_SCALE
                te_sched_64 = ah.time_embedding(times_cpu[:-1]).to(torch.float64)
                te_one_64 = ah.time_embedding(torch.ones_like(times_cpu[:1])).to(torch.float64)
                t_sched_64 = te_sched_64 @ w2_b.t()
                t_one_64 = te_one_64 @ w2_b.t()
                t_sched = t_sched_64.to(device=device, dtype=torch.float32).contiguous()
                t_one = t_one_64.reshape(1, 1, hidden).to(device=device, dtype=torch.float32).contiguous()
                t_sched_all1 = (t_sched_64 + dof_ones_64[None, :]).to(device=device, dtype=torch.float32).contiguous()
                t_one_all1 = (t_one_64 + dof_ones_64[None, :]).reshape(1, 1, hidden).to(
                    device=device, dtype=torch.float32).contiguous()
            plan = (w12_x, w12_dof, t_sched, t_one, t_sched_all1, t_one_all1)
            self._embed_cache[key] = plan
        return plan

    def forward(self, x_in, prompt_kv, out):
        """Euler flow over the action tokens (inputs and semantics as ``WallOSS05.denoise``).

        Args:
            x_in: The stage inputs.
            prompt_kv: ``[layers, 2, B, kv_heads, P, head_dim]`` BF16.
            out: ``[B, H, D]`` FP32 normalized actions.
        """
        _ = "prompt_kv_lengths" in x_in
        b = int(prompt_kv.shape[2])
        if b > 1:
            self._forward_batched(x_in, prompt_kv, out)
            return
        c, ops = self.config, self.ops
        heads, kv_heads, d, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        horizon, device = c.action_horizon, prompt_kv.device
        p = prompt_kv.shape[-2]
        steps = int(x_in["num_steps"])
        dts = self.step_sizes(steps, device)
        rows = torch.arange(horizon, device=device)
        rtc = "rtc_actions" in x_in
        delay = x_in["inference_delay"].reshape(1) if rtc else torch.zeros(1, dtype=torch.int64, device=device)
        pinned = (rows < delay)[None]  # [1, H]
        positions = x_in["action_position_base"].reshape(1, 1) + rows[None]
        if rtc:
            shifted = (rows >= delay) & (delay > 0) & (delay < horizon)
            positions = positions + shifted.to(positions.dtype)[None] * c.rtc_rope_gap
        cos, sin = compact_rope(self.inv_freq, positions[None].expand(3, 1, horizon), c.mrope_section)
        valid = x_in["prompt_valid"].reshape(1) if "prompt_valid" in x_in else torch.full((1,), p, device=device)
        columns = torch.arange(p + horizon, device=device)
        lts = torch.where((columns < valid) | (columns >= p), horizon, 0)
        ute = torch.where(columns >= p + delay, delay, 0)
        flash_mask = torch.stack((lts, ute), dim=-1).to(torch.int32)[None, None].contiguous()
        cache = torch.empty((*prompt_kv.shape[:-2], p + horizon, d), dtype=prompt_kv.dtype, device=device)
        cache[..., :p, :].copy_(prompt_kv)
        # Writes and attention reads share the same per-layer cache across all Euler steps.
        cache_views = []
        for i in range(len(self.layers)):
            keys, values = cache[i, 0], cache[i, 1]
            cache_views.append((keys[0], values[0], keys.transpose(1, 2), values.transpose(1, 2)))
        start = torch.full((1,), p, dtype=torch.int32, device=device)
        x = x_in["noise"].to(torch.float32)
        prefix = None
        if rtc:
            prefix = x_in["rtc_actions"].to(torch.float32)[:, :horizon]
            if prefix.shape[1] < horizon:  # repeat the last pinned row
                prefix = torch.cat([prefix, prefix[:, -1:].expand(-1, horizon - prefix.shape[1], -1)], dim=1)
            x = torch.where(pinned[..., None], prefix, x)
        dof_all = bool(x_in["dof_mask_all"])
        dof_mask = padding = None
        if not dof_all:
            dof = x_in["dof_mask"].to(torch.float32)
            dof_mask, padding = dof, x_in["padding_action"].to(torch.float32) - x
        pinned_rows = delay.to(torch.int32) if rtc else None
        last = len(self.layers) - 1
        # Optional backend scope (Ascend-only): memoizes request-invariant attention metadata (such as the
        # dense ACLNN FIA drop mask when split-KV does not apply) across all layers and Euler steps in one
        # forward pass. Backends that consume flash_mask directly (CUDA and CPU reference) resolve to
        # nullcontext with zero overhead.
        scope = getattr(ops.prefix_kvcache_attention, "action_scope", nullcontext)
        ah = self.action_head
        plan = self._folded_embed_plan(steps, device)
        if plan is not None:
            w12_x, w12_dof, t_sched, t_one, t_sched_all1, t_one_all1 = plan
            if not rtc and dof_all:
                step_biases = dof_proj = None
            elif dof_all:
                dof_proj = None
                step_biases = torch.where(pinned[None, ..., None], t_one_all1[None], t_sched_all1[:, None, None, :])
            else:
                dof_proj = ops.linear(dof, w12_dof)
                step_biases = (
                    torch.where(pinned[None, ..., None], t_one[None], t_sched[:, None, None, :]).add_(dof_proj[None])
                    if rtc else None
                )
        else:
            times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32) * FLOW_TIME_SCALE
            if dof_all:
                dof = x_in["dof_mask"].to(torch.float32)
        prefetch_weights, qkv_rope_kvcache = ops.prefetch_weights, ops.qkv_rope_kvcache
        gemm_epilogue, gemm_glu_epilogue = ops.gemm_epilogue, ops.gemm_glu_epilogue
        add_rms_norm = ops.add_rms_norm
        with scope():
            for step in range(steps):
                if plan is not None:
                    if step_biases is not None:
                        jf = ops.linear(x, w12_x).add_(step_biases[step])
                    elif dof_proj is not None:
                        jf = ops.linear(x, w12_x, t_sched[step]).add_(dof_proj)
                    else:
                        jf = ops.linear(x, w12_x, t_sched_all1[step])
                    h = ah.w3(ah._silu(jf)).to(DTYPE)
                else:
                    tau = torch.where(pinned, torch.ones_like(times[step]), times[step])
                    h = ah.embed(x, tau, dof).to(DTYPE)
                normed = ops.rms_norm(h, self.layers[0].input_norm, eps)
                for i, layer in enumerate(self.layers):
                    # this layer's later weights and the next layer's QKV, read while the QKV and attention run
                    following_qkv = self.layers[(i + 1) % len(self.layers)].qkv
                    prefetch_weights((layer.o_t, layer.gate_up, layer.down_t, following_qkv))
                    keys, values, k_arg, v_arg = cache_views[i]
                    q = qkv_rope_kvcache(normed[0], layer.qkv, layer.qkv_bias, cos, sin,
                                         keys, values, p, heads, kv_heads, d)
                    o = ops.prefix_kvcache_attention(q.view(1, horizon, heads, d), k_arg, v_arg, start, p,
                                                     flash_mask=flash_mask)
                    h, normed = add_rms_norm(gemm_epilogue(o[0], layer.o_t.t())[None], h, layer.post_norm, eps)
                    hidden = gemm_glu_epilogue(normed[0], layer.gate_up)
                    following = self.final_norm if i == last else self.layers[i + 1].input_norm
                    h, normed = add_rms_norm(gemm_epilogue(hidden, layer.down_t.t())[None], h, following, eps)
                x = ops.flow_velocity_euler(x, normed, self.action_head.proj_back.weight, dts[step], dof_mask, padding,
                                            pinned_rows, prefix)
            ops.join_prefetch()
        out.copy_(x)

    def _forward_batched(self, x_in, prompt_kv, out):
        """Cross-platform (CUDA & Ascend) batched Euler flow (B >= 2) over standard 2-D/BSND ops."""
        c, ops = self.config, self.ops
        heads, kv_heads, d, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        q_width, kv_width = heads * d, kv_heads * d
        b, horizon, device = int(prompt_kv.shape[2]), c.action_horizon, prompt_kv.device
        p = prompt_kv.shape[-2]
        steps = int(x_in["num_steps"])
        dts = self.step_sizes(steps, device)
        rows = torch.arange(horizon, device=device)
        rtc = "rtc_actions" in x_in
        delay = x_in["inference_delay"].reshape(b) if rtc else torch.zeros(b, dtype=torch.int64, device=device)
        pinned = rows[None] < delay[:, None]  # [B, H]
        positions = x_in["action_position_base"].reshape(b, 1) + rows[None]
        if rtc:
            shifted = (rows[None] >= delay[:, None]) & (delay[:, None] > 0) & (delay[:, None] < horizon)
            positions = positions + shifted.to(positions.dtype) * c.rtc_rope_gap
        cos, sin = compact_rope(self.inv_freq, positions[None].expand(3, b, horizon), c.mrope_section)
        pad_left = (
            p - x_in["prompt_kv_lengths"].reshape(b).to(torch.int64)
            if "prompt_kv_lengths" in x_in else torch.zeros(b, dtype=torch.int64, device=device)
        )
        valid = x_in["prompt_valid"].reshape(b).to(torch.int64) if "prompt_valid" in x_in else (p - pad_left)
        columns = torch.arange(p + horizon, device=device)[None]
        in_prompt = (columns >= pad_left[:, None]) & (columns < pad_left[:, None] + valid[:, None])
        lts = torch.where(in_prompt | (columns >= p), horizon, 0)
        ute = torch.where(columns >= p + delay[:, None], delay[:, None], 0)
        flash_mask = torch.stack((lts, ute), dim=-1).to(torch.int32)[:, None].contiguous()
        cache = torch.empty((*prompt_kv.shape[:-2], p + horizon, d), dtype=prompt_kv.dtype, device=device)
        cache[..., :p, :].copy_(prompt_kv)
        start = torch.full((b,), p, dtype=torch.int32, device=device)
        x = x_in["noise"].to(torch.float32)
        prefix = None
        if rtc:
            prefix = x_in["rtc_actions"].to(torch.float32)[:, :horizon]
            if prefix.shape[1] < horizon:
                prefix = torch.cat([prefix, prefix[:, -1:].expand(-1, horizon - prefix.shape[1], -1)], dim=1)
            x = torch.where(pinned[..., None], prefix, x)
        dof_all = bool(x_in["dof_mask_all"])
        dof_mask = padding = None
        if not dof_all:
            dof = x_in["dof_mask"].to(torch.float32)
            dof_mask, padding = dof, x_in["padding_action"].to(torch.float32) - x
        pinned_rows = delay.to(torch.int32) if rtc else None
        last = len(self.layers) - 1
        scope = getattr(ops.prefix_kvcache_attention, "action_scope", nullcontext)
        ah = self.action_head
        plan = self._folded_embed_plan(steps, device)
        if plan is not None:
            w12_x, w12_dof, t_sched, t_one, t_sched_all1, t_one_all1 = plan
            if not rtc and dof_all:
                step_biases = dof_proj = None
            elif dof_all:
                dof_proj = None
                step_biases = torch.where(pinned[None, ..., None], t_one_all1[None], t_sched_all1[:, None, None, :])
            else:
                dof_proj = ops.linear(dof, w12_dof)
                step_biases = (
                    torch.where(pinned[None, ..., None], t_one[None], t_sched[:, None, None, :]).add_(dof_proj[None])
                    if rtc else None
                )
        else:
            times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32) * FLOW_TIME_SCALE
            if dof_all:
                dof = x_in["dof_mask"].to(torch.float32)
        with scope():
            for step in range(steps):
                if plan is not None:
                    if step_biases is not None:
                        jf = ops.linear(x, w12_x).add_(step_biases[step])
                    elif dof_proj is not None:
                        jf = ops.linear(x, w12_x, t_sched[step]).add_(dof_proj)
                    else:
                        jf = ops.linear(x, w12_x, t_sched_all1[step])
                    h = ah.w3(ah._silu(jf)).to(DTYPE)
                else:
                    tau = torch.where(pinned, torch.ones_like(times[step]), times[step])
                    h = ah.embed(x, tau, dof).to(DTYPE)
                normed = ops.rms_norm(h, self.layers[0].input_norm, eps)
                for i, layer in enumerate(self.layers):
                    following_qkv = self.layers[(i + 1) % len(self.layers)].qkv
                    ops.prefetch_weights((layer.o_t, layer.gate_up, layer.down_t, following_qkv))
                    keys, values = cache[i, 0], cache[i, 1]
                    qkv = ops.gemm_epilogue(normed.view(b * horizon, -1), layer.qkv, layer.qkv_bias)
                    q_raw, k_raw, v_raw = qkv.split((q_width, kv_width, kv_width), dim=-1)
                    q, k = ops.rope_full(
                        q_raw.contiguous().view(b, horizon, heads, d),
                        k_raw.contiguous().view(b, horizon, kv_heads, d),
                        cos, sin, d,
                    )
                    v = v_raw.view(b, horizon, kv_heads, d)
                    keys[:, :, p : p + horizon, :].copy_(k.transpose(1, 2))
                    values[:, :, p : p + horizon, :].copy_(v.transpose(1, 2))
                    o = ops.prefix_kvcache_attention(
                        q, keys.transpose(1, 2), values.transpose(1, 2), start, p, flash_mask=flash_mask
                    )
                    h, normed = ops.add_rms_norm(
                        ops.gemm_epilogue(o.reshape(b * horizon, -1), layer.o_t.t()).view(b, horizon, -1),
                        h, layer.post_norm, eps,
                    )
                    hidden = ops.gemm_glu_epilogue(normed.view(b * horizon, -1), layer.gate_up)
                    following = self.final_norm if i == last else self.layers[i + 1].input_norm
                    h, normed = ops.add_rms_norm(
                        ops.gemm_epilogue(hidden, layer.down_t.t()).view(b, horizon, -1),
                        h, following, eps,
                    )
                x = ops.flow_velocity_euler(
                    x, normed, self.action_head.proj_back.weight, dts[step], dof_mask, padding,
                    pinned_rows, prefix,
                )
            ops.join_prefetch()
        out.copy_(x)


def optimized_weight_mapping(model) -> dict[str, Source]:
    """Checkpoint key → tensor of the optimized composition, in its dtypes and orientations.

    The ViT, the token embedding and the action head load as for the reference composition (BF16; the action head
    FP32), the language-model RMSNorm weights FP32. The action output/down weights are physically ``[K, N]``;
    a backend that needs row-major ``[N, K]`` derives its representation once during eager warmup.

    Args:
        model: The ``WallOSS05`` shell built with ``numerics="optimized"``.

    Returns:
        ``{model parameter name: Source}``.
    """
    bf16, fp32 = torch.bfloat16, torch.float32
    one = lambda key: Source.one(key, bf16)  # noqa: E731
    t = lambda key: Source((key,), bf16, combine=lambda w: w[0].t().contiguous())  # noqa: E731
    vision = model.vision.config
    mapping = {
        "vision.patch.weight": Source(("visual.patch_embed.proj.weight",), bf16,
                                      combine=lambda w: w[0].reshape(vision.hidden_size, -1)),
        "vision.merger.norm": one("visual.merger.ln_q.weight"),
        "vision.merger.fc1_weight": one("visual.merger.mlp.0.weight"),
        "vision.merger.fc1_bias": one("visual.merger.mlp.0.bias"),
        "vision.merger.fc2_weight": one("visual.merger.mlp.2.weight"),
        "vision.merger.fc2_bias": one("visual.merger.mlp.2.bias"),
        "embed_tokens": one("model.embed_tokens.weight"),
        "action.final_norm": Source.one("model.norms.1.weight", fp32),
    }
    for name in ("w1", "w2", "w3"):
        mapping[f"action_head.{name}.weight"] = Source.one(f"action_preprocessor.{name}.weight", fp32)
    mapping["action_head.proj_back.weight"] = Source.one("action_preprocessor.action_proj_back.weight", fp32)
    for i in range(vision.depth):
        source, target = f"visual.blocks.{i}", f"vision.blocks.{i}"
        mapping[f"{target}.norm1"] = one(f"{source}.norm1.weight")
        mapping[f"{target}.norm2"] = one(f"{source}.norm2.weight")
        for name, key in (("qkv", "attn.qkv"), ("proj", "attn.proj"), ("gate_up", "mlp.gate_up_proj"),
                          ("down", "mlp.down_proj")):
            mapping[f"{target}.{name}_weight"] = one(f"{source}.{key}.weight")
            mapping[f"{target}.{name}_bias"] = one(f"{source}.{key}.bias")
    for i in range(model.config.num_hidden_layers):
        source = f"model.layers.{i}"
        for expert, stack in ((0, "prefill_stack"), (1, "action")):
            target = f"{stack}.layers.{i}"
            mapping[f"{target}.input_norm"] = Source.one(f"{source}.input_layernorms.{expert}.weight", fp32)
            mapping[f"{target}.post_norm"] = Source.one(f"{source}.post_attention_layernorms.{expert}.weight", fp32)
            mapping[f"{target}.qkv"] = one(f"{source}.self_attn.qkv_proj_experts.{expert}.weight")
            mapping[f"{target}.qkv_bias"] = one(f"{source}.self_attn.qkv_proj_experts.{expert}.bias")
            mapping[f"{target}.gate_up"] = one(f"{source}.moe.experts.{expert}.gate_up_proj.weight")
            o = f"{source}.self_attn.o_proj_experts.{expert}.weight"
            down = f"{source}.moe.experts.{expert}.down_proj.weight"
            if expert == 0:
                mapping[f"{target}.o"], mapping[f"{target}.down"] = one(o), one(down)
            else:
                mapping[f"{target}.o_t"], mapping[f"{target}.down_t"] = t(o), t(down)
    return mapping
