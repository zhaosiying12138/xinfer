"""The ViT and prompt stream of the Wall-X Qwen3.5 models on the CUDA backend's kernels (``numerics="optimized"``).

The WALL-OSS-1.0-Nano stages use one operator per fusion from ``xinfer/ops/reference/``.
The backend selects the kernel for each shape. GEMM weights are ``[N, K]``. Differences to the
reference composition (``numerics="reference"``, the wall-x model under autocast):

- ViT: every weight in BF16, including the position table, which one kernel interpolates; the patch embedding is a
  GEMM; the LayerNorms run ``layer_norm_cast``; QKV, bias and RoPE are one GEMM with the rotation on the FP32
  accumulator; the bias and residual add of the projection and fc2, the GELUs of fc1 and the merger are GEMM
  epilogues; attention runs ``segment_attention``;
- prompt stream: the DeltaNet input projections ``[qkv | z | b | a]`` are one GEMM that zeroes the padding rows (the
  padding follows every real token, so real tokens do not see it); the DeltaNet mixer from the convolution to the
  gated norm is one call (``gated_delta_net``); ``[Q·gate | K | V]`` is one GEMM, the q/k norms and split one
  kernel and RoPE another; attention and its output gate are one call; the MLP's SiLU-mul is the gate/up GEMM's
  epilogue; the MLP's down projection stays torch's GEMM (the backend lists no kernel for it, and its cuBLASLt
  fallback with a fixed workspace is slower there).
"""

from __future__ import annotations

import torch
from torch import nn

from xinfer.models.layers.basic import ParamGroup, _meta_param
from xinfer.models.layers.quantization.hifp8 import is_hifp8_method
from xinfer.loader import Source
from xinfer.ops import active_ops

DTYPE = torch.bfloat16


VISION_STAGE_OPS = ("gemm_epilogue", "qkv_rope_split", "layer_norm_cast", "pos_embed_interp", "rot_pos",
                    "segment_attention")
PREFILL_STAGE_OPS = ("gemm_epilogue", "gemm_split", "gemm_glu_epilogue", "linear", "zero_centered_rms_norm",
                     "add_zero_centered_rms_norm", "qkv_norm_split", "rope_full", "gated_causal_attention",
                     "gated_delta_net")
# With MXFP8 GEMMs (``quant="mxfp8"``): the patch embedding and the merger stay BF16
VISION_STAGE_OPS_MXFP8 = ("gemm_epilogue", "layer_norm_cast", "pos_embed_interp", "rot_pos", "segment_attention",
                          "mxfp8_quantize", "mxfp8_layer_norm_quantize", "mxfp8_qkv_rope_split",
                          "mxfp8_gemm_epilogue")
PREFILL_STAGE_OPS_MXFP8 = ("qkv_norm_split", "rope_full", "gated_causal_attention", "gated_delta_net", "mxfp8_quantize",
                           "mxfp8_zero_centered_rms_norm_quantize", "mxfp8_add_zero_centered_rms_norm_quantize",
                           "mxfp8_gemm_epilogue", "mxfp8_gemm_glu_quantize")
# With NVFP4 GEMMs (``quant="nvfp4"`` or ``"nvfp4_mse"``): the patch embedding and the DeltaNet z/b/a projection stay
# BF16, the merger's GEMMs are NVFP4
VISION_STAGE_OPS_NVFP4 = ("gemm_epilogue", "layer_norm_cast", "pos_embed_interp", "rot_pos", "segment_attention",
                          "nvfp4_quantize", "nvfp4_layer_norm_quantize", "nvfp4_qkv_rope_epilogue",
                          "nvfp4_gemm_epilogue")
PREFILL_STAGE_OPS_NVFP4 = ("gemm_epilogue", "zero_centered_rms_norm", "add_zero_centered_rms_norm", "qkv_norm_split",
                           "rope_full", "gated_causal_attention", "gated_delta_net", "nvfp4_quantize",
                           "nvfp4_add_zero_centered_rms_norm_quantize", "nvfp4_gemm_epilogue",
                           "nvfp4_gemm_glu_quantize")
VISION_STAGE_OPS_HIFLOAT8 = ("gemm_epilogue", "layer_norm_cast", "pos_embed_interp", "rot_pos", "segment_attention",
                             "hifloat8_quantize", "hifloat8_layer_norm_quantize", "hifloat8_qkv_rope_epilogue",
                             "hifloat8_gemm_epilogue")
PREFILL_STAGE_OPS_HIFLOAT8 = ("qkv_norm_split", "rope_full", "gated_causal_attention", "gated_delta_net",
                              "hifloat8_quantize", "hifloat8_zero_centered_rms_norm_quantize",
                              "hifloat8_add_zero_centered_rms_norm_quantize", "hifloat8_gemm_epilogue",
                              "hifloat8_gemm_glu_quantize", "hifloat8_qkv_rope_epilogue")
QUANT_METHODS = ("mxfp8", "nvfp4", "nvfp4_mse", "hifp8")  # the GEMM formats of a stage; None: BF16


class _FormatStage(nn.Module):
    """A stage whose GEMMs run in one format: BF16 (``quant`` None), MXFP8, NVFP4, or HiFP8."""

    def __init__(self, quant: str | None, *, hf8_opts: dict | None = None):
        super().__init__()
        if quant is not None and is_hifp8_method(quant):
            quant = "hifp8"
        if quant not in (None, *QUANT_METHODS):
            raise ValueError(f"{type(self).__name__}: quant must be None or one of {QUANT_METHODS}, got {quant!r}")
        self.quant = quant
        self.fmt = (
            None if quant is None
            else "mxfp8" if quant == "mxfp8"
            else "hifloat8" if quant == "hifp8"
            else "nvfp4"
        )
        opts = dict(hf8_opts or {}) if self.fmt == "hifloat8" else {}
        self.quantize_attention = bool(opts.get("quantize_attention", False))
        self.allow_cpu = bool(opts.get("allow_cpu", False))
        self.ops = active_ops()

    def _op(self, name: str):
        """The operator ``name`` of the format: ``name`` in BF16, else ``{fmt}_{name}``."""
        return getattr(self.ops, name if self.fmt is None else f"{self.fmt}_{name}")

    def _weight(self, group: ParamGroup, name: str):
        """The weight ``name`` of ``group`` in the format (BF16, or quantized form)."""
        return getattr(group, name) if self.fmt is None else group.quantized(name)

    def _scale_kw(self, group: ParamGroup, name: str, *, key: str = "scale") -> dict:
        if self.fmt != "hifloat8":
            return {}
        pt_key = "out_per_tensor" if key == "out_scale" else "per_tensor"
        base = name[:-7] if name.endswith("_weight") else name
        candidates = [f"{name}_act_scale", f"{base}_act_scale"]
        if base == "qkv_z":
            candidates.append("qkv_zba_act_scale")
        elif base == "qkv_zba":
            candidates.append("qkv_z_act_scale")
        scale = None
        for attr in candidates:
            scale = getattr(group, attr, None)
            if scale is not None:
                break
        if scale is None:
            if name == "qkv_z" and hasattr(group, "ba"):
                return {pt_key: True}
            raise ValueError(
                f"Per-Tensor Static HiFP8 requires calibrated '{name}_act_scale' buffers"
            )
        return {key: scale, pt_key: True}

    def _gemm(self, x, group: ParamGroup, name: str, *args, **kwargs):
        """``gemm_epilogue`` in the format with weight ``name``; a BF16 ``x`` is quantized first."""
        w = self._weight(group, name)
        if self.fmt is not None and isinstance(x, torch.Tensor):
            x = self._op("quantize")(x, **self._scale_kw(group, name))
        return self._op("gemm_epilogue")(x, w, *args, **kwargs)


class OptimizedVision(_FormatStage):
    """The ViT and patch merger (BF16 weights, ``[out, in]`` as in the checkpoint).

    Args:
        config: ``Qwen35VisionConfig`` of the checkpoint.
        quant: None (BF16), or the GEMM format of the blocks (``"mxfp8"``) or of the blocks and the merger
            (``"nvfp4"``: amax weight scales, ``"nvfp4_mse"``: MSE weight scales); ``quantize_weights`` after loading.
    """

    def __init__(self, config, quant: str | None = None, *, hf8_opts: dict | None = None):
        super().__init__(quant, hf8_opts=hf8_opts)
        self.config = c = config
        stage_ops = {
            None: VISION_STAGE_OPS,
            "mxfp8": VISION_STAGE_OPS_MXFP8,
            "nvfp4": VISION_STAGE_OPS_NVFP4,
            "hifloat8": VISION_STAGE_OPS_HIFLOAT8,
        }[self.fmt]
        self.stage_ops = stage_ops
        h, i = c.hidden_size, c.intermediate_size
        self.patch = ParamGroup(weight=(h, c.in_features), bias=(h,))
        self.pos_embed = _meta_param(c.num_position_embeddings, h)
        self.blocks = nn.ModuleList(ParamGroup(norm1_weight=(h,), norm1_bias=(h,), qkv_weight=(3 * h, h),
                                               qkv_bias=(3 * h,), proj_weight=(h, h), proj_bias=(h,),
                                               norm2_weight=(h,), norm2_bias=(h,), fc1_weight=(i, h),
                                               fc1_bias=(i,), fc2_weight=(h, i), fc2_bias=(h,))
                                    for _ in range(c.depth))
        self.merge_width = width = h * c.spatial_merge_size ** 2
        self.merger = ParamGroup(norm_weight=(h,), norm_bias=(h,), fc1_weight=(width, width), fc1_bias=(width,),
                                 fc2_weight=(c.out_hidden_size, width), fc2_bias=(c.out_hidden_size,))
        half = c.head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (c.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float) / half)),
                             persistent=False)

    def forward(self, pixel_values, grids, cu_seqlens):
        """Image token embeddings of packed patches.

        Args:
            pixel_values: ``[N, in_features]`` FP32 patch rows in merge-block order.
            grids: Host list of ``(t, h, w)`` per image.
            cu_seqlens: Host list of frame boundaries (attention stays within a frame).

        Returns:
            ``[N / merge², out_hidden_size]`` BF16.
        """
        c, ops = self.config, self.ops
        x = ops.gemm_epilogue(pixel_values.to(DTYPE), self.patch.weight, self.patch.bias)
        x = x + ops.pos_embed_interp(self.pos_embed, grids, c.spatial_merge_size)
        angles = ops.rot_pos(self.inv_freq, grids, c.spatial_merge_size)
        cos, sin = angles.cos(), angles.sin()
        hf8_add_ln = getattr(ops.hifloat8_layer_norm_quantize, "add_quant", None) if self.fmt == "hifloat8" else None
        mx_add_ln = getattr(ops.mxfp8_layer_norm_quantize, "add_quant", None) if self.fmt == "mxfp8" else None
        if callable(hf8_add_ln) and len(self.blocks) > 0:
            b0 = self.blocks[0]
            normed = ops.hifloat8_layer_norm_quantize(
                x, b0.norm1_weight, b0.norm1_bias, c.eps, **self._scale_kw(b0, "qkv_weight"),
            )
            last_idx = len(self.blocks) - 1
            for idx, block in enumerate(self.blocks):
                x, fc2_out = self._block_hf8_fused(block, x, normed, cos, sin, cu_seqlens, hf8_add_ln)
                if idx < last_idx:
                    nb = self.blocks[idx + 1]
                    x, normed = hf8_add_ln(
                        ops, fc2_out, x, nb.norm1_weight, nb.norm1_bias, c.eps,
                        **self._scale_kw(nb, "qkv_weight"),
                    )
                else:
                    x = x + fc2_out
        elif callable(mx_add_ln) and len(self.blocks) > 0:
            n, h, heads, d = x.shape[0], c.hidden_size, c.num_heads, c.head_dim
            normed = ops.mxfp8_layer_norm_quantize(
                x, self.blocks[0].norm1_weight, self.blocks[0].norm1_bias, c.eps
            )
            last_idx = len(self.blocks) - 1
            for idx, block in enumerate(self.blocks):
                q, k, v = ops.mxfp8_qkv_rope_split(
                    normed, self._weight(block, "qkv_weight"), block.qkv_bias, cos, sin, heads, d
                )
                o = ops.segment_attention(q, k, v, cu_seqlens, scale=d ** -0.5).reshape(n, h)
                proj = self._gemm(o, block, "proj_weight", block.proj_bias)
                x, normed = mx_add_ln(proj, x, block.norm2_weight, block.norm2_bias, c.eps)
                hidden = self._gemm(normed, block, "fc1_weight", block.fc1_bias, activation="gelu_tanh", out_quant=True)
                if idx < last_idx:
                    fc2 = self._gemm(hidden, block, "fc2_weight", block.fc2_bias)
                    nxt = self.blocks[idx + 1]
                    x, normed = mx_add_ln(fc2, x, nxt.norm1_weight, nxt.norm1_bias, c.eps)
                else:
                    x = self._gemm(hidden, block, "fc2_weight", block.fc2_bias, residual=x)
        else:
            for block in self.blocks:
                x = self._block(block, x, cos, sin, cu_seqlens)
        m = self.merger
        merged = ops.layer_norm_cast(x, m.norm_weight, m.norm_bias, c.eps).reshape(-1, self.merge_width)
        if self.fmt in ("nvfp4", "hifloat8"):  # the merger's GEMMs are NVFP4 / HiFP8, else BF16
            in_kw = self._scale_kw(m, "fc1_weight")
            out_kw = self._scale_kw(m, "fc2_weight", key="out_scale")
            hidden = self._op("gemm_epilogue")(
                self._op("quantize")(merged, **in_kw), m.quantized("fc1_weight"), m.fc1_bias,
                activation="gelu", out_quant=True, **out_kw,
            )
            return self._op("gemm_epilogue")(hidden, m.quantized("fc2_weight"), m.fc2_bias)
        hidden = ops.gemm_epilogue(merged, m.fc1_weight, m.fc1_bias, activation="gelu")
        return ops.gemm_epilogue(hidden, m.fc2_weight, m.fc2_bias)

    def _block(self, block, x, cos, sin, cu_seqlens):
        """One ViT block."""
        c, ops = self.config, self.ops
        n, h, heads, d = x.shape[0], c.hidden_size, c.num_heads, c.head_dim
        norm = ops.layer_norm_cast if self.fmt is None else self._op("layer_norm_quantize")
        normed = norm(x, block.norm1_weight, block.norm1_bias, c.eps, **self._scale_kw(block, "qkv_weight"))
        if self.fmt in (None, "mxfp8"):
            q, k, v = self._op("qkv_rope_split")(normed, self._weight(block, "qkv_weight"), block.qkv_bias, cos, sin,
                                                 heads, d)
        elif self.fmt == "hifloat8" and hasattr(ops.hifloat8_qkv_rope_epilogue, "split"):
            q, k, v = ops.hifloat8_qkv_rope_epilogue.split(
                normed, self._weight(block, "qkv_weight"), block.qkv_bias, cos, sin, heads, d
            )
        else:
            qkv = self._op("qkv_rope_epilogue")(normed, self._weight(block, "qkv_weight"), block.qkv_bias, cos, sin,
                                                heads, d)
            q, k, v = qkv.view(n, 3, heads, d).unbind(1)
        o = ops.segment_attention(q, k, v, cu_seqlens, scale=d ** -0.5).reshape(n, h)
        x = self._gemm(o, block, "proj_weight", block.proj_bias, residual=x)
        normed = norm(x, block.norm2_weight, block.norm2_bias, c.eps, **self._scale_kw(block, "fc1_weight"))
        out_quant = (
            {} if self.fmt is None
            else {"out_quant": True, **self._scale_kw(block, "fc2_weight", key="out_scale")}
        )
        hidden = self._gemm(normed, block, "fc1_weight", block.fc1_bias, activation="gelu_tanh", **out_quant)
        return self._gemm(hidden, block, "fc2_weight", block.fc2_bias, residual=x)

    def _block_hf8_fused(self, block, x, normed_in, cos, sin, cu_seqlens, add_ln_quant):
        c, ops = self.config, self.ops
        n, h, heads, d = x.shape[0], c.hidden_size, c.num_heads, c.head_dim
        if hasattr(ops.hifloat8_qkv_rope_epilogue, "split"):
            q, k, v = ops.hifloat8_qkv_rope_epilogue.split(
                normed_in, self._weight(block, "qkv_weight"), block.qkv_bias, cos, sin, heads, d
            )
        else:
            qkv = self._op("qkv_rope_epilogue")(
                normed_in, self._weight(block, "qkv_weight"), block.qkv_bias, cos, sin, heads, d
            )
            q, k, v = qkv.view(n, 3, heads, d).unbind(1)
        o = ops.segment_attention(q, k, v, cu_seqlens, scale=d ** -0.5).reshape(n, h)
        proj = self._gemm(o, block, "proj_weight", block.proj_bias)
        x, normed = add_ln_quant(
            ops, proj, x, block.norm2_weight, block.norm2_bias, c.eps, **self._scale_kw(block, "fc1_weight"),
        )
        hidden = self._gemm(
            normed, block, "fc1_weight", block.fc1_bias, activation="gelu_tanh",
            out_quant=True, **self._scale_kw(block, "fc2_weight", key="out_scale"),
        )
        return x, self._gemm(hidden, block, "fc2_weight", block.fc2_bias)

    def quantize_weights(self) -> None:
        """After loading: the blocks' GEMM weights to the stage's format, and in NVFP4 / HiFP8 the merger's too."""
        kw = dict(allow_cpu=self.allow_cpu) if self.fmt == "hifloat8" else {}
        for block in self.blocks:
            block.quantize(self.quant, self.ops, "qkv_weight", "proj_weight", "fc1_weight", "fc2_weight", **kw)
        if self.fmt in ("nvfp4", "hifloat8"):
            self.merger.quantize(self.quant, self.ops, "fc1_weight", "fc2_weight", **kw)


class OptimizedPrefill(_FormatStage):
    """The prompt stream up to the last full-attention layer's K/V (``[N, K]`` GEMM weights).

    Args:
        config: The checkpoint's text configuration: ``hidden_size``, ``intermediate_size``, the attention and
            DeltaNet geometry (``num_attention_heads``, ``num_key_value_heads``, ``head_dim``, ``rotary_dim``,
            ``linear_heads``), ``layer_types``, ``full_attention_layers`` and ``rms_norm_eps``.
        quant: None (BF16), or the GEMM format (``"mxfp8"``; ``"nvfp4"``: amax weight scales, ``"nvfp4_mse"``: MSE
            weight scales, with the DeltaNet z/b/a projection BF16); ``quantize_weights`` after loading.
    """

    def __init__(self, config, quant: str | None = None, *, hf8_opts: dict | None = None):
        super().__init__(quant, hf8_opts=hf8_opts)
        self.config = c = config
        stage_ops = {
            None: PREFILL_STAGE_OPS,
            "mxfp8": PREFILL_STAGE_OPS_MXFP8,
            "nvfp4": PREFILL_STAGE_OPS_NVFP4,
            "hifloat8": PREFILL_STAGE_OPS_HIFLOAT8,
        }[self.fmt]
        if self.fmt == "hifloat8":
            if self.quantize_attention:
                stage_ops = tuple(
                    "hifloat8_gated_causal_attention" if op == "gated_causal_attention" else op for op in stage_ops
                )
            stage_ops = stage_ops + ("gemm_epilogue",)
        self.stage_ops = stage_ops
        hk, hv, dk, dv, kernel = c.linear_heads
        d, heads, kv = c.hidden_size, c.num_attention_heads, c.num_key_value_heads
        self.conv_dim = conv = 2 * hk * dk + hv * dv  # the DeltaNet convolution's channels: [q | k | v]
        self.layers = nn.ModuleList()
        for kind in c.layer_types[:c.full_attention_layers[-1] + 1]:
            shapes = dict(input_norm=(d,), post_norm=(d,), gate_up=(2 * c.intermediate_size, d),
                          down=(d, c.intermediate_size))
            if kind == "full_attention":
                shapes.update(qkv=((2 * heads + 2 * kv) * c.head_dim, d), q_norm=(c.head_dim,),
                              k_norm=(c.head_dim,), o=(d, heads * c.head_dim))
            else:
                shapes.update(qkv_zba=(conv + hv * dv + 2 * hv, d), conv_weight=(conv, kernel), A_log=(hv,),
                              dt_bias=(hv,), norm_weight=(dv,), out=(d, hv * dv))
            self.layers.append(ParamGroup(**shapes))
        self._residual_norms = tuple(self.ops.bind("add_zero_centered_rms_norm", layer_index=i)
                                    for i in range(len(self.layers))) if self.fmt is None else ()

    def forward(self, h, cos, sin, prompt_kv, keep):
        """Run the prompt stream and write the post-RoPE K and the V of every full-attention layer.

        With MXFP8 or NVFP4 GEMMs every GEMM input is the BF16 tensor of the BF16 stream, quantized: the norms and the
        gate/up GEMM write the next GEMM's quantized input, the attention and DeltaNet outputs are quantized for their
        projections (``_norm``, ``_qkv``, ``_delta_input``, ``_mlp`` hold the differences between the formats).

        Args:
            h: ``[1, P, hidden]`` BF16 prompt embeddings (padding included).
            cos: FP32 ``[1, P, rotary_dim / 2]`` compact cosines.
            sin: FP32 ``[1, P, rotary_dim / 2]`` compact sines.
            prompt_kv: ``[full-attention layers, 2, 1, kv_heads, P, head_dim]`` output.
            keep: FP32 ``[P]``, 1 for the real tokens and 0 for the padding.
        """
        c, ops = self.config, self.ops
        hk, hv, dk, dv, _ = c.linear_heads
        heads, kv_heads, d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        eps, full = c.rms_norm_eps, c.full_attention_layers
        p = h.shape[1]
        rows = keep.to(DTYPE)[:, None] if self.fmt == "nvfp4" else keep  # zeroes the DeltaNet input's padding rows
        ep = ops.hifloat8_qkv_rope_epilogue
        use_cube_prefill = (
            self.fmt == "hifloat8"
            and self.quantize_attention
            and hasattr(ep, "can_run_prefill_cube")
            and ep.can_run_prefill_cube(heads, kv_heads, d, c.rotary_dim)
        )
        gdn_quant_out = getattr(ops.hifloat8_gemm_epilogue, "gdn_quant_out", None) if self.fmt == "hifloat8" else None
        h, x = self._norm(h, self.layers[0].input_norm, c.layer_types[0], layer_obj=self.layers[0], rows=rows)
        for i, layer in enumerate(self.layers):
            if c.layer_types[i] == "full_attention":
                slot = full.index(i)
                if use_cube_prefill:
                    k_bnsd = prompt_kv[slot, 0, 0]
                    v_bnsd = prompt_kv[slot, 1, 0]
                    fused = ep.prefill_norm_rope_hf8(
                        x, self._weight(layer, "qkv"), layer.q_norm, layer.k_norm, cos[0], sin[0],
                        k_bnsd, v_bnsd, heads, kv_heads, d, c.rotary_dim, eps,
                    )
                    if fused is not None:
                        if i == full[-1]:
                            return
                        q_bnsd_hf8, q_row_scales, gate_out = fused
                        kv_q = ep.quant_prefill_kv(prompt_kv[slot]) if hasattr(ep, "quant_prefill_kv") else None
                        if kv_q is not None:
                            k_q, k_s, v_q, v_s = kv_q
                        else:
                            k_q, k_s = ops.hifloat8_quantize(k_bnsd, per_tensor=True)
                            v_q, v_s = ops.hifloat8_quantize(v_bnsd, per_tensor=True)
                        o = ep.cube_prefill_causal(
                            q_bnsd_hf8, q_row_scales, k_q, k_s, v_q, v_s, gate_out, scale=d ** -0.5,
                        )
                        mixed = self._gemm(o.reshape(p, -1), layer, "o")
                        h, x = self._norm(h, layer.post_norm, "mlp", mixed, layer_idx=i, layer_obj=layer)
                        h, x = self._norm(
                            h, self.layers[i + 1].input_norm, c.layer_types[i + 1], self._mlp(x, layer),
                            layer_idx=i, layer_obj=self.layers[i + 1], rows=rows,
                        )
                        continue
                if self.fmt == "hifloat8" and hasattr(ep, "kvcache_norm_rope"):
                    k_bnsd = prompt_kv[slot, 0, 0]
                    v_bnsd = prompt_kv[slot, 1, 0]
                    q_bnsd, gate_out = ep.kvcache_norm_rope(
                        x, self._weight(layer, "qkv"), layer.q_norm, layer.k_norm, cos[0], sin[0],
                        k_bnsd, v_bnsd, 0, heads, kv_heads, d, c.rotary_dim, eps,
                        emit_q_gate=(i != full[-1]), q_gate_interleaved=True,
                    )
                    if i == full[-1]:
                        return
                    attn_op = (
                        ops.hifloat8_gated_causal_attention
                        if self.quantize_attention
                        else ops.gated_causal_attention
                    )
                    o = attn_op(
                        q_bnsd.transpose(0, 1), k_bnsd.transpose(0, 1), v_bnsd.transpose(0, 1),
                        gate_out, scale=d ** -0.5,
                    )
                    mixed = self._gemm(o.reshape(p, -1), layer, "o")
                else:
                    q, k, v, gate = ops.qkv_norm_split(self._qkv(x, layer).view(1, p, -1), layer.q_norm,
                                                       layer.k_norm, heads, kv_heads, d, eps)
                    q, k = ops.rope_full(q, k, cos, sin, c.rotary_dim)
                    prompt_kv[slot, 0].copy_(k.transpose(1, 2))
                    prompt_kv[slot, 1].copy_(v.transpose(1, 2))
                    if i == full[-1]:
                        return
                    attn_op = (
                        ops.hifloat8_gated_causal_attention
                        if (self.fmt == "hifloat8" and self.quantize_attention)
                        else ops.gated_causal_attention
                    )
                    o = attn_op(q[0], k[0], v[0], gate.reshape(p, -1), scale=d ** -0.5)
                    mixed = self._gemm(o.reshape(p, -1), layer, "o")
            else:
                qkv, zba = self._delta_input(x, layer, rows, tuple_zba=(gdn_quant_out is not None))
                if gdn_quant_out is not None:
                    out_w = self._weight(layer, "out")
                    zba_arg = (
                        (zba[0].view(1, p, -1), zba[1].view(1, p, -1))
                        if isinstance(zba, tuple)
                        else zba.view(1, p, -1)
                    )
                    o_q = gdn_quant_out(
                        ops, qkv.view(1, p, -1), zba_arg, layer.conv_weight, layer.A_log,
                        layer.dt_bias, layer.norm_weight, hk, hv, dk, dv, eps,
                        **self._scale_kw(layer, "out"),
                    )
                    mixed = self._op("gemm_epilogue")(o_q, out_w)
                else:
                    o = ops.gated_delta_net(qkv.view(1, p, -1), zba.view(1, p, -1), layer.conv_weight, layer.A_log,
                                            layer.dt_bias, layer.norm_weight, hk, hv, dk, dv, eps)
                    mixed = self._gemm(o.view(p, -1), layer, "out")
            h, x = self._norm(h, layer.post_norm, "mlp", mixed, layer_idx=i, layer_obj=layer)
            h, x = self._norm(h, self.layers[i + 1].input_norm, c.layer_types[i + 1], self._mlp(x, layer),
                              layer_idx=i, layer_obj=self.layers[i + 1], rows=rows)

    def _norm(self, h, weight, consumer: str, branch=None, layer_idx=-1, layer_obj=None, rows=None):
        """Add ``branch`` (``[P, hidden]``, None for the first layer) to ``h`` and return ``(h + branch, input)``."""
        ops, eps = self.ops, self.config.rms_norm_eps
        if (
            self.fmt == "hifloat8"
            and consumer == "linear_attention"
            and layer_obj is not None
            and hasattr(layer_obj, "qkv_z_q")
            and rows is not None
        ):
            gdn_norm_quant = getattr(ops.hifloat8_add_zero_centered_rms_norm_quantize, "fused_keep_quant", None)
            if gdn_norm_quant is not None:
                sk = self._scale_kw(layer_obj, "qkv_z")
                h_sum, qkvz_in, ba_bf16 = gdn_norm_quant(ops, h, weight, eps, rows, branch, **sk)
                return h_sum, (qkvz_in, ba_bf16)
        skip_quant = (
            (self.fmt == "nvfp4" and consumer == "linear_attention")
            or (
                self.fmt == "hifloat8"
                and consumer == "linear_attention"
                and (layer_obj is None or not hasattr(layer_obj, "qkv_zba_q"))
            )
        )
        quantized = self.fmt is not None and not skip_quant
        scale_kw = {}
        if quantized and self.fmt == "hifloat8" and layer_obj is not None:
            target = (
                "gate_up" if consumer == "mlp"
                else "qkv" if consumer == "full_attention"
                else "qkv_z" if hasattr(layer_obj, "qkv_z_q")
                else "qkv_zba"
            )
            scale_kw = self._scale_kw(layer_obj, target)
        if branch is not None:
            branch = branch.view(h.shape)
            if quantized:
                return self._op("add_zero_centered_rms_norm_quantize")(branch, h, weight, eps, **scale_kw)
            norm = self._residual_norms[layer_idx] if self.fmt is None else ops.add_zero_centered_rms_norm
            h, normed = norm(branch, h, weight, eps)
        elif quantized and self.fmt in ("mxfp8", "hifloat8"):
            return h, self._op("zero_centered_rms_norm_quantize")(h, weight, eps, **scale_kw)
        else:
            normed = ops.zero_centered_rms_norm(h, weight, eps)
        normed = normed.view(h.shape[1], -1)
        return h, (ops.nvfp4_quantize(normed) if quantized else normed)

    def _qkv(self, x, layer):
        """``[Q·gate | K | V]``: one GEMM, or in NVFP4 one per checkpoint weight (each with its global scale)."""
        if self.fmt == "nvfp4":
            return torch.cat([self._gemm(x, layer, name) for name in ("q", "k", "v")], -1)
        return self._gemm(x, layer, "qkv")

    def _delta_input(self, x, layer, rows, *, tuple_zba: bool = False):
        """The DeltaNet input projections ``(qkv, [z | b | a])`` with the padding rows zeroed."""
        if self.fmt == "nvfp4":
            masked = x * rows
            return self._gemm(masked, layer, "qkv"), self.ops.gemm_epilogue(masked, layer.zba)
        if self.fmt == "hifloat8" and hasattr(layer, "ba"):
            if isinstance(x, tuple):
                qkvz_in, ba_bf16 = x
            else:
                ba_bf16 = x * rows[:, None].to(DTYPE)
                qkvz_in = ba_bf16
            qkv_z = self._gemm(qkvz_in, layer, "qkv_z")
            ba = self.ops.gemm_epilogue(ba_bf16, layer.ba)
            if tuple_zba:
                return qkv_z[:, :self.conv_dim], (qkv_z[:, self.conv_dim:], ba)
            return qkv_z[:, :self.conv_dim], torch.cat((qkv_z[:, self.conv_dim:], ba), -1)
        if self.fmt is None:
            return self.ops.gemm_split(x, layer.qkv_zba, self.conv_dim, row_scale=rows)
        qkv_zba = self._gemm(x, layer, "qkv_zba", row_mask=rows)
        return qkv_zba[:, :self.conv_dim], qkv_zba[:, self.conv_dim:]

    def _mlp(self, x, layer):
        """gate/up with SiLU·up, then down."""
        if self.fmt is None:
            return self.ops.linear(self.ops.gemm_glu_epilogue(x, layer.gate_up), layer.down)
        return self._gemm(
            self._op("gemm_glu_quantize")(x, self._weight(layer, "gate_up"), **self._scale_kw(layer, "down")),
            layer,
            "down",
        )

    def quantize_weights(self) -> None:
        """After loading: every GEMM weight to the stage's format."""
        c = self.config
        hv = c.linear_heads[1]
        kw = dict(allow_cpu=self.allow_cpu) if self.fmt == "hifloat8" else {}
        for kind, layer in zip(c.layer_types[:len(self.layers)], self.layers):
            if self.fmt == "hifloat8" and kind != "full_attention":
                if hasattr(layer, "qkv_zba"):
                    layer.split_rows("qkv_zba", qkv_z=self.conv_dim + hv * c.linear_heads[3], ba=2 * hv)
                    mixer = ("qkv_z", "out")
                elif hasattr(layer, "qkv_z_q"):
                    mixer = ("qkv_z", "out")
                else:
                    mixer = ("qkv_zba", "out")
            elif self.fmt != "nvfp4":
                mixer = ("qkv", "o") if kind == "full_attention" else ("qkv_zba", "out")
            elif kind == "full_attention":
                kv = c.num_key_value_heads * c.head_dim
                layer.split_rows("qkv", q=2 * c.num_attention_heads * c.head_dim, k=kv, v=kv)
                mixer = ("q", "k", "v", "o")
            else:
                layer.split_rows("qkv_zba", qkv=self.conv_dim, zba=layer.qkv_zba.shape[0] - self.conv_dim)
                mixer = ("qkv", "out")
            layer.quantize(self.quant, self.ops, *mixer, "gate_up", "down", **kw)


def column_ranges(mask: torch.Tensor) -> torch.Tensor:
    """FlashMask ``(LTS, UTE)`` per key column of a boolean ``[1, 1, M, L]`` mask whose visible rows per column are
    contiguous: column ``c`` is visible to rows ``UTE <= t < LTS`` (``0, 0`` when no row sees it)."""
    vis = mask.reshape(mask.shape[-2], mask.shape[-1])
    m = vis.shape[0]
    seen = vis.any(0)
    first = vis.to(torch.int32).argmax(0)
    last = m - 1 - vis.flip(0).to(torch.int32).argmax(0)
    lts = torch.where(seen, last + 1, torch.zeros_like(last))
    ute = torch.where(seen, first, torch.zeros_like(first))
    return torch.stack((lts, ute), dim=-1).to(torch.int32)[None, None].contiguous()


def q_k_v_gate(q_gate: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    """Rows ``[q_h | gate_h]`` per head, ``k``, ``v`` → ``[q | k | v | gate]``."""
    pairs = q_gate.view(heads, 2, -1, q_gate.shape[-1])
    return torch.cat((pairs[:, 0].flatten(0, 1), k, v, pairs[:, 1].flatten(0, 1))).contiguous()


def vision_prompt_weight_mapping(vision_depth: int, layer_types, prompt_layers: int) -> dict[str, Source]:
    """Checkpoint key → tensor of ``OptimizedVision`` (``vision.*``), ``OptimizedPrefill`` (``prefill_stack.*``)
    and the token embedding, in their dtypes and orientations.

    The checkpoint is FP32. The ViT keeps the checkpoint's ``[out, in]`` weights, all BF16. The prompt stream takes
    ``[N, K]`` BF16 GEMM weights (``[qkv | z | b | a]`` and ``[q·gate | k | v]`` concatenated); its norms are FP32
    and raw, the q/k norms BF16 and raw, ``A_log`` and ``dt_bias`` their BF16 rounding kept in FP32.

    Args:
        vision_depth: ViT blocks.
        layer_types: ``"linear_attention"`` / ``"full_attention"`` per text layer.
        prompt_layers: Prompt-stream layers run (up to the last full-attention layer).

    Returns:
        ``{model parameter name: Source}``.
    """
    bf16, fp32 = torch.bfloat16, torch.float32
    lm, vis = "model.language_model", "model.visual"
    one = lambda key: Source.one(key, bf16)  # noqa: E731
    cat = lambda *keys: Source(tuple(keys), bf16, combine=lambda w: torch.cat(w, 0).contiguous())  # noqa: E731
    mapping = {
        "embed_tokens": one(f"{lm}.embed_tokens.weight"),
        "vision.patch.weight": Source((f"{vis}.patch_embed.proj.weight",), bf16,
                                      combine=lambda w: w[0].reshape(w[0].shape[0], -1)),
        "vision.patch.bias": one(f"{vis}.patch_embed.proj.bias"),
        "vision.pos_embed": one(f"{vis}.pos_embed.weight"),
    }
    for name, key in (("norm_weight", "norm.weight"), ("norm_bias", "norm.bias"), ("fc1_weight", "linear_fc1.weight"),
                      ("fc1_bias", "linear_fc1.bias"), ("fc2_weight", "linear_fc2.weight"),
                      ("fc2_bias", "linear_fc2.bias")):
        mapping[f"vision.merger.{name}"] = one(f"{vis}.merger.{key}")
    for i in range(vision_depth):
        source, target = f"{vis}.blocks.{i}", f"vision.blocks.{i}"
        for name, key in (("norm1", "norm1"), ("qkv", "attn.qkv"), ("proj", "attn.proj"), ("norm2", "norm2"),
                          ("fc1", "mlp.linear_fc1"), ("fc2", "mlp.linear_fc2")):
            for part in ("weight", "bias"):
                mapping[f"{target}.{name}_{part}"] = one(f"{source}.{key}.{part}")
    for i, kind in enumerate(layer_types[:prompt_layers]):
        source, prompt = f"{lm}.layers.{i}", f"prefill_stack.layers.{i}"
        mapping[f"{prompt}.input_norm"] = Source.one(f"{source}.input_layernorm.weight", fp32)
        mapping[f"{prompt}.post_norm"] = Source.one(f"{source}.post_attention_layernorm.weight", fp32)
        mapping[f"{prompt}.gate_up"] = one(f"{source}.mlp.gate_up_proj.weight")
        mapping[f"{prompt}.down"] = one(f"{source}.mlp.down_proj.weight")
        if kind == "full_attention":
            attn = f"{source}.self_attn"
            mapping[f"{prompt}.qkv"] = cat(f"{attn}.q_proj.weight", f"{attn}.k_proj.weight", f"{attn}.v_proj.weight")
            mapping[f"{prompt}.q_norm"] = one(f"{attn}.q_norm.weight")
            mapping[f"{prompt}.k_norm"] = one(f"{attn}.k_norm.weight")
            mapping[f"{prompt}.o"] = one(f"{attn}.o_proj.weight")
        else:
            linear = f"{source}.linear_attn"
            mapping[f"{prompt}.qkv_zba"] = cat(f"{linear}.in_proj_qkv.weight", f"{linear}.in_proj_z.weight",
                                               f"{linear}.in_proj_b.weight", f"{linear}.in_proj_a.weight")
            mapping[f"{prompt}.conv_weight"] = Source((f"{linear}.conv1d.weight",), bf16,
                                                      combine=lambda w: w[0].squeeze(1).contiguous())
            for name in ("A_log", "dt_bias"):
                mapping[f"{prompt}.{name}"] = Source((f"{linear}.{name}",), fp32,
                                                     combine=lambda w: w[0].to(bf16).to(fp32))
            mapping[f"{prompt}.norm_weight"] = one(f"{linear}.norm.weight")
            mapping[f"{prompt}.out"] = one(f"{linear}.out_proj.weight")
    return mapping
