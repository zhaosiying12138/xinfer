"""CPU unit tests for AdaRMS HiFloat8 reference consistency, guard predicates, and gelu_tanh math."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xinfer import ops
from xinfer.ops.backends.ascend.hifp8 import ops as hf8_asc_ops
from xinfer.ops.reference import hifloat8 as ref_hf8


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    fa = a.detach().float().reshape(-1)
    fb = b.detach().float().reshape(-1)
    return float((fa - fb).norm().item() / fb.norm().clamp_min(1e-8).item())


def _cpu_adarms_tensors(op_kind: str, b: int, seq_l: int, d: int, gate_bcast: bool, has_pinned: bool, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = {
        "x": (torch.randn((b, seq_l, d), generator=g) * 0.8).to(torch.bfloat16),
        "residual": (torch.randn((b, seq_l, d), generator=g) * 0.8).to(torch.bfloat16),
        "branch": (torch.randn((b, seq_l, d), generator=g) * 0.5).to(torch.bfloat16),
        "branch_gate": (torch.rand((b, 1 if gate_bcast else seq_l, d), generator=g) * 0.4 + 0.6).to(torch.bfloat16),
        "modulation": torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2,
        "input_modulation": torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2,
        "post_modulation": torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2,
    }
    if has_pinned:
        t["pinned_modulation"] = torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2
        t["pinned_input_modulation"] = t["pinned_modulation"].clone()
        t["pinned_post_modulation"] = torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2
        t["pinned_rows"] = torch.tensor([(i * 3) % (seq_l + 1) for i in range(b)], dtype=torch.int32)
    return t


def _ref_adarms(op_kind: str, t: dict, *, scale, per_tensor: bool):
    eps = 1e-5
    if op_kind == "mod":
        (q, s), gate = ref_hf8.modulated_rms_norm_quantize(
            t["x"], t["modulation"], eps,
            pinned_modulation=t.get("pinned_modulation"), pinned_rows=t.get("pinned_rows"),
            scale=scale, per_tensor=per_tensor,
        )
        return {"q_deq": ref_hf8.dequantize(q, s), "gate": gate, "math": ops.reference.modulated_rms_norm(
            t["x"], t["modulation"], eps,
            pinned_modulation=t.get("pinned_modulation"), pinned_rows=t.get("pinned_rows"),
        )}
    if op_kind == "gated":
        (q, s), gate, s_out = ref_hf8.gated_residual_modulated_rms_norm_quantize(
            t["residual"].clone(), t["branch"].clone(), t["branch_gate"], t["modulation"], eps,
            pinned_modulation=t.get("pinned_modulation"), pinned_rows=t.get("pinned_rows"),
            scale=scale, per_tensor=per_tensor,
        )
        return {"q_deq": ref_hf8.dequantize(q, s), "gate": gate, "s_out": s_out, "math": (
            ops.reference.gated_residual_modulated_rms_norm(
                t["residual"].clone(), t["branch"].clone(), t["branch_gate"], t["modulation"], eps,
                pinned_modulation=t.get("pinned_modulation"), pinned_rows=t.get("pinned_rows"),
            )
        )}
    t_res, t_br = t["residual"].clone(), t["branch"].clone()
    gate = ref_hf8.identity_layer_norms_quantize(
        t_res, t_br, t["branch_gate"], t["input_modulation"], t["post_modulation"], eps,
        pinned_input_modulation=t.get("pinned_input_modulation"),
        pinned_post_modulation=t.get("pinned_post_modulation"), pinned_rows=t.get("pinned_rows"),
        scale=scale, per_tensor=per_tensor,
    )
    r_res, r_br = t["residual"].clone(), t["branch"].clone()
    gate_math = ops.reference.identity_layer_norms_(
        r_res, r_br, t["branch_gate"], t["input_modulation"], t["post_modulation"], eps,
        pinned_input_modulation=t.get("pinned_input_modulation"),
        pinned_post_modulation=t.get("pinned_post_modulation"), pinned_rows=t.get("pinned_rows"),
    )
    return {
        "gate": gate[0], "q_deq": ref_hf8.dequantize(gate[1][0], gate[1][1]),
        "in_res": t_res, "in_br": t_br, "math_gate": gate_math, "math_res": r_res, "math_br": r_br,
    }


def test_fmt_f5_cpu_adarms_quantized_vs_bf16_math_reference():
    """ref_hf8 AdaRMS quantized outputs match BF16 pure-math references across scale modes and pinning."""
    for op_kind in ("mod", "gated", "identity"):
        for scale_mode in ("static", "dyn_per_token", "dyn_per_tensor"):
            for has_pinned in (False, True):
                for gate_bcast in (True, False):
                    t = _cpu_adarms_tensors(op_kind, 3, 5, 64, gate_bcast, has_pinned, seed=2024)
                    if scale_mode == "static":
                        scale, per_tensor = torch.tensor([0.2], dtype=torch.float32), True
                    elif scale_mode == "dyn_per_token":
                        scale, per_tensor = None, False
                    else:
                        scale, per_tensor = None, True
                    out = _ref_adarms(op_kind, t, scale=scale, per_tensor=per_tensor)
                    if op_kind == "mod":
                        normed_ref, gate_ref = out["math"]
                        assert _rel_l2(out["q_deq"], normed_ref.reshape(-1, 64)) < 0.06
                        assert _rel_l2(out["gate"], gate_ref) < 0.01
                    elif op_kind == "gated":
                        normed_ref, gate_ref, s_ref = out["math"]
                        assert _rel_l2(out["q_deq"], normed_ref.reshape(-1, 64)) < 0.06
                        assert _rel_l2(out["gate"], gate_ref) < 0.01
                        assert _rel_l2(out["s_out"], s_ref) < 0.01
                    else:
                        assert _rel_l2(out["gate"], out["math_gate"]) < 0.01
                        assert _rel_l2(out["in_res"], out["math_res"]) < 0.01
                        assert _rel_l2(out["in_br"], out["math_br"]) < 0.01
                        assert _rel_l2(out["q_deq"], out["math_br"].reshape(-1, 64)) < 0.06


def test_adarms_branch_ok_predicate_shapes_dtypes_and_devices():
    """`_adarms_branch_ok` accepts only exact BF16 (b,L,d) branch and (b,1|L,d) gate layouts."""
    b, seq_l, d = 3, 4, 64
    res = torch.randn((b, seq_l, d), dtype=torch.bfloat16)
    br = torch.randn((b, seq_l, d), dtype=torch.bfloat16)
    assert hf8_asc_ops._adarms_branch_ok(res, br, torch.ones((b, 1, d), dtype=torch.bfloat16))
    assert hf8_asc_ops._adarms_branch_ok(res, br, torch.ones((b, seq_l, d), dtype=torch.bfloat16))

    bad_gates = [
        torch.ones((b, 2, d), dtype=torch.bfloat16),  # (b, 2, d) neither 1 nor seq_l=4
        torch.ones((1, d), dtype=torch.bfloat16),     # 2D (1, d)
        torch.ones((d,), dtype=torch.bfloat16),       # 1D (d,)
        torch.ones((b, 1, d), dtype=torch.float32),   # fp32 gate
    ]
    for bg in bad_gates:
        assert not hf8_asc_ops._adarms_branch_ok(res, br, bg)

    assert not hf8_asc_ops._adarms_branch_ok(res, br.float(), torch.ones((b, 1, d), dtype=torch.bfloat16))
    assert not hf8_asc_ops._adarms_branch_ok(
        res, torch.ones((b, seq_l, d + 64), dtype=torch.bfloat16), torch.ones((b, 1, d), dtype=torch.bfloat16)
    )
    assert not hf8_asc_ops._adarms_branch_ok(res, br, None)


def test_adarms_mod_ok_rejects_cpu_and_bad_pinned_contracts():
    """`_adarms_mod_ok` rejects non-NPU tensors and mismatched pinned modulation / rows."""
    x = torch.ones((2, 4, 64), dtype=torch.bfloat16)
    mod = torch.ones((2, 192), dtype=torch.float32)
    assert not hf8_asc_ops._adarms_mod_ok(x, mod, 1e-5)  # CPU device rejected
    assert not hf8_asc_ops._adarms_mod_ok(None, mod, 1e-5)
    assert not hf8_asc_ops._adarms_mod_ok(x, mod, 0.0)
    assert not hf8_asc_ops._adarms_mod_ok(x, mod, 1e-5, None, torch.ones((2,), dtype=torch.int32))


def test_gelu_tanh_cpu_reference_with_matched_scale_and_seed():
    """Deterministic fixed-seed gelu_tanh CPU quantization with amplitude-matched scale."""
    torch.manual_seed(2026)
    for rows, cols in ((1, 7), (1, 63), (1, 65), (3, 100), (5, 130), (37, 12289)):
        x = torch.randn((rows, cols), dtype=torch.bfloat16)
        g = F.gelu(x.float(), approximate="tanh")
        s_val = max(float(g.abs().amax().item()) / 16.0, 1e-4)
        q, s = ref_hf8.quantize(g, scale=torch.tensor([s_val], dtype=torch.float32), per_tensor=True)
        deq = ref_hf8.dequantize(q, s)
        assert q.shape == (rows, cols)
        assert _rel_l2(deq, g) < 0.12
