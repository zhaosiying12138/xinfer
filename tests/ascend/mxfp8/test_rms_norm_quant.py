from __future__ import annotations

import struct

import pytest
import torch

from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.reference import mxfp8 as reference

MAX_K = mx._ZC_RMSNORM_MAX_K


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


def _assert_pair(got, expected):
    assert torch.equal(got[0].view(torch.uint8), expected[0].view(torch.uint8))
    assert torch.equal(got[1], expected[1])


@pytest.mark.parametrize("k", (32, 96, 160, 192, 384, 512, 768, 1024, 1536, 2048, 4096, MAX_K))
@pytest.mark.parametrize("add_res", (False, True))
def test_rmsnorm_quant_npu_general_shapes(npu950, k, add_res):
    gen = torch.Generator().manual_seed(700 + k + int(add_res))
    eps_list = (1e-6, 1e-5, 0.5)
    w_dtype = torch.bfloat16 if k % 256 else torch.float32
    s_rates, q_rates, npu_s_rates = [], [], []
    cases = [((3, k), eps_list[0]), ((33, k), eps_list[1]), ((2, 3, k), eps_list[2]), ((416, k), eps_list[0])]
    for shape, eps in cases:
        x_cpu = torch.randn(shape, generator=gen).bfloat16()
        r_cpu = torch.randn(shape, generator=gen).bfloat16() if add_res else None
        w_cpu = (torch.randn(k, generator=gen) * 0.2).to(w_dtype)

        x_npu = x_cpu.to(npu950)
        w_npu = w_cpu.to(npu950)
        if add_res:
            r_npu = r_cpu.to(npu950)
            s_got, (q_got, s_got_sc) = mx.rmsnorm_quantize(x_npu, w_npu, eps, residual=r_npu)
            s_ref, (q_ref, s_ref_sc) = reference.add_zero_centered_rms_norm_quantize(x_cpu, r_cpu, w_cpu, eps)
            assert torch.equal(s_got.cpu(), s_ref), f"sum mismatch k={k} shape={shape} eps={eps}"
            assert s_got.shape == x_cpu.shape
        else:
            q_got, s_got_sc = mx.rmsnorm_quantize(x_npu, w_npu, eps)
            q_ref, s_ref_sc = reference.zero_centered_rms_norm_quantize(x_cpu, w_cpu, eps)

        exp_rows = 1
        for dim in shape[:-1]:
            exp_rows *= dim
        assert q_got.shape == (exp_rows, k)
        q_bytes = q_got.cpu().view(torch.uint8).reshape(-1)
        ref_bytes = q_ref.view(torch.uint8).reshape(-1)
        sc_bytes = s_got_sc.cpu()
        q_rate = (q_bytes == ref_bytes).float().mean().item()
        s_rate = (sc_bytes == s_ref_sc).float().mean().item()
        q_rates.append(q_rate)
        s_rates.append(s_rate)

        got_dq = reference.dequantize(q_got.cpu().view(-1, k), sc_bytes)
        ref_dq = reference.dequantize(q_ref.view(-1, k), s_ref_sc)
        torch.testing.assert_close(got_dq, ref_dq, atol=0.1, rtol=0.1)
        assert s_rate >= 0.999, f"scale match too low: {s_rate}"
        assert q_rate >= 0.99, f"q match too low: {q_rate}"

        # Also compare against NPU-side reference for exact-scale parity measurement.
        if add_res:
            _, (_, ns_npu) = reference.add_zero_centered_rms_norm_quantize(x_npu, r_npu, w_npu, eps)
        else:
            _, ns_npu = reference.zero_centered_rms_norm_quantize(x_npu, w_npu, eps)
        npu_s_rate = (sc_bytes.to(npu950) == ns_npu).float().mean().item()
        npu_s_rates.append(npu_s_rate)
        assert npu_s_rate >= 0.999

    print(
        f"rmsnorm k={k} add={add_res}: min_s_npu={min(npu_s_rates):.6f} "
        f"min_s_cpu={min(s_rates):.6f} min_q_cpu={min(q_rates):.6f}"
    )


def test_rmsnorm_norm_module_entrypoints(npu950):
    from xinfer.ops.backends.ascend import mxfp8 as mx_reg

    gen = torch.Generator().manual_seed(42)
    x = torch.randn(2, 3, 256, generator=gen).bfloat16().to(npu950)
    res = torch.randn(2, 3, 256, generator=gen).bfloat16().to(npu950)
    w = torch.randn(256, generator=gen).to(npu950)
    s_got, (q_got, s_got_sc) = mx_reg.mxfp8_add_zero_centered_rms_norm_quantize(x, res, w, 1e-6)
    q_got0, s_got_sc0 = mx_reg.mxfp8_zero_centered_rms_norm_quantize(x, w, 1e-6)
    s_ref, (q_ref, s_ref_sc) = reference.add_zero_centered_rms_norm_quantize(x.cpu(), res.cpu(), w.cpu(), 1e-6)
    q_ref0, s_ref_sc0 = reference.zero_centered_rms_norm_quantize(x.cpu(), w.cpu(), 1e-6)
    assert torch.equal(s_got.cpu(), s_ref)
    torch.testing.assert_close(
        reference.dequantize(q_got.cpu(), s_got_sc.cpu()), reference.dequantize(q_ref, s_ref_sc), atol=0.1, rtol=0.1
    )
    torch.testing.assert_close(
        reference.dequantize(q_got0.cpu(), s_got_sc0.cpu()),
        reference.dequantize(q_ref0, s_ref_sc0),
        atol=0.1,
        rtol=0.1,
    )


def test_rmsnorm_kernel_launch_spy_and_above_max_k_fallback(npu950, monkeypatch):
    called = []
    orig_launch = mx._launch

    def spy(name, tensors, scalars):
        called.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(mx, "_launch", spy)
    for k in (768, 1536):
        x = torch.randn(5, k, device=npu950).bfloat16()
        r = torch.randn(5, k, device=npu950).bfloat16()
        w = torch.randn(k, device=npu950)
        mx.rmsnorm_quantize(x, w, 1e-6, residual=r)
    assert called.count("zc_rmsnorm_mx_quant") == 2, f"expected 2 fused residual launches, got {called}"

    # Non-residual uses native npu_rms_norm + mx_quant fast kernels (also on k=768/1536).
    called.clear()
    for k in (768, 1536):
        x = torch.randn(5, k, device=npu950).bfloat16()
        w = torch.randn(k, device=npu950)
        qg, sg = mx.rmsnorm_quantize(x, w, 1e-6)
        qr, sr = reference.zero_centered_rms_norm_quantize(x.cpu(), w.cpu(), 1e-6)
        assert torch.equal(qg.cpu().view(torch.uint8), qr.view(torch.uint8))
        assert torch.equal(sg.cpu(), sr)
    assert "mx_quant" in called and "zc_rmsnorm_mx_quant" not in called

    # Above MAX_K residual cleanly falls back to reference composition without error.
    called.clear()
    k = 11008
    x = torch.randn(2, k, generator=torch.Generator().manual_seed(11)).bfloat16()
    r = torch.randn(2, k, generator=torch.Generator().manual_seed(12)).bfloat16()
    w = torch.randn(k, generator=torch.Generator().manual_seed(13))
    s_got, (q_got, s_got_sc) = mx.rmsnorm_quantize(x.to(npu950), w.to(npu950), 1e-5, residual=r.to(npu950))
    s_ref, (q_ref, s_ref_sc) = reference.add_zero_centered_rms_norm_quantize(x, r, w, 1e-5)
    assert "zc_rmsnorm_mx_quant" not in called
    assert torch.equal(s_got.cpu(), s_ref)
    assert torch.equal(s_got_sc.cpu(), s_ref_sc)
    assert (q_got.cpu().view(torch.uint8) == q_ref.view(torch.uint8)).float().mean().item() > 0.99

    # Non-residual at k > MAX_K also runs cleanly (native npu_rms_norm path, no MAX_K limit) and matches closely.
    qn, sn = mx.rmsnorm_quantize(x.to(npu950), w.to(npu950), 1e-5)
    qn_ref, sn_ref = reference.zero_centered_rms_norm_quantize(x, w, 1e-5)
    torch.testing.assert_close(
        reference.dequantize(qn.cpu(), sn.cpu()), reference.dequantize(qn_ref, sn_ref), atol=0.1, rtol=0.1
    )


def test_zc_rmsnorm_kernel_direct_non_residual_flag(npu950):
    # Verify the kernel ABI's add_residual=0 mode directly too (both non-1024 and 1024-multiple k).
    for k in (160, 768, 2048):
        rows = 9
        gen = torch.Generator().manual_seed(k)
        x = torch.randn(rows, k, generator=gen).bfloat16().to(npu950)
        w = torch.randn(k, generator=gen).to(npu950)
        gamma = (1.0 + w.float()).contiguous()
        q = torch.zeros(rows * k, dtype=torch.uint8, device=npu950)
        n_groups = (k + 127) // 128
        s_raw = torch.zeros(rows, n_groups, 4, dtype=torch.uint8, device=npu950)
        out_s = torch.zeros(rows, k, dtype=torch.bfloat16, device=npu950)
        eb = struct.unpack("<I", struct.pack("<f", 1e-5))[0]
        ikb = struct.unpack("<I", struct.pack("<f", 1.0 / k))[0]
        ok = mx._launch(
            "zc_rmsnorm_mx_quant",
            (q, s_raw.reshape(-1).view(torch.uint32), out_s.view(-1), x.view(-1), x.view(-1), gamma),
            (eb, ikb, rows, k, k, 0),
        )
        assert ok
        x_cpu, w_cpu = x.cpu(), w.cpu()
        qr, sr = reference.zero_centered_rms_norm_quantize(x_cpu, w_cpu, 1e-5)
        assert torch.equal(out_s.cpu(), x_cpu)
        raw_rows = s_raw.cpu().view(rows, n_groups, 4)
        assert torch.equal(raw_rows[:, :, 0], raw_rows[:, :, -1])
        assert torch.equal(raw_rows[:, :, 0], raw_rows[:, :, 1])
        assert torch.equal(raw_rows[:, :, 0], raw_rows[:, :, 2])
        from xinfer.ops.reference.norm import zero_centered_rms_norm

        normed_ref = zero_centered_rms_norm(x_cpu, w_cpu, 1e-5).to(torch.bfloat16)
        ref_groups = reference.e8m0_ceil(
            torch.nn.functional.pad(normed_ref.float(), (0, n_groups * 128 - k))
            .view(rows, n_groups, 128).abs().amax(-1)
        ).to(torch.uint8)
        assert torch.equal(raw_rows[:, :, 0], ref_groups)
        assert (q.cpu().view(rows, k).view(torch.uint8) == qr.view(torch.uint8)).float().mean().item() >= 0.999


def test_rmsnorm_preserves_nan_and_matches_reference(npu950):
    # Port of C2's test_mxfp8_1x128_kernels_preserve_nan_and_match_reference add-rmsnorm part plus NaN.
    gen = torch.Generator().manual_seed(20261222)
    x_rm = torch.randn(2, 4, 256, generator=gen).bfloat16()
    res = torch.randn(2, 4, 256, generator=gen).bfloat16()
    w_rm = torch.randn(256, generator=gen)
    summed, (nq, ns) = mx.rmsnorm_quantize(
        x_rm.to(npu950), w_rm.to(npu950), 1e-6, residual=res.to(npu950)
    )
    ref_sum, (ref_nq, ref_ns) = reference.add_zero_centered_rms_norm_quantize(x_rm, res, w_rm, 1e-6)
    torch.testing.assert_close(summed.cpu(), ref_sum, atol=1e-2, rtol=1e-2)
    assert torch.allclose(
        reference.dequantize(nq.cpu(), ns.cpu()), reference.dequantize(ref_nq, ref_ns), atol=0.1, rtol=0.1
    )

    xn = x_rm.clone()
    xn[0, 1, 100] = float("nan")
    rn = res.clone()
    rn[1, 2, 50] = float("nan")
    s_got, (qg, sg) = mx.rmsnorm_quantize(xn.to(npu950), w_rm.to(npu950), 1e-6, residual=rn.to(npu950))
    s_ref, (qr, sr) = reference.add_zero_centered_rms_norm_quantize(xn, rn, w_rm, 1e-6)
    torch.testing.assert_close(s_got.cpu(), s_ref, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(
        reference.dequantize(qg.cpu(), sg.cpu()),
        reference.dequantize(qr, sr),
        atol=0.1,
        rtol=0.1,
        equal_nan=True,
    )
    assert bool(torch.isnan(reference.dequantize(qg.cpu(), sg.cpu())).any())


@pytest.mark.parametrize("k", (128, 160, 192))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("add_res", (False, True))
def test_rmsnorm_cpu_fallback_byte_exact(k, dtype, add_res):
    gen = torch.Generator().manual_seed(800 + k + int(add_res))
    x = torch.randn(2, 3, k, generator=gen).to(dtype)
    r = torch.randn(2, 3, k, generator=gen).to(dtype) if add_res else None
    w = (torch.randn(k, generator=gen) * 0.3).to(torch.bfloat16 if add_res else torch.float32)
    eps = 1e-5
    if add_res:
        s_got, pair_got = mx.rmsnorm_quantize(x, w, eps, residual=r)
        s_ref, pair_ref = reference.add_zero_centered_rms_norm_quantize(x, r, w, eps)
        assert torch.equal(s_got, s_ref)
    else:
        pair_got = mx.rmsnorm_quantize(x, w, eps)
        pair_ref = reference.zero_centered_rms_norm_quantize(x, w, eps)
    _assert_pair(pair_got, pair_ref)


def test_rmsnorm_cpu_protocol_errors():
    x = torch.randn(4, 128).bfloat16()
    w = torch.randn(128)
    with pytest.raises(ValueError):
        mx.rmsnorm_quantize(x, w, 1e-5, residual=torch.randn(4, 64).bfloat16())
    with pytest.raises(ValueError):
        mx.rmsnorm_quantize(torch.randn(4, 100).bfloat16(), torch.randn(100), 1e-5)


@pytest.mark.parametrize("k", (256, 2048))
@pytest.mark.parametrize("wdtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("add_res", (False, True))
def test_rmsnorm_quantize_capture_reuses_derived_gamma(npu950, monkeypatch, k, wdtype, add_res):
    dev = npu950
    gen = torch.Generator().manual_seed(1234 + k)
    x = (torch.randn(7, k, generator=gen) * 0.5).bfloat16().to(dev)
    r = (torch.randn(7, k, generator=gen) * 0.5).bfloat16().to(dev) if add_res else None
    w = (torch.randn(k, generator=gen) * 0.2).to(wdtype).to(dev)

    orig_derived = mx._native.derived
    builds = []

    def counting_derived(what, owner, make):
        def tracked_make():
            builds.append(what)
            return make()
        return orig_derived(what, owner, tracked_make)

    monkeypatch.setattr(mx._native, "derived", counting_derived)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            if add_res:
                mx.rmsnorm_quantize(x, w, 1e-5, residual=r)
            else:
                mx.rmsnorm_quantize(x, w, 1e-5)
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()
    builds_after_warmup = len(builds)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        if add_res:
            cap_sum, cap_pair = mx.rmsnorm_quantize(x, w, 1e-5, residual=r)
        else:
            cap_sum = None
            cap_pair = mx.rmsnorm_quantize(x, w, 1e-5)
    assert len(builds) == builds_after_warmup  # zero derived-weight rebuilds during capture

    for step in (0, 1):
        x.copy_((torch.randn(7, k, generator=gen) * (0.5 + step)).bfloat16().to(dev))
        graph.replay()
        torch.npu.synchronize()
        if add_res:
            e_sum, e_pair = mx.rmsnorm_quantize(x, w, 1e-5, residual=r)
            assert torch.equal(cap_sum, e_sum)
        else:
            e_pair = mx.rmsnorm_quantize(x, w, 1e-5)
        assert torch.equal(cap_pair[0].view(torch.uint8), e_pair[0].view(torch.uint8))
    assert len(builds) == builds_after_warmup
