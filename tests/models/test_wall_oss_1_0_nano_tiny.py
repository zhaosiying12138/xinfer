"""WALL-OSS-1.0-Nano structure on a tiny random checkpoint.

For both compositions and the optimized one with ``quantization="mxfp8"`` and ``"nvfp4"`` (the optimized ones on the
torch references of their operators): the weight mapping covers every parameter, the three stages run, an RTC request
returns its pinned rows unchanged, uncommanded dimensions move to the normalized zero action as the source's velocity
padding gives, and the stages are deterministic. The optimized compositions stay close to the reference.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from xinfer import ops
from xinfer.models.interface import PreparedRequest, StageBatch
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform

from wall_oss_1_0_nano_checkpoint import D, H, write_checkpoint

ROWS, P = 300, 20


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping

    root = tmp_path_factory.mktemp("wall-oss-1.0-nano")
    write_checkpoint(root)
    torch.manual_seed(0)
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        shell = WallOSS10Nano(WallOSS10NanoConfig.load(root), embedding_rows=ROWS, numerics="reference")
    tensors = {}
    for target, source in weight_mapping(shell).items():
        shape = dict(shell.named_parameters())[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)  # FP32, as the source checkpoint
    save_file(tensors, str(root / "model.safetensors"))
    with ops.use_ops(table):
        model = WallOSS10Nano.from_checkpoint(root, device="cpu", numerics="reference")
    return model


@pytest.fixture(scope="module")
def tiny_optimized(tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        return WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu")


@pytest.fixture(scope="module")
def tiny_mxfp8(tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        return WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu", quantization="mxfp8")


@pytest.fixture(scope="module")
def tiny_nvfp4(tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        return WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu", quantization="nvfp4")


@pytest.fixture(params=["reference", "optimized", "mxfp8", "nvfp4"])
def composition(request, tiny, tiny_optimized, tiny_mxfp8, tiny_nvfp4):
    return {"reference": tiny, "optimized": tiny_optimized, "mxfp8": tiny_mxfp8, "nvfp4": tiny_nvfp4}[request.param]


def _run(model, stage, inputs):
    batch = StageBatch(stage, 1, inputs)
    out = {n: torch.empty(s.shape, dtype=s.dtype) for n, s in model.stage_outputs(stage, batch).items()}
    getattr(model, model.stage_graph[stage].method)(StageBatch(stage, 1, inputs, out))
    return out


def _inputs(model, rtc_delay=0, seed=0):
    from xinfer.models.layers.vision.qwen3_5_vit import vision_layout

    g = torch.Generator().manual_seed(seed)
    c = model.config
    views = [torch.randint(0, 256, (32, 64, 3), dtype=torch.uint8, generator=g) for _ in range(3)]
    grids = [(1, view.shape[0] // 16, view.shape[1] // 16) for view in views]
    layout = vision_layout(grids, c.model.vision)
    tokens = sum(h * w for _, h, w in grids) // 4
    positions = torch.arange(P + H).expand(3, 1, -1).clone()
    action_positions = positions[..., P:].clone()
    action_positions[..., rtc_delay:] += c.rtc_rope_gap
    mask = torch.ones(1, 1, H, P + H, dtype=torch.bool)
    mask[0, 0, :rtc_delay, P + rtc_delay:] = False
    dof = torch.ones(1, H, D)
    dof[..., 20:] = 0  # velocity, height and head: not commanded on the desktop robot
    inputs = dict(
        **{f"image_{i}": view for i, view in enumerate(views)},
        vision_positions=layout["positions"], vision_pos_index=layout["pos_index"],
        vision_pos_weight=layout["pos_weight"], vision_cu_seqlens=layout["cu_seqlens"],
        input_ids=torch.randint(0, ROWS, (1, P), generator=g), position_ids=positions[..., :P].clone(),
        image_token_index=torch.arange(2, 2 + tokens), prompt_len=P, prompt_valid=torch.tensor([P]),
        noise=torch.randn(1, H, D, generator=g), dof_mask=dof, dof_mask_all=False,
        padding_action=torch.full((1, H, D), -0.5), action_positions=action_positions, action_mask=mask)
    if rtc_delay:
        inputs["rtc_actions"] = torch.randn(1, H, D, generator=g)
        inputs["inference_delay"] = torch.tensor([rtc_delay])
    return inputs


def _sample(model, inputs):
    with torch.no_grad():
        inputs["image_embeds"] = _run(model, "vision", inputs)["image_embeds"]
        inputs["prompt_kv"] = _run(model, "prefill", inputs)["prompt_kv"]
        return _run(model, "action", inputs)["predict_action_norm"]


def test_the_weight_mapping_loads_every_parameter(tiny, composition):
    assert tiny.load_report.loaded == len(dict(tiny.named_parameters()))
    assert composition.load_report.unused_keys == ()


def test_the_optimized_composition_is_the_default(tiny_optimized):
    assert tiny_optimized.numerics == "optimized"


def test_bf16_vision_uses_the_selected_projection_op(tiny, split_vision_ops):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    qkv_calls = set()

    def record(implementation):
        def call(*args, **kwargs):
            if implementation.op in ("qkv_rope_split", "qkv_rope_epilogue"):
                qkv_calls.add((implementation.op, implementation.backend))
            return implementation.function(*args, **kwargs)

        return call

    with ops.use_ops(split_vision_ops.wrapped(record)):
        model = WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu")
    _run(model, "vision", _inputs(model))
    assert qkv_calls == {("qkv_rope_split", "test-vision")}
    stages = model.capabilities().stage_ops
    assert set(stages["vision"]) & {"qkv_rope_split", "qkv_rope_epilogue"} == {"qkv_rope_split"}


def test_bf16_prefill_uses_the_selected_split_and_layer_norms(tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    registry = ops.OpRegistry()
    for name in ops.registry.names():
        registry.define(ops.registry.spec(name))
    split_ref = registry.spec("gemm_split").reference
    norm_ref = registry.spec("add_zero_centered_rms_norm").reference
    split_calls, bindings, norm_calls = [], [], []

    def split(x, weight, split_size, *, row_scale=None):
        assert row_scale is not None
        split_calls.append(split_size)
        return split_ref(x, weight, split_size, row_scale=row_scale)

    def norm(x, residual, weight, eps):
        pytest.fail("prefill called the unbound residual norm")

    def bind_norm(*, layer_index):
        bindings.append(layer_index)

        def bound(x, residual, weight, eps):
            norm_calls.append(layer_index)
            return norm_ref(x, residual, weight, eps)

        return bound

    norm.bind = bind_norm
    for name, implementation in (("gemm_split", split), ("add_zero_centered_rms_norm", norm)):
        registry.add(name, implementation, backend="test-prefill", platforms=("cpu",),
                     contract=ops.Contract(numerics="bitwise"))
    pins = dict.fromkeys(("gemm_split", "add_zero_centered_rms_norm"), "test-prefill")
    table = registry.build_table(resolve_platform("cpu"), backends=pins, reference_only=True)
    with ops.use_ops(table):
        model = WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu")

    prefill = model.prefill_stack
    assert bindings == list(range(len(prefill.layers)))
    inputs = _inputs(model)
    inputs["image_embeds"] = _run(model, "vision", inputs)["image_embeds"]
    _run(model, "prefill", inputs)
    layer_types = prefill.config.layer_types[:len(prefill.layers)]
    assert split_calls == [prefill.conv_dim] * layer_types.count("linear_attention")
    assert norm_calls == [i for i in range(len(prefill.layers) - 1) for _ in range(2)]
    assert set(pins) <= set(model.capabilities().stage_ops["prefill"])


def test_quantization_selects_only_the_requested_stage(tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        model = WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu",
                                        quantization={"groups": {"prefill": "mxfp8"}})
    declared = model.capabilities().stage_ops
    assert model.prefill_stack.quant == "mxfp8" and model.vision.quant is None
    assert "mxfp8_gemm_epilogue" in declared["prefill"]
    assert not any(op.startswith("mxfp8") for stage in ("vision", "action") for op in declared[stage])
    assert not hasattr(model.prefill_stack.layers[0], "qkv_zba")
    assert model.prefill_stack.layers[0].qkv_zba_q.dtype == torch.float8_e4m3fn


@pytest.mark.parametrize("quantization", [{"default": "nvfp4"}, {"groups": {"action": "mxfp8"}},
                                          {"options": {"mxfp8": {"share_scale_128": False}}}])
def test_incompatible_quantization_is_rejected(tiny, quantization):
    with pytest.raises(ValueError, match="quantization"):
        type(tiny).from_checkpoint(tiny.checkpoint, device="cpu", quantization=quantization)


def test_stages_run_and_are_deterministic(composition):
    inputs = _inputs(composition)
    first = _sample(composition, inputs)
    assert first.shape == (1, H, D) and first.dtype == torch.float32 and torch.isfinite(first).all()
    assert torch.equal(first, _sample(composition, _inputs(composition)))
    assert inputs["image_embeds"].shape == (inputs["image_token_index"].numel(), 64)


def test_rtc_returns_the_pinned_rows_and_changes_the_rest(composition):
    flow = _sample(composition, _inputs(composition))
    inputs = _inputs(composition, rtc_delay=3)
    rtc = _sample(composition, inputs)
    assert torch.equal(rtc[:, :3], inputs["rtc_actions"][:, :3])
    assert not torch.equal(rtc[:, 3:], flow[:, 3:])


def test_uncommanded_dimensions_move_to_the_normalized_zero_action(composition):
    inputs = _inputs(composition)
    out = _sample(composition, inputs)
    times = np.linspace(0, 1, 11, dtype=np.float32) * np.float32(0.999)
    noise, target = inputs["noise"][..., 20:].numpy(), np.float32(-0.5)
    expected = noise.copy()
    for k in range(10):  # z += dt · (padding - noise), as the source's v_padding
        expected = expected + np.float32(times[k + 1] - times[k]) * (target - noise)
    np.testing.assert_allclose(out[..., 20:].numpy(), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["optimized", "mxfp8", "nvfp4"])
@pytest.mark.parametrize("rtc_delay", [0, 3])
def test_optimized_composition_stays_close_to_the_reference(tiny, tiny_optimized, tiny_mxfp8, tiny_nvfp4, rtc_delay,
                                                            name):
    """The same model with other rounding steps (``mxfp8``: also MXFP8 GEMMs in the ViT blocks and the prompt stream,
    ``nvfp4`` NVFP4 GEMMs in the ViT and the prompt stream, whose E4M3 / E2M1 rounding the random layers amplify in
    the K/V; a wrong row order or scale gives errors near 1): each stage from the same inputs, relative error."""
    def relative(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())

    model = {"optimized": tiny_optimized, "mxfp8": tiny_mxfp8, "nvfp4": tiny_nvfp4}[name]
    bounds = {"optimized": (0.05, 0.05), "mxfp8": (0.05, 0.3), "nvfp4": (0.1, 0.4)}[name]  # vision, prefill
    inputs = _inputs(tiny, rtc_delay=rtc_delay)
    with torch.no_grad():
        image = _run(tiny, "vision", inputs)["image_embeds"]
        assert relative(_run(model, "vision", inputs)["image_embeds"], image) < bounds[0]
        inputs["image_embeds"] = image
        kv = _run(tiny, "prefill", inputs)["prompt_kv"]
        assert relative(_run(model, "prefill", inputs)["prompt_kv"], kv) < bounds[1]
        inputs["prompt_kv"] = kv
        out = _run(model, "action", inputs)["predict_action_norm"]
        assert relative(out, _run(tiny, "action", inputs)["predict_action_norm"]) < 0.05


@pytest.mark.parametrize("delay", [0, 3])
def test_prompt_buckets_preserve_valid_tokens_and_rtc(composition, delay):
    from xinfer.engine.cudagraph import warmup_requests

    tiny = composition
    prepared = PreparedRequest(_inputs(tiny, rtc_delay=delay), {"prompt_len_range": (17, 40)})
    variants = warmup_requests(tiny, prepared)
    assert [v.tensors["prompt_len"] for v in variants] == [48, 32]
    expected = _sample(tiny, dict(prepared.tensors))
    for variant in variants:
        x, width = variant.tensors, variant.tensors["prompt_len"]
        assert torch.equal(x["input_ids"][:, :P], prepared.tensors["input_ids"])
        assert x["action_positions"] is prepared.tensors["action_positions"]
        assert not x["action_mask"][..., P:width].any()
        assert torch.equal(x["action_mask"][..., width:], prepared.tensors["action_mask"][..., P:])
        result = _sample(tiny, dict(x))
        torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-4)
        if delay:
            assert torch.equal(result[:, :delay], x["rtc_actions"][:, :delay])
    restored = tiny.pad(variants[0], "prompt", P)
    for name in ("input_ids", "position_ids", "prompt_valid", "action_mask"):
        assert torch.equal(restored.tensors[name], prepared.tensors[name])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warmed_prompt_buckets_replay_without_capture(tiny):
    from xinfer.engine import Engine, EngineConfig
    from xinfer.engine.cudagraph import CUDAGraphConfig, warmup_requests

    platform = resolve_platform("cuda")
    with ops.use_ops(ops.registry.build_table(platform, reference_only=True)):
        model = type(tiny).from_checkpoint(tiny.checkpoint, device=platform.device, numerics="reference")
    engine = Engine(model, platform, EngineConfig(cudagraphs=CUDAGraphConfig(on_miss_after_warmup="error")))
    eager = Engine(model, platform)
    requests = [PreparedRequest(_inputs(model, rtc_delay=d), {"prompt_len_range": (17, 40)}) for d in (0, 3)]
    try:
        engine.warmup(requests)
        warmed = engine.cudagraph_stats()
        assert warmed["prefill"]["graphs"] == 2
        for prepared in requests:
            for variant in warmup_requests(model, prepared):
                expected = eager.run(variant)["predict_action_norm"]
                for _ in range(2):
                    assert torch.equal(engine.run(variant)["predict_action_norm"], expected)
        served = engine.cudagraph_stats()
        for stage in warmed:
            assert served[stage]["captures"] == warmed[stage]["captures"]
            assert served[stage]["eager"] == warmed[stage]["eager"]
    finally:
        engine.shutdown()
        eager.shutdown()


def test_prefill_with_as_many_tokens_as_kv_heads():
    from types import SimpleNamespace

    from xinfer.models.wallx.optimized import OptimizedPrefill
    from xinfer.ops.reference.gemm import qkv_norm_split
    from xinfer.ops.reference.rope import rope_full

    config = SimpleNamespace(hidden_size=8, intermediate_size=8, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=2, rotary_dim=2,
                             linear_heads=(1, 1, 2, 2, 3), layer_types=('full_attention',),
                             full_attention_layers=(0,), rms_norm_eps=1e-6)
    with ops.use_ops(ops.registry.build_table(resolve_platform('cpu'))):
        model = OptimizedPrefill(config).to_empty(device='cpu')
    with torch.no_grad():
        layer = model.layers[0]
        layer.input_norm.zero_()
        layer.q_norm.zero_()
        layer.k_norm.zero_()
        layer.qkv.copy_(torch.arange(layer.qkv.numel()).view_as(layer.qkv) * 0.01)
        h = torch.arange(16, dtype=torch.bfloat16).view(1, 2, 8) * 0.1
        cos, sin = torch.ones(1, 2, 1), torch.zeros(1, 2, 1)
        _, x = model._norm(h, layer.input_norm, 'full_attention')
        q, k, v, _ = qkv_norm_split(model._qkv(x, layer).view(1, 2, -1), layer.q_norm,
                                    layer.k_norm, 4, 2, 2, 1e-6)
        _, k = rope_full(q, k, cos, sin, 2)
        assert not torch.equal(v, v.transpose(1, 2))
        cache = torch.empty(1, 2, 1, 2, 2, 2, dtype=torch.bfloat16)
        model(h, cos, sin, cache, torch.ones(2))
    assert torch.equal(cache[0, 0], k.transpose(1, 2))
    assert torch.equal(cache[0, 1], v.transpose(1, 2))


@pytest.mark.parametrize("device_arg,quant", [
    ("cpu", "hifloat8"),
    ("cuda", "hifloat8"),
    ("rpu", "hifloat8"),
    ("cpu", {"groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"}}),
])
def test_hifloat8_non_npu_rejected(tiny, device_arg, quant):
    with pytest.raises(ValueError, match="Ascend-exclusive|quantization"):
        type(tiny).from_checkpoint(tiny.checkpoint, device=device_arg, quantization=quant)


@pytest.mark.parametrize("quantize_attention,quantize_gdn,quantize_alpha_beta,quantize_action_head", [
    (False, False, False, False),
    (True, True, True, True),
])
def test_hifloat8_tiny_optimized_and_reference(
    tiny, quantize_attention, quantize_gdn, quantize_alpha_beta, quantize_action_head
):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    table = ops.registry.build_table(resolve_platform("cpu"))
    quant = {
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "options": {
            "hifloat8": {
                "granularity": "per_tensor",
                "quantize_attention": quantize_attention,
                "quantize_gdn": quantize_gdn,
                "quantize_alpha_beta": quantize_alpha_beta,
                "quantize_action_head": quantize_action_head,
                "allow_cpu": True,
            }
        },
    }
    with ops.use_ops(table):
        opt = WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu", quantization=quant)
        ref = WallOSS10Nano.from_checkpoint(
            tiny.checkpoint, device="cpu", numerics="reference", quantization="hifloat8"
        )

    assert opt.quantization == "hifloat8" and ref.quantization == "hifloat8"
    assert opt.load_report.unused_keys == ()
    assert opt.vision.quant == "hifloat8" and opt.prefill_stack.quant == "hifloat8" and opt.action.quant == "hifloat8"
    assert opt.action.layers[0].down_t_scales.shape == (1,)

    inputs_opt = _inputs(opt)
    out_opt = _sample(opt, inputs_opt)
    out_ref = _sample(ref, _inputs(ref))
    assert out_opt.shape == (1, H, D) and torch.isfinite(out_opt).all()
    assert out_ref.shape == (1, H, D) and torch.isfinite(out_ref).all()
    assert torch.equal(out_opt, _sample(opt, _inputs(opt)))

    # Compare against BF16 reference stage-by-stage
    def relative(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())

    base_inputs = _inputs(tiny)
    with torch.no_grad():
        img_bf16 = _run(tiny, "vision", base_inputs)["image_embeds"]
        assert relative(_run(opt, "vision", base_inputs)["image_embeds"], img_bf16) < 0.25
        base_inputs["image_embeds"] = img_bf16
        kv_bf16 = _run(tiny, "prefill", base_inputs)["prompt_kv"]
        assert relative(_run(opt, "prefill", base_inputs)["prompt_kv"], kv_bf16) < 0.35
        base_inputs["prompt_kv"] = kv_bf16
        act_bf16 = _run(tiny, "action", base_inputs)["predict_action_norm"]
        assert relative(_run(opt, "action", base_inputs)["predict_action_norm"], act_bf16) < 0.15


def test_hifloat8_prequantized_checkpoint_and_policy_forwarding(tmp_path, tiny, monkeypatch):
    from safetensors.torch import load_file, save_file
    from xinfer.loader import SafetensorsCheckpoint
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
    from xinfer.entrypoints.policy import Policy

    # Copy checkpoint config/tokenizer files into tmp_path
    ckpt_dir = tmp_path / "hf8_ckpt"
    ckpt_dir.mkdir()
    for p in Path(tiny.checkpoint).iterdir():
        if p.is_file() and p.name != "model.safetensors":
            (ckpt_dir / p.name).write_bytes(p.read_bytes())

    raw = SafetensorsCheckpoint(tiny.checkpoint)
    tensors = {}
    quantized_keys = []
    # Export all 2D weight tensors in model.safetensors as per-tensor HiFloat8 (except embed_tokens)
    for k in raw.keys():
        t = raw.get(k)
        skip = (
            "embed_tokens" in k
            or "pos_embed" in k
            or "action_processor." in k
            or "patch_embed" in k
            or "layernorm_action" in k
            or "norm_action" in k
        )
        if t.ndim == 2 and k.endswith(".weight") and not skip:
            q, s = ref_hf8.quantize_weight(t.to(torch.bfloat16), granularity="per_tensor")
            tensors[f"{k}.weight_q"] = q
            tensors[f"{k}.weight_scale"] = s
            quantized_keys.append(k)
        else:
            tensors[k] = t
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    qcfg = {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "calibration_method": "direct_convert",
        "granularity": "per_tensor",
        "act_quant": "dynamic_per_token",
        "weight_scale_mode": "per_tensor",
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "quantized_keys": quantized_keys,
    }
    (ckpt_dir / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")

    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        model = WallOSS10Nano.from_checkpoint(
            ckpt_dir,
            device="cpu",
            quantization={"groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
                          "options": {"hifloat8": {"allow_cpu": True}}},
        )
        ref_model = WallOSS10Nano.from_checkpoint(
            ckpt_dir,
            device="cpu",
            numerics="reference",
            quantization={"groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
                          "options": {"hifloat8": {"allow_cpu": True}}},
        )
    assert model.quantization == "hifloat8"
    assert model.load_report.unused_keys == ()
    assert model.action.layers[0].down_t_q.shape[0] == model.config.model.action_hidden_size
    assert model.action.layers[0].down_t_scales.shape == (1,)
    out = _sample(model, _inputs(model))
    assert out.shape == (1, H, D) and torch.isfinite(out).all()

    fc1_ref = ref_model.vision.merger.fc1
    assert ref_model.numerics == "reference" and fc1_ref.quant.name == "bf16"
    assert hasattr(fc1_ref, "weight") and not hasattr(fc1_ref, "weight_q")
    assert fc1_ref.weight.dtype == torch.bfloat16 and torch.isfinite(fc1_ref.weight).all()
    ckpt_tensors = load_file(str(ckpt_dir / "model.safetensors"))
    mk = "model.visual.merger.linear_fc1.weight"
    expected_fc1 = ref_hf8.dequantize(
        ckpt_tensors[f"{mk}.weight_q"], ckpt_tensors[f"{mk}.weight_scale"]
    ).to(torch.bfloat16)
    assert torch.equal(fc1_ref.weight, expected_fc1)
    with ops.use_ops(table):
        out_ref = _sample(ref_model, _inputs(ref_model))
        vis_ref = _run(ref_model, "vision", _inputs(ref_model))["image_embeds"]
    assert out_ref.shape == (1, H, D) and torch.isfinite(out_ref).all()
    assert torch.isfinite(vis_ref).all()

    class _DummyProc:
        def close(self):
            pass

        def __call__(self, *args, **kwargs):
            return {}

    monkeypatch.setattr(WallOSS10Nano, "input_processor", lambda self: _DummyProc())
    monkeypatch.setattr(WallOSS10Nano, "output_processor", lambda self: _DummyProc())
    policy = Policy(
        "wall-oss-1.0-nano",
        str(ckpt_dir),
        device="cpu",
        quantization_config=str(ckpt_dir / "quantization_config.json"),
        numerics="reference",
    )
    try:
        assert policy.model.quantization == "hifloat8"
        assert isinstance(policy.model.quantization, str)
        assert hasattr(policy.model.vision.merger.fc1, "weight")
        assert policy.model.vision.merger.fc1.weight.shape == fc1_ref.weight.shape
        with ops.use_ops(table):
            out_pol = _sample(policy.model, _inputs(policy.model))
        assert out_pol.shape == (1, H, D) and torch.isfinite(out_pol).all()
    finally:
        policy.engine.shutdown()


def test_hifloat8_layer_granularities_static_action_head_and_qkvz_scale_lookup(tiny, monkeypatch):
    from xinfer.models.layers.quantization.hifloat8 import HiFloat8
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    table = ops.registry.build_table(resolve_platform("cpu"))
    overrides = {
        "vision.blocks.0.proj_weight": {"activation": "per_token", "weight": "per_channel"},
        "prefill_stack.layers.1.o": {"activation": "per_token"},
        "action.layers.0.down_t": {"activation": "per_token"},
        "action.flow_head.proj_back": {"activation": "per_token"},
    }
    quant = {
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "options": {
            "hifloat8": {
                "granularity": "per_tensor",
                "quantize_action_head": True,
                "layer_granularities": overrides,
                "allow_cpu": True,
            }
        },
    }
    with ops.use_ops(table):
        opt = WallOSS10Nano.from_checkpoint(tiny.checkpoint, device="cpu", quantization=quant)

    # Weight granularity override applied cleanly
    assert opt.vision.blocks[0].proj_weight_scales.shape[0] > 1
    assert opt.vision.blocks[0].fc1_weight_scales.shape == (1,)

    # Spy on hifloat8_quantize per_tensor flags during runtime forward across all 3 stages
    seen_pt = []
    orig_q = table.hifloat8_quantize

    def tracked_quantize(x, *, scale=None, per_tensor=False):
        seen_pt.append((tuple(x.shape), bool(per_tensor)))
        return orig_q(x, scale=scale, per_tensor=per_tensor)

    monkeypatch.setattr(table, "hifloat8_quantize", tracked_quantize)
    with ops.use_ops(table):
        out = _sample(opt, _inputs(opt))
    assert out.shape == (1, H, D) and torch.isfinite(out).all()
    assert any(not pt for _, pt in seen_pt)
    assert any(pt for _, pt in seen_pt)

    # qkv_z vs qkv_zba static act_scale cross-fallback with quantize_alpha_beta=False
    opt.prefill_stack.act_quant = "static"
    layer0 = opt.prefill_stack.layers[0]
    s_qkvz = torch.tensor([0.25], dtype=torch.float32)
    layer0.register_buffer("qkv_zba_act_scale", s_qkvz, persistent=False)
    kw_qkvz = opt.prefill_stack._scale_kw(layer0, "qkv_z", layer_prefix="prefill_stack.layers.0.qkv_z")
    assert kw_qkvz["scale"] is s_qkvz and kw_qkvz["per_tensor"] is True
    delattr(layer0, "qkv_zba_act_scale")
    layer0.register_buffer("qkv_z_act_scale", s_qkvz, persistent=False)
    kw_zba = opt.prefill_stack._scale_kw(layer0, "qkv_zba", layer_prefix="prefill_stack.layers.0.qkv_zba")
    assert kw_zba["scale"] is s_qkvz

    # OptimizedAction static act_scale check on quantize_action_head
    opt.action.act_quant = "static"
    with pytest.raises(ValueError, match="w1_act_scale"):
        opt.action._scale_kw(opt.action, "w1", layer_prefix="action.flow_head.w1")
    for lyr in opt.action.layers:
        for attr in ("qkv", "o_t", "gate_up", "down_t"):
            if hasattr(lyr, f"{attr}_q"):
                lyr.register_buffer(f"{attr}_act_scale", torch.tensor([0.25], dtype=torch.float32), persistent=False)
    s_w1 = torch.tensor([0.25], dtype=torch.float32)
    s_pb = torch.tensor([0.125], dtype=torch.float32)
    opt.action.register_buffer("w1_act_scale", s_w1, persistent=False)
    opt.action.register_buffer("proj_back_act_scale", s_pb, persistent=False)
    seen_action_calls = []

    orig_gated_q = table.hifloat8_gated_residual_modulated_rms_norm_quantize

    def track_action_q(x, *, scale=None, per_tensor=False):
        seen_action_calls.append((tuple(x.shape), scale, bool(per_tensor)))
        return orig_q(x, scale=scale, per_tensor=per_tensor)

    def track_action_gated_q(residual, branch, branch_gate, modulation, eps, *,
                             pinned_modulation=None, pinned_rows=None, scale=None, per_tensor=False):
        seen_action_calls.append((tuple(residual.reshape(-1, residual.shape[-1]).shape), scale, bool(per_tensor)))
        return orig_gated_q(
            residual, branch, branch_gate, modulation, eps,
            pinned_modulation=pinned_modulation, pinned_rows=pinned_rows, scale=scale, per_tensor=per_tensor,
        )

    monkeypatch.setattr(table, "hifloat8_quantize", track_action_q)
    monkeypatch.setattr(table, "hifloat8_gated_residual_modulated_rms_norm_quantize", track_action_gated_q)
    act_inputs = _inputs(opt)
    mcfg = opt.config.model
    act_inputs["prompt_kv"] = torch.zeros(
        len(mcfg.full_attention_layers), 2, 1, mcfg.num_key_value_heads,
        act_inputs["action_mask"].shape[-1] - H, mcfg.head_dim, dtype=torch.bfloat16,
    )
    with ops.use_ops(table):
        act_out = _run(opt, "action", act_inputs)["predict_action_norm"]
    assert torch.isfinite(act_out).all()
    assert any(s is s_w1 and pt for _, s, pt in seen_action_calls)
    assert any(s is s_pb and not pt for _, s, pt in seen_action_calls)

    # _StageQuant-compatible HiFloat8 methods honor per_tensor, static act_scale, and layer_granularities
    with ops.use_ops(table):
        s_tok = torch.tensor([0.25], dtype=torch.float32)
        method_static = HiFloat8(
            granularity="per_tensor",
            act_quant="static",
            act_scales={
                "vision.blocks.0.attn.qkv": s_tok,
                "vision.blocks.0.norm1": s_tok,
            },
            allow_cpu=True,
        )
        w = torch.randn(64, 64, dtype=torch.bfloat16)
        wq, ws = method_static.quantize_weight(w, prefix="vision.blocks.0.attn.qkv")
        assert ws.shape == (1,)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        aq, as_ = method_static.quantize_activation(x, prefix="vision.blocks.0.attn.qkv")
        assert torch.equal(as_, s_tok)
        nw = torch.ones(64, dtype=torch.bfloat16)
        _, n_s = method_static.rmsnorm_quantize(x, nw, 1e-6, prefix="vision.blocks.0.norm1")
        assert torch.equal(n_s, s_tok)
        y = method_static.gemm_epilogue((aq, as_), (wq, ws), prefix="vision.blocks.0.attn.qkv")
        assert y.shape == (4, 64) and torch.isfinite(y).all()

        method_dyn = HiFloat8(
            granularity="per_tensor",
            act_quant="dynamic",
            layer_granularities={"vision.blocks.0.attn.proj": {"activation": "per_token"}},
            allow_cpu=True,
        )
        _, as_pt = method_dyn.quantize_activation(x, prefix="vision.blocks.0.attn.qkv")
        assert as_pt.shape == (1,)
        _, as_tok = method_dyn.quantize_activation(x, prefix="vision.blocks.0.attn.proj")
        assert as_tok.shape == (4,)


def _write_nano_hf8_ckpt(tiny, dst_dir: Path, *, qab: bool = True, qah: bool = False, static_act: bool = False) -> Path:
    from safetensors.torch import save_file
    from xinfer.loader import SafetensorsCheckpoint

    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in Path(tiny.checkpoint).iterdir():
        if p.is_file() and p.name != "model.safetensors":
            (dst_dir / p.name).write_bytes(p.read_bytes())
    raw = SafetensorsCheckpoint(tiny.checkpoint)
    tensors, quantized_keys = {}, []
    for k in raw.keys():
        t = raw.get(k)
        skip = (
            t.ndim != 2 or not k.endswith(".weight")
            or "embed_tokens" in k or "pos_embed" in k
            or "patch_embed" in k or "layernorm_action" in k or "norm_action" in k
            or (not qab and ("linear_attn.in_proj_b" in k or "linear_attn.in_proj_a" in k))
        )
        if "action_processor." in k:
            is_head_linear = k.endswith(("action_processor.w1.weight", "action_processor.action_proj_back.weight"))
            if not (qah and is_head_linear):
                skip = True
        if not skip:
            q, s = ref_hf8.quantize_weight(t.to(torch.bfloat16), granularity="per_tensor")
            tensors[f"{k}.weight_q"] = q
            tensors[f"{k}.weight_scale"] = s
            if static_act:
                tensors[f"{k}.act_scale"] = torch.tensor([0.1], dtype=torch.float32)
            quantized_keys.append(k)
        else:
            tensors[k] = t
    save_file(tensors, str(dst_dir / "model.safetensors"))
    qcfg = {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "calibration_method": "direct_convert",
        "granularity": "per_tensor",
        "act_quant": "static_per_tensor" if static_act else "dynamic_per_token",
        "weight_scale_mode": "per_tensor",
        "quantize_alpha_beta": qab,
        "quantize_action_head": qah,
        "groups": {
            "vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8",
            "action_head": "hifloat8" if qah else "bf16",
        },
        "quantized_keys": quantized_keys,
    }
    (dst_dir / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
    return dst_dir


def test_hifloat8_reference_prequantized_merger_and_module_exclusions(tmp_path, tiny):
    from safetensors.torch import load_file
    from xinfer.loader import SafetensorsCheckpoint
    from xinfer.models.layers.basic import Linear
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    ckpt_dir = _write_nano_hf8_ckpt(tiny, tmp_path / "preq_full", qab=True, qah=False)
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        ref_model = WallOSS10Nano.from_checkpoint(
            ckpt_dir, device="cpu", numerics="reference", quantization="hifloat8"
        )
    fc1 = ref_model.vision.merger.fc1
    mk = "model.visual.merger.linear_fc1.weight"
    raw_orig = SafetensorsCheckpoint(tiny.checkpoint)
    assert fc1.quant.name == "bf16" and hasattr(fc1, "weight") and not hasattr(fc1, "weight_q")
    assert fc1.weight.dtype == torch.bfloat16 and tuple(fc1.weight.shape) == tuple(raw_orig.shape(mk))
    saved = load_file(str(ckpt_dir / "model.safetensors"))
    want_w = ref_hf8.dequantize(saved[f"{mk}.weight_q"], saved[f"{mk}.weight_scale"]).to(torch.bfloat16)
    assert torch.equal(fc1.weight, want_w)
    with ops.use_ops(table):
        vis = _run(ref_model, "vision", _inputs(ref_model))["image_embeds"]
        out = _sample(ref_model, _inputs(ref_model))
    assert torch.isfinite(vis).all() and out.shape == (1, H, D) and torch.isfinite(out).all()

    for qab, qah in ((False, False), (True, True)):
        quant = {
            "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
            "options": {
                "hifloat8": {
                    "allow_cpu": True, "quantize_alpha_beta": qab, "quantize_action_head": qah,
                }
            },
        }
        with ops.use_ops(table):
            m = WallOSS10Nano.from_checkpoint(
                tiny.checkpoint, device="cpu", numerics="reference", quantization=quant
            )
        in_a = m.get_submodule("prefill_layers.0.mixer.in_a")
        in_b = m.get_submodule("prefill_layers.0.mixer.in_b")
        assert in_a.quant.name == in_b.quant.name == ("hifloat8" if qab else "bf16")
        for mod_name in (
            "flow_head.time_mlp_in", "flow_head.time_mlp_out", "action_layers.0.input_norm.dense", "action_norm.dense",
        ):
            sub = m.get_submodule(mod_name)
            assert sub.quant.name == "bf16" and sub.weight is not None, mod_name
        w1 = m.get_submodule("flow_head.w1")
        assert w1.quant.name == ("hifloat8" if qah else "bf16")
        for mod_name, mod in m.named_modules():
            if isinstance(mod, Linear) and mod.quant.name == "bf16":
                assert getattr(mod, "weight", None) is not None, mod_name


def test_hifloat8_reference_static_act_scales_dict_and_per_layer_missing_names(tiny):
    from xinfer.models.layers.basic import Linear
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        shell = WallOSS10Nano(
            WallOSS10NanoConfig.load(tiny.checkpoint), tiny.checkpoint, embedding_rows=ROWS, numerics="reference"
        )
    s_val = torch.tensor([0.05], dtype=torch.float32)
    all_scales = {
        name: s_val for name, mod in shell.named_modules() if isinstance(mod, Linear)
    }
    groups = {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"}

    with ops.use_ops(table), pytest.raises(ValueError, match="act_scale") as exc_info:
        WallOSS10Nano.from_checkpoint(
            tiny.checkpoint, device="cpu", numerics="reference",
            quantization={"groups": groups, "options": {"hifloat8": {
                "act_quant": "static", "allow_cpu": True, "act_scales": {"vision.blocks.0.qkv": s_val},
            }}},
        )
    assert "vision.blocks." in str(exc_info.value)

    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(
            tiny.checkpoint, device="cpu", numerics="reference",
            quantization={"groups": groups, "options": {"hifloat8": {
                "act_quant": "static", "allow_cpu": True, "act_scales": all_scales,
            }}},
        )
        out = _sample(m, _inputs(m))
    assert out.shape == (1, H, D) and torch.isfinite(out).all()


def test_hifloat8_prequantized_qab_layout_and_qah_static_guard(tmp_path, tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    table = ops.registry.build_table(resolve_platform("cpu"))
    part_dir = _write_nano_hf8_ckpt(tiny, tmp_path / "preq_partial", qab=False, qah=False)
    full_dir = _write_nano_hf8_ckpt(tiny, tmp_path / "preq_full_qab", qab=True, qah=False)
    static_dir = _write_nano_hf8_ckpt(tiny, tmp_path / "preq_static_head_bf16", qab=True, qah=False, static_act=True)

    with ops.use_ops(table):
        m_part = WallOSS10Nano.from_checkpoint(
            part_dir, device="cpu", quantization={"options": {"hifloat8": {"allow_cpu": True}}}
        )
    assert m_part.quant_config.options["hifloat8"]["quantize_alpha_beta"] is False
    with ops.use_ops(table):
        out_part = _sample(m_part, _inputs(m_part))
    assert out_part.shape == (1, H, D) and torch.isfinite(out_part).all()

    with ops.use_ops(table):
        with pytest.raises(ValueError, match="quantize_alpha_beta=True") as exc_info:
            WallOSS10Nano.from_checkpoint(
                part_dir, device="cpu",
                quantization={"options": {"hifloat8": {"allow_cpu": True, "quantize_alpha_beta": True}}},
            )
        with pytest.raises(ValueError, match="quantize_alpha_beta=False"):
            WallOSS10Nano.from_checkpoint(
                full_dir, device="cpu",
                quantization={"options": {"hifloat8": {"allow_cpu": True, "quantize_alpha_beta": False}}},
            )
        with pytest.raises(ValueError, match="act_scale"):
            WallOSS10Nano.from_checkpoint(
                static_dir, device="cpu",
                quantization={"options": {"hifloat8": {"allow_cpu": True, "quantize_action_head": True}}},
            )
    assert "quantize_alpha_beta=False" in str(exc_info.value)


def test_hifloat8_static_ckpt_act_quant_dynamic_override_ignores_static_scale(tmp_path, tiny):
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    static_dir = _write_nano_hf8_ckpt(tiny, tmp_path / "preq_static_dyn_override", qab=True, qah=False, static_act=True)
    table = ops.registry.build_table(resolve_platform("cpu"))
    groups = {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"}
    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(
            static_dir, device="cpu", numerics="reference",
            quantization={"groups": groups, "options": {"hifloat8": {"act_quant": "dynamic", "allow_cpu": True}}},
        )
        fc = m.get_submodule("vision.blocks.0.qkv")
        assert fc.quant.act_quant == "dynamic" and hasattr(fc, "act_scale")
        assert fc.quant._static_scale_for("vision.blocks.0.qkv", getattr(fc, "act_scale", None)) is None
        assert fc.quant._act_scale(fc) is None
        x = torch.randn(4, fc.in_features, dtype=torch.bfloat16)
        _, s_dyn = fc.quant.quantize_activation(x)
        _, s_ref = ref_hf8.quantize(x, scale=None, per_tensor=True)
        assert torch.allclose(s_dyn, s_ref)
        out = _sample(m, _inputs(m))
    assert out.shape == (1, H, D) and torch.isfinite(out).all()


def test_hifloat8_vision_attention_decoupled_default_and_opt_in(tiny):
    """perf-f3: quantize_attention=True keeps Vision on BF16 segment_attention unless vision opt-in is set."""
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    table = ops.registry.build_table(resolve_platform("cpu"))
    base_groups = {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"}
    with ops.use_ops(table):
        opt = WallOSS10Nano.from_checkpoint(
            tiny.checkpoint, device="cpu",
            quantization={"groups": base_groups, "options": {"hifloat8": {
                "quantize_attention": True, "allow_cpu": True,
            }}},
        )
        opt_vis = WallOSS10Nano.from_checkpoint(
            tiny.checkpoint, device="cpu",
            quantization={"groups": base_groups, "options": {"hifloat8": {
                "quantize_attention": True, "quantize_vision_attention": True, "allow_cpu": True,
            }}},
        )

    assert opt.vision.quantize_attention is True
    assert opt.vision.quantize_vision_attention is False
    vis_ops = opt.capabilities().stage_ops["vision"]
    assert "segment_attention" in vis_ops and "hifloat8_segment_attention" not in vis_ops
    # Prefill and Action still follow quantize_attention=True (use prefill_stack module, not prefill method).
    assert opt.prefill_stack.quantize_attention is True and opt.action.quantize_attention is True
    assert "hifloat8_gated_causal_attention" in opt.capabilities().stage_ops["prefill"]
    assert "hifloat8_gated_kvcache_attention" in opt.capabilities().stage_ops["action"]

    assert opt_vis.vision.quantize_vision_attention is True
    assert "hifloat8_segment_attention" in opt_vis.capabilities().stage_ops["vision"]
    with ops.use_ops(table):
        out_vis = _sample(opt_vis, _inputs(opt_vis))
    assert out_vis.shape == (1, H, D) and torch.isfinite(out_vis).all()


def test_hifloat8_static_action_attention_off_uses_bf16_attn_and_o_t_scale(tmp_path, tiny, monkeypatch):
    """perf-f6: quantize_action_attention=False selects BF16 cache attention with static o_t scale, not KV requant."""
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    static_dir = _write_nano_hf8_ckpt(
        tiny, tmp_path / "static_action_off", qab=True, qah=False, static_act=True
    )
    table = ops.registry.build_table(resolve_platform("cpu"))
    assert hasattr(table, "gated_kvcache_attention") and hasattr(table, "hifloat8_gated_kvcache_attention")

    orig_bf16_attn = table.gated_kvcache_attention
    orig_hf8_attn = table.hifloat8_gated_kvcache_attention
    counts = {"bf16": 0, "hf8": 0}

    def track_bf16(*args, **kwargs):
        counts["bf16"] += 1
        return orig_bf16_attn(*args, **kwargs)

    def track_hf8(*args, **kwargs):
        counts["hf8"] += 1
        return orig_hf8_attn(*args, **kwargs)

    monkeypatch.setattr(table, "gated_kvcache_attention", track_bf16)
    monkeypatch.setattr(table, "hifloat8_gated_kvcache_attention", track_hf8)

    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(
            static_dir, device="cpu", numerics="optimized",
            quantization={"options": {"hifloat8": {
                "allow_cpu": True, "quantize_attention": True, "quantize_action_attention": False,
            }}},
        )
    assert m.action.quantize_action_attention is False
    assert m.action.quantize_attention is False
    assert "gated_kvcache_attention" in m.action.stage_ops
    assert "hifloat8_gated_kvcache_attention" not in m.action.stage_ops
    # Action override must not leak into prefill attention switch.
    assert m.prefill_stack.quantize_attention is True

    with ops.use_ops(table):
        out = _sample(m, _inputs(m))
    assert out.shape == (1, H, D) and torch.isfinite(out).all()
    assert counts["bf16"] > 0 and counts["hf8"] == 0

    # Static o_t scale lookup on a real full-attention layer (index 0 is linear_attention in tiny config).
    fi = m.config.model.full_attention_layers[0]
    layer0 = m.action.layers[fi]
    kw = m.action._scale_kw(layer0, "o_t", layer_prefix=f"action.layers.{fi}.o_t")
    assert torch.is_tensor(kw["scale"]) and kw["per_tensor"] is True


def test_hifloat8_static_partial_qab_false_both_numerics_forward(tmp_path, tiny):
    """nano-f9: static partial prequant ckpt with BF16 in_a/in_b preserved runs in reference and optimized numerics."""
    from xinfer.loader import SafetensorsCheckpoint
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    static_dir = _write_nano_hf8_ckpt(
        tiny, tmp_path / "partial_static_qab0", qab=False, qah=False, static_act=True
    )
    ck = SafetensorsCheckpoint(static_dir)
    ck_keys = set(ck.keys())
    ab_bf16_keys = [
        k for k in ck_keys
        if k.endswith((".in_proj_a.weight", ".in_proj_b.weight")) and not k.endswith(".weight_q")
    ]
    assert ab_bf16_keys, "in_proj_a/in_proj_b BF16 weights must remain in partial static export"
    for k in ab_bf16_keys:
        assert f"{k}.weight_q" not in ck_keys

    table = ops.registry.build_table(resolve_platform("cpu"))
    for numerics in ("reference", "optimized"):
        with ops.use_ops(table):
            m = WallOSS10Nano.from_checkpoint(
                static_dir, device="cpu", numerics=numerics,
                quantization={"options": {"hifloat8": {"allow_cpu": True}}},
            )
            assert m.quant_config.options["hifloat8"]["act_quant"] == "static"
            assert m.quant_config.options["hifloat8"]["quantize_alpha_beta"] is False
            if numerics == "reference":
                in_a = m.get_submodule("prefill_layers.0.mixer.in_a")
                assert in_a.quant.name == "bf16"
            out = _sample(m, _inputs(m))
        assert out.shape == (1, H, D) and torch.isfinite(out).all()


def test_hifloat8_dynamic_per_token_prequant_activation_scale_shape(tmp_path, tiny, monkeypatch):
    """nano-f9: act_quant='dynamic_per_token' exported ckpt quantizes activations per token (scale shape [M])."""
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    dyn_dir = _write_nano_hf8_ckpt(
        tiny, tmp_path / "dyn_token_scales", qab=True, qah=False, static_act=False
    )
    table = ops.registry.build_table(resolve_platform("cpu"))
    orig_q = table.hifloat8_quantize
    records: list[tuple[bool, int, tuple[int, ...]]] = []

    def spy_q(x, *, scale=None, per_tensor=False):
        q, s = orig_q(x, scale=scale, per_tensor=per_tensor)
        records.append((bool(per_tensor), int(x.reshape(-1, x.shape[-1]).shape[0]), tuple(s.shape)))
        return q, s

    monkeypatch.setattr(table, "hifloat8_quantize", spy_q)
    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(dyn_dir, device="cpu", numerics="reference", quantization="hifloat8")
        assert m.quant_config.options["hifloat8"]["act_quant"] == "dynamic"

        fc = m.get_submodule("vision.blocks.0.qkv")
        records.clear()
        rows_probe = 7
        _ = fc(torch.randn(rows_probe, fc.in_features, dtype=torch.bfloat16))
        dyn_recs = [r for r in records if not r[0]]
        assert dyn_recs, f"expected per-token dynamic activation quantize calls, got {records}"
        for _, rows, s_shape in dyn_recs:
            assert s_shape == (rows,) and s_shape != (1,), f"expected [{rows}] scale, got {s_shape}"
        assert (rows_probe,) in [s_shape for _, _, s_shape in dyn_recs]

        records.clear()
        out = _sample(m, _inputs(m))
        assert out.shape == (1, H, D) and torch.isfinite(out).all()
        fwd_dyn = [r for r in records if not r[0]]
        assert any(rows > 1 for _, rows, _ in fwd_dyn)
        for _, rows, s_shape in fwd_dyn:
            assert s_shape == (rows,)

