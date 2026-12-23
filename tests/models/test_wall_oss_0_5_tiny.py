"""WALL-OSS-0.5 structure on a tiny random checkpoint (CPU, FP32 numerics not checked).

Checks the weight mapping is complete, the three stages run through the
engine, the stage split equals a joint prefill+action forward, and RTC
pinning returns the pinned actions exactly.
"""

import base64
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file

from xinfer import ops
from xinfer.engine import Engine
from xinfer.engine.cudagraph import warmup_requests
from xinfer.engine.executor import run_stage
from xinfer.models.interface import DeviceImage, PreparedRequest
from xinfer.platforms import resolve_platform

DOF = {
    "follow_left_ee_cartesian_pos_relative": 3, "follow_left_ee_rotation_6D_relative": 6,
    "follow_left_gripper": 1, "follow_right_ee_cartesian_pos_relative": 3,
    "follow_right_ee_rotation_6D_relative": 6, "follow_right_gripper": 1,
    "velocity_decomposed": 3, "height": 1, "head_actions": 2,
}
AGENT = {k.replace("_relative", ""): v for k, v in DOF.items()}
ROWS, IMAGE_TOKEN, H, D = 300, 250, 16, 26


def _config(root: Path):
    cj = {
        "model_type": "qwen2_5_vl", "num_experts": 2, "attention_moe": True, "mlp_moe": True, "norm_moe": True,
        "hidden_act": "silu", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]}, "vocab_size": ROWS,
        "image_token_id": IMAGE_TOKEN, "vision_start_token_id": 251, "vision_end_token_id": 252,
        "experts": [{"hidden_size": 64, "intermediate_size": 96}, {"hidden_size": 32, "intermediate_size": 48}],
        "vision_config": {"depth": 2, "hidden_size": 32, "intermediate_size": 40, "num_heads": 2,
                          "in_chans": 3, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
                          "window_size": 112, "out_hidden_size": 64, "fullatt_block_indexes": [1],
                          "hidden_act": "silu"},
    }
    cy = {"model_type": "qwen2_5", "dof_config": DOF, "agent_pos_config": AGENT,
          "use_state_string_representation": True, "use_per_token_tau": True, "rtc_rope_gap": 10,
          "rtc_train": {"max_delay": 8}, "data": {"action_horizon_flow": H, "resolution": {}}}
    (root / "config.json").write_text(json.dumps(cj))
    (root / "config.yml").write_text(yaml.safe_dump(cy))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from xinfer.models.wall_oss_0_5.config import WallOSS05Config
    from xinfer.models.wall_oss_0_5.model import WallOSS05, weight_mapping

    root = tmp_path_factory.mktemp("wall-oss-0.5")
    _config(root)
    table = ops.registry.build_table(resolve_platform("cpu"))
    torch.manual_seed(0)
    with ops.use_ops(table):
        shell = WallOSS05(WallOSS05Config.load(root), root, embedding_rows=ROWS, numerics="reference")
        targets = dict(shell.named_parameters())
        tensors = {}
        for name, source in weight_mapping(shell).items():
            shape = tuple(targets[name].shape)
            if source.keys[0] == "visual.patch_embed.proj.weight":
                shape = (shape[0], 3, 2, 14, 14)
            tensors[source.keys[0]] = torch.randn(shape) * 0.2
        tensors["model.embed_tokens.weight"] = torch.randn(ROWS, 64) * 0.2
        save_file(tensors, str(root / "model.safetensors"))
        stats = {"min.ex_normal": torch.randn(H, D), "delta.ex_normal": torch.rand(H, D) + 0.5}
        torch.save(stats, root / "normalizer_action.pth")
        model = WallOSS05.from_checkpoint(root, device="cpu", processing={"prompt_bucket": 0}, numerics="reference")
    model.root = root
    return model


@pytest.fixture(scope="module")
def tiny_optimized(tiny):
    """The optimized composition (the default) on its operators' torch references."""
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        model = WallOSS05.from_checkpoint(tiny.root, device="cpu", processing={"prompt_bucket": 0})
    model.root = tiny.root
    return model


@pytest.fixture(params=["reference", "optimized"])
def composition(request, tiny, tiny_optimized):
    return {"reference": tiny, "optimized": tiny_optimized}[request.param]


def _request(model, delay=0, rtc_rows=0, seed=1):
    from xinfer.models.layers.vision.qwen2_5_vit import vision_layout
    from xinfer.models.wall_oss_0_5.model import vision_config

    g = torch.Generator().manual_seed(seed)
    grids = [(1, 4, 4)]
    text = torch.randint(0, 200, (12,), generator=g)
    token_ids = torch.cat([text[:5], torch.full((4,), IMAGE_TOKEN), text[5:], torch.full((H,), 210)])[None]
    positions = torch.arange(token_ids.shape[1]).expand(3, 1, -1).clone()
    layout = vision_layout(grids, vision_config(model.config))
    tensors = dict(
        input_ids=token_ids, position_ids=positions,
        image_0=torch.randint(0, 256, (56, 56, 3), dtype=torch.uint8, generator=g),
        dof_mask=torch.ones(1, H, D, dtype=torch.float64), padding_action=torch.zeros(1, H, D),
        noise=torch.randn(1, H, D, generator=g), inference_delay=torch.tensor([delay]), num_steps=5,
        prompt_len=token_ids.shape[1] - H, action_position_base=torch.tensor([int(positions[0, 0, -H])]),
        image_token_index=torch.arange(5, 9), dof_mask_all=False,
        vision_positions=layout["positions"], vision_window_index=layout["window_index"],
        vision_reverse_index=layout["reverse_index"], vision_cu_window=layout["cu_window"],
        vision_cu_full=layout["cu_full"],
    )
    tensors["dof_mask"][..., 20:] = 0
    if rtc_rows:
        tensors["rtc_actions"] = torch.randn(1, rtc_rows, D, generator=g)
    return PreparedRequest(tensors)


def test_all_checkpoint_tensors_are_used(composition):
    unused = set(composition.load_report.unused_keys)
    assert unused <= {"model.norms.0.weight"}  # the prompt's final norm has no consumer


def test_engine_runs_three_stages(composition):
    out = Engine(composition, resolve_platform("cpu")).run(_request(composition))
    assert out["predict_action"].shape == (1, H, D)
    assert torch.isfinite(out["predict_action"]).all()


def test_bf16_vision_uses_the_selected_projection_op(tiny, split_vision_ops):
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    calls = set()

    def record(implementation):
        def call(*args, **kwargs):
            if implementation.op in ("qkv_rope_split", "qkv_rope_epilogue"):
                calls.add((implementation.op, implementation.backend))
            return implementation.function(*args, **kwargs)

        return call

    with ops.use_ops(split_vision_ops.wrapped(record)):
        model = WallOSS05.from_checkpoint(tiny.root, device="cpu", processing={"prompt_bucket": 0})
    run_stage(model, "vision", _request(model).tensors, "cpu")
    assert calls == {("qkv_rope_split", "test-vision")}


@pytest.mark.parametrize(("delay", "rtc_rows"), [(0, 0), (3, H)])
def test_public_attention_pins_serve_prefill_and_action(tiny_optimized, delay, rtc_rows):
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    calls = {"causal_attention": 0, "prefix_kvcache_attention": 0}

    def causal(q, k, v, *, scale=None):
        calls["causal_attention"] += 1
        return ops.reference.causal_attention(q, k, v, scale=scale)

    def prefix(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None):
        calls["prefix_kvcache_attention"] += 1
        assert flash_mask is not None
        return ops.reference.prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos,
                                                       flash_mask=flash_mask, scale=scale)

    registry = ops.OpRegistry()
    for name in ops.registry.names():
        registry.define(ops.registry.spec(name))
    for name, function in (("causal_attention", causal), ("prefix_kvcache_attention", prefix)):
        registry.add(name, function, backend="test-attention", platforms=("cpu",),
                     contract=ops.Contract(numerics="bitwise"))
    platform = resolve_platform("cpu")
    table = registry.build_table(platform, backends=dict.fromkeys(calls, "test-attention"), reference_only=True)
    with ops.use_ops(table):
        model = WallOSS05.from_checkpoint(tiny_optimized.root, device="cpu", processing={"prompt_bucket": 0})
    inputs = _request(model, delay=delay, rtc_rows=rtc_rows).tensors
    inputs.update(run_stage(model, "vision", inputs, "cpu"))
    for stage in ("prefill", "action"):
        expected = run_stage(tiny_optimized, stage, inputs, "cpu")
        actual = run_stage(model, stage, inputs, "cpu")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        inputs.update(actual)
    layers = model.config.num_hidden_layers
    assert calls == {"causal_attention": layers - 1, "prefix_kvcache_attention": layers * inputs["num_steps"]}


def test_split_equals_joint_prefill_action_forward(tiny):
    """Step-0 velocity from (prefill stage + action stage) equals one joint pass."""
    request = _request(tiny)
    x = request.tensors
    with torch.inference_mode():
        image = run_stage(tiny, "vision", x, "cpu")["image_embeds"]
        kv = run_stage(tiny, "prefill", {**x, "image_embeds": image}, "cpu")["prompt_kv"]
        p = x["prompt_len"]
        # Joint pass: prompt rows through expert 0, action rows through expert 1,
        # one attention over both with prompt rows blind to action rows.
        from xinfer.models.layers.rotary import mrope_cos_sin

        h0 = tiny.embed_tokens[x["input_ids"][:, :p]]
        h0 = h0.masked_scatter((x["input_ids"][:, :p] == IMAGE_TOKEN)[..., None].expand_as(h0), image)
        tau = torch.zeros(1, H)
        h1 = tiny.action_head.embed(x["noise"], tau, x["dof_mask"].float()).to(h0.dtype)
        cos, sin = mrope_cos_sin(tiny.inv_freq, x["position_ids"], torch.float32)
        t0 = tiny.rope.tables(cos[:, :, :p], sin[:, :, :p], torch.bfloat16)
        t1 = tiny.rope.tables(cos[:, :, p:], sin[:, :, p:], torch.bfloat16)
        n = p + H
        mask = torch.ones(n, n, dtype=torch.bool).tril()
        mask[p:, p:] = True
        mask = mask[None, None]
        for layer, (l0, l1) in enumerate(zip(tiny.prefill_layers, tiny.action_layers)):
            q0, k0, v0 = (t.transpose(1, 2).contiguous() for t in l0.qkv_states(h0, t0))  # head-major
            q1, k1, v1 = (t.transpose(1, 2).contiguous() for t in l1.qkv_states(h1, t1))
            torch.testing.assert_close(k0, kv[layer, 0], rtol=0, atol=0)
            q, k, v = (torch.cat(a, dim=2) for a in ((q0, q1), (k0, k1), (v0, v1)))
            o = ops.reference.attention(q, k, v, mask=mask).transpose(1, 2).reshape(1, n, -1)
            h0 = h0 + l0.o_proj(o[:, :p])
            h0 = h0 + l0.mlp(l0.post_norm(h0))
            h1 = h1 + l1.o_proj(o[:, p:])
            h1 = h1 + l1.mlp(l1.post_norm(h1))
        joint = tiny.action_head.proj_back(tiny.action_norm(h1).float())
        # The same quantity from the split path (one step from t = 0).
        h = tiny.action_head.embed(x["noise"], tau, x["dof_mask"].float()).to(torch.bfloat16)
        positions = x["position_ids"][:, :, p:]
        cos, sin = mrope_cos_sin(tiny.inv_freq, positions, torch.float32)
        ta = tiny.rope.tables(cos, sin, torch.bfloat16)
        for layer, l1 in enumerate(tiny.action_layers):
            h, _, _ = l1(h, ta, prompt_kv=(kv[layer, 0], kv[layer, 1]))  # no pinned rows: all visible
        split = tiny.action_head.proj_back(tiny.action_norm(h).float())
    torch.testing.assert_close(split, joint, rtol=1e-2, atol=1e-2)


def test_rtc_pins_the_actions_exactly(composition):
    request = _request(composition, delay=3, rtc_rows=15)
    out = Engine(composition, resolve_platform("cpu")).run(request)["predict_action"]
    pinned = request.tensors["rtc_actions"][:, :3]
    expect = ((pinned + 1) / 2) * composition.action_delta[:3] + composition.action_min[:3]
    assert torch.equal(out[:, :3], expect)
    # Rows after the delay are denoised, not copied.
    model = composition
    copied = ((request.tensors["rtc_actions"][:, 3:15] + 1) / 2) * model.action_delta[3:15] + model.action_min[3:15]
    assert not torch.equal(out[:, 3:15], copied)


def test_injected_noise_is_deterministic(composition):
    engine = Engine(composition, resolve_platform("cpu"))
    a = engine.run(_request(composition, seed=7))["predict_action"]
    b = engine.run(_request(composition, seed=7))["predict_action"]
    assert torch.equal(a, b)


def test_the_optimized_composition_is_the_default_and_takes_one_request_per_action_batch(tiny_optimized):
    from xinfer.models.wall_oss_0_5.optimized import OPTIMIZED_STAGE_OPS

    assert tiny_optimized.numerics == "optimized"
    assert tiny_optimized.capabilities().batch_sizes["action"] == (1,)
    assert tiny_optimized.capabilities().stage_ops == OPTIMIZED_STAGE_OPS


@pytest.mark.parametrize(("delay", "rtc_rows"), [(0, 0), (3, 15)])
def test_optimized_composition_tracks_the_reference(tiny, tiny_optimized, delay, rtc_rows):
    """The same model with other rounding steps (FP32 epilogues, fused norms): relative error of the actions."""
    platform = resolve_platform("cpu")
    request = _request(tiny, delay=delay, rtc_rows=rtc_rows, seed=3)
    a = Engine(tiny, platform).run(request)["predict_action"]
    b = Engine(tiny_optimized, platform).run(request)["predict_action"]
    assert torch.isfinite(b).all()
    assert float((a - b).norm() / a.norm()) < 0.05


def test_pad_prompt_keeps_the_valid_tokens_and_the_action_tokens(tiny):
    from xinfer.models.wall_oss_0_5.config import PAD_TOKEN_ID
    from xinfer.models.wall_oss_0_5.processing import pad_prompt

    x = _request(tiny).tensors
    p = x["prompt_len"]
    padded = pad_prompt(x, 32)
    assert padded["prompt_len"] == 32 and padded["prompt_valid"].tolist() == [p]
    assert padded["prompt_valid"].dtype == torch.int32
    ids, positions = padded["input_ids"], padded["position_ids"]
    assert ids.shape == (1, 32 + H) and positions.shape == (3, 1, 32 + H)
    assert torch.equal(ids[:, :p], x["input_ids"][:, :p]) and torch.equal(ids[:, 32:], x["input_ids"][:, p:])
    assert (ids[:, p:32] == PAD_TOKEN_ID).all() and (positions[:, :, p:32] == 0).all()
    assert torch.equal(positions[:, :, :p], x["position_ids"][:, :, :p])
    assert torch.equal(positions[:, :, 32:], x["position_ids"][:, :, p:])
    assert padded["action_position_base"] is x["action_position_base"]
    again = pad_prompt(padded, 48)  # re-padding keeps the same valid tokens
    assert again["prompt_valid"].tolist() == [p] and torch.equal(again["input_ids"][:, :p], ids[:, :p])


def test_left_align_prompts_moves_the_valid_tokens_last():
    from xinfer.models.wall_oss_0_5.model import left_align_prompts

    kv = torch.zeros(2, 2, 3, 1, 8, 2)
    lengths = torch.tensor([8, 6, 5], dtype=torch.int32)  # row 1 and 2 left-padded by a batch merge
    valid = torch.tensor([5, 6, 3], dtype=torch.int32)
    for b in range(3):
        start = 8 - int(lengths[b])
        kv[:, :, b, :, start:start + int(valid[b])] = torch.arange(1, int(valid[b]) + 1, dtype=torch.float32)[:, None]
        kv[:, :, b, :, start + int(valid[b]):] = -1.0  # bucket padding
    out, prompt_lengths = left_align_prompts(kv, lengths, valid)
    assert prompt_lengths is valid
    for b in range(3):
        n = int(valid[b])
        assert torch.equal(out[:, :, b, :, 8 - n:], kv[:, :, b, :, 8 - int(lengths[b]):8 - int(lengths[b]) + n])


def test_padded_prompt_gives_the_actions_of_the_exact_prompt(composition):
    """CPU check of the layout: padding changes the reference operators' rounding, so the bits may differ."""
    from xinfer.models.wall_oss_0_5.processing import pad_prompt

    request = _request(composition, delay=3, rtc_rows=15)
    padded = PreparedRequest(pad_prompt(request.tensors, 32))
    padded.tensors["input_ids"][:, request.tensors["prompt_len"]:32] = 0  # the tiny vocabulary has no PAD_TOKEN_ID
    engine = Engine(composition, resolve_platform("cpu"))
    exact = engine.run(request)["predict_action"]
    torch.testing.assert_close(engine.run(padded)["predict_action"], exact, rtol=1e-3, atol=1e-3)
    attends_padding = PreparedRequest(dict(padded.tensors, prompt_valid=torch.tensor([32], dtype=torch.int32)))
    assert (engine.run(attends_padding)["predict_action"] - exact).abs().max() > 1e-2


def test_warmup_requests_cover_the_prompt_buckets_of_the_length_range(tiny, monkeypatch):
    from xinfer.models.wall_oss_0_5.processing import pad_prompt

    request = _request(tiny)  # a 16-token prompt; its image tokens are at 5..8
    cut = pad_prompt(pad_prompt(request.tensors, 32), 12)  # a smaller bucket, for warmup inputs only
    assert cut["prompt_valid"].tolist() == [12] and torch.equal(cut["input_ids"][:, :12],
                                                                request.tensors["input_ids"][:, :12])
    with pytest.raises(ValueError, match="image tokens"):
        pad_prompt(request.tensors, 8)
    prepared = PreparedRequest(pad_prompt(request.tensors, 16), {"prompt_len_range": (10, 40)})
    assert warmup_requests(tiny, prepared) == [prepared]  # prompt_bucket 0
    monkeypatch.setattr(tiny, "processing", {"prompt_bucket": 16})
    variants = warmup_requests(tiny, prepared)
    assert [v.tensors["prompt_len"] for v in variants] == [48, 32, 16]
    assert [v.tensors["prompt_valid"].item() for v in variants] == [16, 16, 16]
    assert all(v.meta is prepared.meta for v in variants)


def _processors(root, monkeypatch, *options):
    """Input processors of a tiny checkpoint (fake tokenizer), one per ``ProcessingConfig`` field dict."""
    from xinfer.models.wall_oss_0_5 import processing
    from xinfer.models.wall_oss_0_5.config import ACTION_TOKEN, ACTION_TOKEN_ID, WallOSS05Config

    _config(root)
    model_config = replace(WallOSS05Config.load(root), resolution={"face_view": 112, "left_wrist_view": 112})
    for name, shape in (("action", (H, D)), ("propri", (model_config.state_dim,))):
        torch.save({"min.ex_normal": torch.zeros(shape), "delta.ex_normal": torch.ones(shape)},
                   root / f"normalizer_{name}.pth")
    special = {processing.IMAGE_PAD: IMAGE_TOKEN, processing.VISION_START: 251, processing.VISION_END: 252,
               ACTION_TOKEN: ACTION_TOKEN_ID}
    pattern = "(" + "|".join(re.escape(token) for token in special) + ")"
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: SimpleNamespace(
            ids=[special.get(part, 1) for part in re.split(pattern, text) if part]),
        get_added_tokens_decoder=lambda: {index: SimpleNamespace(content=token) for token, index in special.items()})
    monkeypatch.setattr(processing, "load_tokenizer", lambda checkpoint: tokenizer)
    return [processing.WallOSS05InputProcessor(root, model_config, processing.ProcessingConfig(**fields))
            for fields in options]


def _observation(views):
    return {"views": views, "state": {"follow1_pos": np.zeros(7), "follow2_pos": np.zeros(7)},
            "instruction": "move the package"}


def test_input_processor_returns_views_in_camera_order(tmp_path, monkeypatch):
    """Raw, base64-JPEG and JPEG-bytes views, decoded and resized concurrently, come back in camera order."""
    cv2 = pytest.importorskip("cv2")
    from xinfer.models.wall_oss_0_5 import processing

    prepare, = _processors(tmp_path, monkeypatch, dict(noise_seed=1))
    rng = np.random.default_rng(7)
    images = [rng.integers(0, 256, shape, dtype=np.uint8) for shape in ((137, 221, 3), (221, 137, 3), (84, 112, 3))]
    jpeg = [cv2.imencode(".jpg", image[..., ::-1])[1].tobytes() for image in images[1:]]
    views = dict(zip((camera.wire_key for camera in prepare.config.cameras),
                     [images[0], base64.b64encode(jpeg[0]).decode(), jpeg[1]]))
    prepared = prepare(_observation(views))
    for i, camera in enumerate(prepare.config.cameras):
        expected = processing.resize_view(processing.decode_view(views[camera.wire_key]),
                                          prepare.model_config.resolution.get(camera.view, -1), prepare.config)
        assert torch.equal(prepared.tensors[f"image_{i}"], torch.from_numpy(expected)), camera.wire_key


def test_gpu_preprocessing_sends_the_views_as_they_arrived_with_their_sizes(tmp_path, monkeypatch):
    """image_preprocess_device="gpu": the views are DeviceImage values of the JPEG bytes and frames with the sizes
    the CPU path resizes them to (a PNG is decoded on the CPU and sent as a frame); every other input is
    unchanged."""
    cv2 = pytest.importorskip("cv2")
    from xinfer.models.wall_oss_0_5 import processing

    cpu, gpu = _processors(tmp_path, monkeypatch, dict(noise_seed=1),
                           dict(noise_seed=1, image_preprocess_device="gpu"))
    rng = np.random.default_rng(7)
    images = [rng.integers(0, 256, shape, dtype=np.uint8) for shape in ((137, 221, 3), (221, 137, 3), (84, 112, 3))]
    jpeg = cv2.imencode(".jpg", images[1][..., ::-1])[1].tobytes()
    png = cv2.imencode(".png", images[2][..., ::-1])[1].tobytes()
    views = dict(zip((camera.wire_key for camera in cpu.config.cameras),
                     [images[0], base64.b64encode(jpeg).decode(), png]))
    a, b = cpu(_observation(views)), gpu(_observation(views))
    assert list(b.tensors) == list(a.tensors)
    for name, value in a.tensors.items():
        if not name.removeprefix("image_").isdigit():
            assert torch.equal(value, b.tensors[name]) if torch.is_tensor(value) else value == b.tensors[name], name
    staged = [b.tensors[f"image_{i}"] for i in range(3)]
    assert all(isinstance(view, DeviceImage) and view.resize == processing.DEVICE_RESIZE for view in staged)
    assert torch.equal(staged[0].data, torch.from_numpy(images[0]))
    assert staged[1].data.numpy().tobytes() == jpeg
    assert torch.equal(staged[2].data, torch.from_numpy(images[2]))
    assert [view.sizes for view in staged] == [(tuple(a.tensors[f"image_{i}"].shape[:2]),) for i in range(3)]
    assert b.meta["image_size"] == a.meta["image_size"]


def test_image_preprocess_device_is_validated():
    from xinfer.models.wall_oss_0_5.processing import ProcessingConfig

    with pytest.raises(ValueError, match="image_preprocess_device"):
        ProcessingConfig(image_preprocess_device="cuda")


def test_hf_layout_pads_vit_mlp_and_broadcasts_1d_and_embedded_normalizers(tmp_path):
    from xinfer.models.wall_oss_0_5.config import WallOSS05Config
    from xinfer.models.wall_oss_0_5.model import WallOSS05, weight_mapping

    horizon_hf = 32
    stored_vit_w = 36
    cj = {
        "model_type": "qwen2_5_vl", "num_experts": 2, "attention_moe": True, "mlp_moe": True, "norm_moe": True,
        "hidden_act": "silu", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]}, "vocab_size": ROWS,
        "image_token_id": IMAGE_TOKEN, "vision_start_token_id": 251, "vision_end_token_id": 252,
        "experts": [{"hidden_size": 64, "intermediate_size": 96}, {"hidden_size": 32, "intermediate_size": 64}],
        "vision_config": {"depth": 2, "hidden_size": 32, "intermediate_size": stored_vit_w, "num_heads": 2,
                          "in_chans": 3, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
                          "window_size": 112, "out_hidden_size": 64, "fullatt_block_indexes": [1],
                          "hidden_act": "silu"},
    }
    cy = {"model_type": "qwen2_5", "dof_config": DOF, "agent_pos_config": AGENT,
          "use_state_string_representation": True, "use_per_token_tau": True, "rtc_rope_gap": 10,
          "rtc_train": {"max_delay": 8},
          "data": {"action_horizon_flow": horizon_hf, "resolution": {"face_view": 112}}}
    (tmp_path / "config.json").write_text(json.dumps(cj))
    (tmp_path / "config.yml").write_text(yaml.safe_dump(cy))

    table = ops.registry.build_table(resolve_platform("cpu"))
    torch.manual_seed(1)
    with ops.use_ops(table):
        shell = WallOSS05(WallOSS05Config.load(tmp_path), tmp_path, embedding_rows=ROWS, numerics="reference")
        targets = dict(shell.named_parameters())
        tensors = {}
        for name, source in weight_mapping(shell).items():
            shape = tuple(targets[name].shape)
            if source.keys[0] == "visual.patch_embed.proj.weight":
                shape = (shape[0], 3, 2, 14, 14)
            elif "mlp.gate_up_proj.weight" in source.keys[0]:
                shape = (2 * stored_vit_w, shape[1])
            elif "mlp.gate_up_proj.bias" in source.keys[0]:
                shape = (2 * stored_vit_w,)
            elif "mlp.down_proj.weight" in source.keys[0]:
                shape = (shape[0], stored_vit_w)
            tensors[source.keys[0]] = torch.randn(shape) * 0.2
        tensors["model.embed_tokens.weight"] = torch.randn(ROWS, 64) * 0.2
        act_min_1d = torch.randn(D)
        act_delta_1d = torch.rand(D) + 0.5
        tensors["action_preprocessor.normalizer_action.min.ex_normal"] = act_min_1d
        tensors["action_preprocessor.normalizer_action.delta.ex_normal"] = act_delta_1d
        tensors["action_preprocessor.normalizer_propri.min.ex_normal"] = torch.zeros(D)
        tensors["action_preprocessor.normalizer_propri.delta.ex_normal"] = torch.ones(D)
        save_file(tensors, str(tmp_path / "model.safetensors"))

        # Load without standalone normalizer_*.pth (uses embedded safetensors fallback)
        opt = WallOSS05.from_checkpoint(tmp_path, device="cpu", processing={"prompt_bucket": 0})
        ref = WallOSS05.from_checkpoint(tmp_path, device="cpu", processing={"prompt_bucket": 0}, numerics="reference")
    assert opt.load_report.unused_keys == ()
    assert ref.load_report.unused_keys == ()
    assert opt.action_min.shape == (horizon_hf, D)
    assert torch.equal(opt.action_min[0], act_min_1d) and torch.equal(opt.action_min[-1], act_min_1d)
    blk0 = opt.vision.blocks[0]
    assert blk0.gate_up_weight.shape == (256, 32)
    assert (blk0.gate_up_weight[stored_vit_w:128] == 0).all()
    assert (blk0.gate_up_weight[128 + stored_vit_w:] == 0).all()
    assert (blk0.gate_up_bias[stored_vit_w:128] == 0).all()
    assert (blk0.gate_up_bias[128 + stored_vit_w:] == 0).all()
    assert (blk0.down_weight[:, stored_vit_w:] == 0).all()

    # Also verify standalone 1D [D] normalizer_action.pth broadcasts cleanly
    torch.save({"min.ex_normal": act_min_1d, "delta.ex_normal": act_delta_1d}, tmp_path / "normalizer_action.pth")
    with ops.use_ops(table):
        opt_pth = WallOSS05.from_checkpoint(tmp_path, device="cpu", processing={"prompt_bucket": 0})
    assert torch.equal(opt_pth.action_min, opt.action_min)

    # Run all 3 stages with H=32
    from xinfer.models.layers.vision.qwen2_5_vit import vision_layout
    from xinfer.models.wall_oss_0_5.model import vision_config

    g = torch.Generator().manual_seed(9)
    text = torch.randint(0, 200, (12,), generator=g)
    token_ids = torch.cat([text[:5], torch.full((4,), IMAGE_TOKEN), text[5:], torch.full((horizon_hf,), 210)])[None]
    positions = torch.arange(token_ids.shape[1]).expand(3, 1, -1).clone()
    layout = vision_layout([(1, 4, 4)], vision_config(opt.config))
    req = PreparedRequest(dict(
        input_ids=token_ids, position_ids=positions,
        image_0=torch.randint(0, 256, (56, 56, 3), dtype=torch.uint8, generator=g),
        dof_mask=torch.ones(1, horizon_hf, D, dtype=torch.float64), padding_action=torch.zeros(1, horizon_hf, D),
        noise=torch.randn(1, horizon_hf, D, generator=g), inference_delay=torch.tensor([0]), num_steps=5,
        prompt_len=token_ids.shape[1] - horizon_hf,
        action_position_base=torch.tensor([int(positions[0, 0, -horizon_hf])]),
        image_token_index=torch.arange(5, 9), dof_mask_all=True,
        vision_positions=layout["positions"], vision_window_index=layout["window_index"],
        vision_reverse_index=layout["reverse_index"], vision_cu_window=layout["cu_window"],
        vision_cu_full=layout["cu_full"],
    ))
    a = Engine(ref, resolve_platform("cpu")).run(req)["predict_action"]
    b = Engine(opt, resolve_platform("cpu")).run(req)["predict_action"]
    assert a.shape == (1, horizon_hf, D) and torch.isfinite(b).all()
    assert float((a - b).norm() / a.norm()) < 0.05


@pytest.mark.parametrize("device,quant", [
    ("cuda", "mxfp8"), ("cuda:0", "hifloat8"), ("rpu", "mxfp8"), ("rpu:0", "hifloat8"),
    ("cpu", "mxfp8"), ("cpu", "hifloat8"),
])
def test_quantization_is_strictly_gated_to_ascend(tiny, device, quant):
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    with pytest.raises(ValueError, match="Ascend NPU"):
        WallOSS05.from_checkpoint(tiny.root, device=device, quantization=quant)


def test_quantization_rejects_reference_numerics(tiny):
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    with pytest.raises(ValueError, match="optimized"):
        WallOSS05.from_checkpoint(tiny.root, device="cpu", numerics="reference",
                                  quantization=QuantConfig(groups={"prefill": "mxfp8"}))


def test_cpu_quantconfig_mxfp8_tracks_reference_and_reports_stage_ops(tmp_path):
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.config import WallOSS05Config
    from xinfer.models.wall_oss_0_5.model import WallOSS05, weight_mapping

    cj = {
        "model_type": "qwen2_5_vl", "num_experts": 2, "attention_moe": True, "mlp_moe": True, "norm_moe": True,
        "hidden_act": "silu", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]}, "vocab_size": ROWS,
        "image_token_id": IMAGE_TOKEN, "vision_start_token_id": 251, "vision_end_token_id": 252,
        "experts": [{"hidden_size": 64, "intermediate_size": 96}, {"hidden_size": 32, "intermediate_size": 64}],
        "vision_config": {"depth": 2, "hidden_size": 32, "intermediate_size": 40, "num_heads": 2,
                          "in_chans": 3, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
                          "window_size": 112, "out_hidden_size": 64, "fullatt_block_indexes": [1],
                          "hidden_act": "silu"},
    }
    cy = {"model_type": "qwen2_5", "dof_config": DOF, "agent_pos_config": AGENT,
          "use_state_string_representation": True, "use_per_token_tau": True, "rtc_rope_gap": 10,
          "rtc_train": {"max_delay": 8}, "data": {"action_horizon_flow": H, "resolution": {}}}
    (tmp_path / "config.json").write_text(json.dumps(cj))
    (tmp_path / "config.yml").write_text(yaml.safe_dump(cy))
    table = ops.registry.build_table(resolve_platform("cpu"))
    torch.manual_seed(0)
    with ops.use_ops(table):
        shell = WallOSS05(WallOSS05Config.load(tmp_path), tmp_path, embedding_rows=ROWS, numerics="reference")
        targets = dict(shell.named_parameters())
        tensors = {}
        for name, source in weight_mapping(shell).items():
            shape = tuple(targets[name].shape)
            if source.keys[0] == "visual.patch_embed.proj.weight":
                shape = (shape[0], 3, 2, 14, 14)
            tensors[source.keys[0]] = torch.randn(shape) * 0.2
        tensors["model.embed_tokens.weight"] = torch.randn(ROWS, 64) * 0.2
        save_file(tensors, str(tmp_path / "model.safetensors"))
        torch.save({"min.ex_normal": torch.randn(H, D), "delta.ex_normal": torch.rand(H, D) + 0.5},
                   tmp_path / "normalizer_action.pth")
        ref = WallOSS05.from_checkpoint(tmp_path, device="cpu", processing={"prompt_bucket": 0}, numerics="reference")
        qcfg = QuantConfig(groups={"vision.blocks": "mxfp8", "vision.merger": "mxfp8",
                                   "prefill": "mxfp8", "action": "mxfp8"})
        mxfp8_model = WallOSS05.from_checkpoint(tmp_path, device="cpu", processing={"prompt_bucket": 0},
                                                quantization=qcfg)

    assert not hasattr(mxfp8_model.action.layers[0], "o_t")
    assert mxfp8_model.action.layers[0].o_q.shape == (32, 64)
    assert mxfp8_model.action.layers[0].down_q.shape == (32, 64)
    stages = mxfp8_model.capabilities().stage_ops
    for stage in ("vision", "prefill", "action"):
        assert "mxfp8_gemm_epilogue" in stages[stage]

    platform = resolve_platform("cpu")
    req = _request(ref, delay=3, rtc_rows=15, seed=3)
    out_ref = Engine(ref, platform).run(req)["predict_action"]
    out_mx = Engine(mxfp8_model, platform).run(req)["predict_action"]
    assert torch.isfinite(out_mx).all()
    assert float((out_ref - out_mx).norm() / out_ref.norm()) < 0.15


def test_generic_quant_method_hook_dispatches_across_all_stages(tiny, monkeypatch):
    from xinfer.models.layers.quantization import QuantConfig, QuantMethod, base as qbase
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    calls = {"quantize_weight": 0, "gemm_epilogue": 0, "rmsnorm_quantize": 0,
             "gemm_glu_quantize": 0, "qkv_rope_epilogue": 0}

    class MockQuant(QuantMethod):
        name = "mockq"

        def quantize_weight(self, weight, *, prefix=None):
            calls["quantize_weight"] += 1
            return (weight.to(torch.float32),)

        def quantize_activation(self, x, *, prefix=None):
            return (x.to(torch.float32),)

        def rmsnorm_quantize(self, x, weight, eps, *, prefix=None):
            calls["rmsnorm_quantize"] += 1
            return (ops.reference.rms_norm(x, weight, eps).to(torch.float32),)

        def gemm_epilogue(self, x, weight, bias=None, *, activation=None, residual=None,
                          out_quant=False, prefix=None):
            calls["gemm_epilogue"] += 1
            y = x[0] @ weight[0].t()
            if bias is not None:
                y = y + bias.float()
            if activation == "gelu":
                y = torch.nn.functional.gelu(y)
            if out_quant:
                return (y,)
            y = y.to(torch.bfloat16)
            return y if residual is None else y + residual

        def gemm_glu_quantize(self, x, weight, *, prefix=None):
            calls["gemm_glu_quantize"] += 1
            y = x[0] @ weight[0].t()
            n = y.shape[1] // 2
            return (torch.nn.functional.silu(y[:, :n]) * y[:, n:],)

        def qkv_rope_epilogue(self, x, weight, bias, cos, sin, num_heads, head_dim, *, prefix=None):
            calls["qkv_rope_epilogue"] += 1
            return ops.reference.qkv_rope_epilogue(x[0].to(torch.bfloat16), weight[0].to(torch.bfloat16),
                                                   bias, cos, sin, num_heads, head_dim)

    monkeypatch.setitem(qbase.METHODS, "mockq", MockQuant)
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        qcfg = QuantConfig(groups={"vision.blocks": "mockq", "prefill": "mockq", "action": "mockq"})
        model = WallOSS05.from_checkpoint(tiny.root, device="cpu", processing={"prompt_bucket": 0},
                                          quantization=qcfg)
    out = Engine(model, resolve_platform("cpu")).run(_request(model))["predict_action"]
    assert out.shape == (1, H, D) and torch.isfinite(out).all()
    assert all(v > 0 for v in calls.values()), calls


def test_wall_oss_0_5_processor_handles_1d_normalizer_and_bpe_fallback(tmp_path):
    from xinfer.models.wall_oss_0_5.config import BASE_VOCAB_SIZE, PAD_TOKEN_ID, WallOSS05Config
    from xinfer.models.wall_oss_0_5.processing import (
        Normalizer, WallOSS05InputProcessor, load_wall_oss_0_5_normalizer_tensors,
    )

    _config(tmp_path)
    for name in ("action", "propri"):
        torch.save({"min.ex_normal": torch.zeros(D), "delta.ex_normal": torch.ones(D)},
                   tmp_path / f"normalizer_{name}.pth")
    min_t, delta_t = load_wall_oss_0_5_normalizer_tensors(tmp_path, "action", "ex_normal")
    assert min_t.shape == (D,) and delta_t.shape == (D,)
    assert Normalizer.load_from_checkpoint(tmp_path, "propri", "ex_normal").min.shape == (D,)

    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {f"<tok_{i}>": i for i in range(PAD_TOKEN_ID)}
    tok = tokenizers.Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    # Write vocab.json + merges.txt + tokenizer_config.json (no tokenizer.json) to exercise the BPE fallback
    tok.model.save(str(tmp_path))
    added = {}
    special_names = {151652: "<|vision_start|>", 151653: "<|vision_end|>", 151655: "<|image_pad|>"}
    for idx in range(PAD_TOKEN_ID, BASE_VOCAB_SIZE):
        added[str(idx)] = {"content": special_names.get(idx, f"<|spec_{idx}|>"),
                           "single_word": False, "lstrip": False, "rstrip": False,
                           "normalized": False, "special": True}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}))
    assert not (tmp_path / "tokenizer.json").exists()
    cfg = replace(WallOSS05Config.load(tmp_path), image_token_id=151655, resolution={"face_view": 112})
    proc = WallOSS05InputProcessor(tmp_path, cfg)
    assert proc.action_norm.min.shape == (H, D)
    assert proc.state_norm.min.shape == (D,)
    views = {cam.wire_key: np.zeros((112, 112, 3), dtype=np.uint8) for cam in proc.config.cameras}
    req = proc(_observation(views))
    assert req.tensors["input_ids"].ndim == 2


def test_wall_oss_1_0_nano_hf_assets_processor_and_embedded_normalizer_fallback(tmp_path):
    from wall_oss_1_0_nano_checkpoint import D as NANO_D, H as NANO_H, write_checkpoint
    from xinfer.models.wall_oss_1_0_nano.config import PROPRI_TOKEN_ID, WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.processing import load_tokenizer

    write_checkpoint(tmp_path)
    # Move preprocessor_config.json into assets/processor/ and remove .pth normalizers
    assets_proc = tmp_path / "assets" / "processor"
    assets_proc.mkdir(parents=True)
    (tmp_path / "preprocessor_config.json").rename(assets_proc / "preprocessor_config.json")
    (tmp_path / "normalizer_action.pth").unlink()
    (tmp_path / "normalizer_propri.pth").unlink()
    save_file({
        "model.action_processor.normalizer_action.min.x2_normal": torch.zeros(NANO_D),
        "model.action_processor.normalizer_action.delta.x2_normal": torch.ones(NANO_D),
        "model.action_processor.normalizer_propri.min.x2_normal": torch.zeros(NANO_D),
        "model.action_processor.normalizer_propri.delta.x2_normal": torch.ones(NANO_D),
    }, str(tmp_path / "model.safetensors"))

    cfg = WallOSS10NanoConfig.load(tmp_path)
    assert cfg.action_norm.min.shape == (NANO_H, NANO_D)
    assert cfg.state_norm.min.shape == (NANO_D,)

    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {f"<tok_{i}>": i for i in range(PROPRI_TOKEN_ID)}
    tok = tokenizers.Tokenizer(WordLevel(vocab=vocab, unk_token="<tok_0>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(assets_proc / "tokenizer.json"))
    (assets_proc / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {}}))
    loaded_tok = load_tokenizer(tmp_path, cfg)
    assert loaded_tok.token_to_id("<|propri|>") == PROPRI_TOKEN_ID


def test_hifloat8_per_tensor_default_attention_action_head_and_granularities(tiny):
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.model import WallOSS05
    from xinfer.models.wall_oss_0_5.optimized import resolve_quant_config

    for bad_dev in ("cuda", "cuda:0", "rpu", "cpu"):
        with pytest.raises(ValueError, match="Ascend"):
            resolve_quant_config("hifloat8", device=bad_dev)

    platform = resolve_platform("cpu")
    table = ops.registry.build_table(platform)
    qcfg = QuantConfig(
        groups={"vision.blocks": "hifloat8", "vision.merger": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        options={
            "hifloat8": {
                "allow_cpu": True,
                "quantize_attention": True,
                "quantize_action_head": True,
                "layer_granularities": {
                    "prefill.layers.0.qkv": {"weight": "per_channel", "activation": "per_token"},
                },
            }
        },
    )
    with ops.use_ops(table):
        hf8_model = WallOSS05.from_checkpoint(
            tiny.root, device="cpu", processing={"prompt_bucket": 0}, quantization=qcfg
        )

    assert hf8_model.quantization == "hifloat8"
    assert hf8_model.quant_config.options["hifloat8"]["granularity"] == "per_tensor"
    assert hf8_model.quant_config.options["hifloat8"]["weight_scale_mode"] == "amax"
    assert hf8_model.quant_config.options["hifloat8"]["act_quant"] == "dynamic"
    # Per-tensor default on normal layers, selective per-channel override on prefill.layers.0.qkv.
    assert hf8_model.vision.blocks[0].qkv_weight_scales.numel() == 1
    assert hf8_model.prefill_stack.layers[0].qkv_scales.numel() > 1
    assert hf8_model.prefill_stack.layers[1].qkv_scales.numel() == 1
    assert hf8_model.action.layers[0].o_scales.numel() == 1
    assert hasattr(hf8_model.action, "w1_q") and hasattr(hf8_model.action, "proj_back_q")

    stages = hf8_model.capabilities().stage_ops
    assert "hifloat8_varlen_attention" in stages["vision"]
    assert "hifloat8_causal_attention" in stages["prefill"]
    assert "hifloat8_rms_norm_quantize" in stages["prefill"]
    assert "hifloat8_prefix_kvcache_attention" in stages["action"]

    req = _request(tiny, delay=3, rtc_rows=15, seed=4)
    out_ref = Engine(tiny, platform).run(req)["predict_action"]
    out_hf8 = Engine(hf8_model, platform).run(req)["predict_action"]
    assert torch.isfinite(out_hf8).all()
    assert float((out_ref - out_hf8).norm() / out_ref.norm()) < 0.15


def test_hifloat8_quantization_config_and_prequantized_static_checkpoint(tiny, tmp_path):
    from safetensors.torch import load_file
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.model import WallOSS05
    from xinfer.ops.reference import hifloat8 as hf8_ref

    for fname in ("config.json", "config.yml", "normalizer_action.pth"):
        src = tiny.root / fname
        if fname.endswith(".pth"):
            (tmp_path / fname).write_bytes(src.read_bytes())
        else:
            (tmp_path / fname).write_text(src.read_text())

    raw = load_file(str(tiny.root / "model.safetensors"))
    preq = {}
    for k, t in raw.items():
        if (
            k.endswith(".weight")
            and t.ndim == 2
            and k != "model.embed_tokens.weight"
            and k != "visual.patch_embed.proj.weight"
            and not k.startswith("action_preprocessor.")
        ):
            q, s = hf8_ref.quantize_weight(t.to(torch.bfloat16), mode="amax", granularity="per_tensor")
            preq[f"{k}.weight_q"] = q
            preq[f"{k}.weight_scale"] = s
            preq[f"{k}.act_scale"] = torch.tensor([0.1], dtype=torch.float32)
        else:
            preq[k] = t
    save_file(preq, str(tmp_path / "model.safetensors"))
    qcfg_json = {
        "quant_method": "hifloat8",
        "granularity": "per_tensor",
        "weight_scale_mode": "amax",
        "act_quant": "static",
        "quantize_attention": False,
        "quantize_action_head": False,
        "groups": {
            "vision.blocks": "hifloat8",
            "vision.merger": "hifloat8",
            "prefill": "hifloat8",
            "action": "hifloat8",
        },
    }
    (tmp_path / "quantization_config.json").write_text(json.dumps(qcfg_json))

    platform = resolve_platform("cpu")
    table = ops.registry.build_table(platform)
    user_q = QuantConfig(
        groups={"vision.blocks": "hifloat8", "vision.merger": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        options={"hifloat8": {"allow_cpu": True}},
    )
    with ops.use_ops(table):
        model = WallOSS05.from_checkpoint(
            tmp_path,
            device="cpu",
            processing={"prompt_bucket": 0},
            quantization=user_q,
        )
    assert model.load_report.unused_keys == ()
    assert model.quantization == "hifloat8"
    assert model.quant_config.options["hifloat8"]["act_quant"] == "static"
    assert hasattr(model.action.layers[0], "o_q") and not hasattr(model.action.layers[0], "o_t_q")
    assert hasattr(model.action.layers[0], "o_act_scale")
    out = Engine(model, platform).run(_request(tiny, delay=3, rtc_rows=15, seed=5))["predict_action"]
    assert out.shape == (1, H, D) and torch.isfinite(out).all()


def _write_oss05_hf8_ckpt(tiny, dst_dir: Path, *, qah: bool, act_quant: str = "dynamic_per_token") -> Path:
    from safetensors.torch import load_file, save_file
    from xinfer.ops.reference import hifloat8 as hf8_ref

    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "config.yml", "normalizer_action.pth"):
        src = tiny.root / fname
        if fname.endswith(".pth"):
            (dst_dir / fname).write_bytes(src.read_bytes())
        else:
            (dst_dir / fname).write_text(src.read_text())
    raw = load_file(str(tiny.root / "model.safetensors"))
    tensors, quantized_keys = {}, []
    head_keys = {f"action_preprocessor.{n}.weight" for n in ("w1", "w2", "w3", "action_proj_back")}
    static_act = act_quant in ("static", "static_per_tensor")
    for k, t in raw.items():
        is_head = k in head_keys
        quantize_this = (
            k.endswith(".weight") and t.ndim == 2
            and k != "model.embed_tokens.weight" and k != "visual.patch_embed.proj.weight"
            and ((qah and is_head) or (not is_head and not k.startswith("action_preprocessor.")))
        )
        if quantize_this:
            q, s = hf8_ref.quantize_weight(t.to(torch.bfloat16), mode="amax", granularity="per_tensor")
            tensors[f"{k}.weight_q"] = q
            tensors[f"{k}.weight_scale"] = s
            if static_act:
                tensors[f"{k}.act_scale"] = torch.tensor([0.1], dtype=torch.float32)
            quantized_keys.append(k)
        else:
            tensors[k] = t
    save_file(tensors, str(dst_dir / "model.safetensors"))
    qcfg_json = {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "granularity": "per_tensor",
        "weight_scale_mode": "per_tensor",
        "act_quant": act_quant,
        "quantize_attention": False,
        "quantize_action_head": qah,
        "groups": {
            "vision.blocks": "hifloat8", "vision.merger": "hifloat8", "prefill": "hifloat8", "action": "hifloat8",
            "action_head": "hifloat8" if qah else "bf16",
        },
        "quantized_keys": quantized_keys,
    }
    (dst_dir / "quantization_config.json").write_text(json.dumps(qcfg_json), encoding="utf-8")
    return dst_dir


def test_hifloat8_qah_group_option_sync_nonprequantized_and_layer_keys(tiny):
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    platform = resolve_platform("cpu")
    table = ops.registry.build_table(platform)
    base_groups = {"vision.blocks": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"}

    cases = [
        ({**base_groups, "action_head": "bf16"}, True, False),
        ({**base_groups}, True, True),
        ({**base_groups, "action_head": "hifloat8"}, False, True),
        ({**base_groups, "action_head": "bf16"}, False, False),
    ]
    for extra_groups, opt_qah, expected_qah in cases:
        q = QuantConfig(
            groups=extra_groups,
            options={"hifloat8": {
                "allow_cpu": True, "quantize_action_head": opt_qah, "act_quant": "dynamic",
            }},
        )
        with ops.use_ops(table):
            m = WallOSS05.from_checkpoint(
                tiny.root, device="cpu", processing={"prompt_bucket": 0}, quantization=q
            )
        assert m.quant_config.options["hifloat8"]["quantize_action_head"] is expected_qah
        assert (m.action._head_quant is not None) is expected_qah
        if expected_qah:
            assert hasattr(m.action, "w1_q") and hasattr(m.action, "proj_back_q")
        out = Engine(m, platform).run(_request(tiny, delay=3, rtc_rows=15, seed=6))["predict_action"]
        assert torch.isfinite(out).all()

    q_lg = QuantConfig(
        groups=base_groups,
        options={"hifloat8": {
            "allow_cpu": True,
            "granularity": "per_tensor",
            "layer_granularities": {
                "model.layers.0.self_attn.qkv_proj_experts.0.weight": {"weight": "per_channel"},
                "prefill_layers.0.mlp.down": {"weight": "per_channel"},
            },
        }},
    )
    with ops.use_ops(table):
        m_lg = WallOSS05.from_checkpoint(tiny.root, device="cpu", processing={"prompt_bucket": 0}, quantization=q_lg)
    assert m_lg.prefill_stack.layers[0].qkv_scales.numel() > 1
    assert m_lg.prefill_stack.layers[0].down_scales.numel() > 1
    assert m_lg.prefill_stack.layers[1].down_scales.numel() == 1


def test_hifloat8_prequantized_action_head_qah_upgrade_and_downgrade(tmp_path, tiny):
    from xinfer.models.wall_oss_0_5.model import WallOSS05

    platform = resolve_platform("cpu")
    table = ops.registry.build_table(platform)

    bf16_head_dir = _write_oss05_hf8_ckpt(tiny, tmp_path / "bf16_head", qah=False, act_quant="dynamic_per_token")
    with ops.use_ops(table):
        m_default = WallOSS05.from_checkpoint(
            bf16_head_dir, device="cpu", processing={"prompt_bucket": 0},
            quantization={"options": {"hifloat8": {"allow_cpu": True}}},
        )
        assert m_default.action._head_quant is None
        assert m_default.quant_config.options["hifloat8"]["quantize_action_head"] is False

        m_up = WallOSS05.from_checkpoint(
            bf16_head_dir, device="cpu", processing={"prompt_bucket": 0},
            quantization={"options": {"hifloat8": {"allow_cpu": True, "quantize_action_head": True}}},
        )
    assert m_up.action._head_quant is not None
    assert hasattr(m_up.action, "w1_q") and hasattr(m_up.action, "w1_scales")
    assert m_up.quant_config.options["hifloat8"]["quantize_action_head"] is True
    assert m_up.quant_config.groups.get("action_head") == "hifloat8"
    out_up = Engine(m_up, platform).run(_request(tiny, delay=3, rtc_rows=15, seed=7))["predict_action"]
    assert torch.isfinite(out_up).all()

    hf8_head_dir = _write_oss05_hf8_ckpt(tiny, tmp_path / "hf8_head", qah=True, act_quant="dynamic_per_token")
    with ops.use_ops(table):
        m_hdef = WallOSS05.from_checkpoint(
            hf8_head_dir, device="cpu", processing={"prompt_bucket": 0},
            quantization={"options": {"hifloat8": {"allow_cpu": True}}},
        )
    assert m_hdef.action._head_quant is not None and hasattr(m_hdef.action, "w1_q")
    assert m_hdef.quant_config.options["hifloat8"]["quantize_action_head"] is True
    out_h = Engine(m_hdef, platform).run(_request(tiny, delay=3, rtc_rows=15, seed=8))["predict_action"]
    assert torch.isfinite(out_h).all()

    with ops.use_ops(table), pytest.raises(ValueError, match="action_head"):
        WallOSS05.from_checkpoint(
            hf8_head_dir, device="cpu", processing={"prompt_bucket": 0},
            quantization={"options": {"hifloat8": {"allow_cpu": True, "quantize_action_head": False}}},
        )


@pytest.mark.parametrize(
    "options",
    [
        {"mxfp8": {"share_scale_128": False}},
        {"mxfp8": {"share_scale_128": 1}},
        {"mxfp8": {"fast_accum": True}},
        {"mxfp8": {"fast_accum": False}},
        {"mxfp8": {"share_scale_128": False, "fast_accum": "auto"}},
        {"mxfp8": {"unknown_option": True}},
        {"mxfp8": {"share_scale_128": True, "extra": 1}},
        {"mxfp8": None},
        {"mxfp8": "not-a-mapping"},
        {"nvfp4": {"scale": 1}},
        {"other_section": {}},
    ],
)
def test_mxfp8_non_default_options_are_rejected(options):
    """oss05-f5 (plan B): non-default mxfp8 options raise ValueError containing 'quantization' (QuantConfig & dict)."""
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.optimized import resolve_quant_config

    qc = QuantConfig(groups={"prefill": "mxfp8"}, options=options)
    dict_form = {"groups": {"prefill": "mxfp8"}, "options": options}
    for qarg in (qc, dict_form):
        with pytest.raises(ValueError, match="quantization"):
            resolve_quant_config(qarg, device="npu")
        # Option validation precedes device gating, so CPU host QuantConfig also gets the explicit option error.
        with pytest.raises(ValueError, match="quantization"):
            resolve_quant_config(qc, device="cpu")


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mxfp8": {}},
        {"mxfp8": {"share_scale_128": True}},
        {"mxfp8": {"share_scale_128": True, "fast_accum": "auto"}},
    ],
)
def test_mxfp8_default_options_still_accepted(options):
    """Default 1x128 mxfp8 options are accepted on NPU device / host QuantConfig; non-NPU dict stays gated."""
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_0_5.optimized import resolve_quant_config

    platform = resolve_platform("cpu")
    table = ops.registry.build_table(platform)
    with ops.use_ops(table):
        qc = QuantConfig(groups={"prefill": "mxfp8"}, options=options)
        out_qc = resolve_quant_config(qc, device="cpu")
        assert out_qc.groups == qc.groups and out_qc.options == options
        out_npu = resolve_quant_config(qc, device="npu")
        assert out_npu.groups == qc.groups and out_npu.options == options

        dict_form = {"groups": {"prefill": "mxfp8"}, "options": options}
        out_dict_npu = resolve_quant_config(dict_form, device="npu")
        assert out_dict_npu.groups.get("prefill") == "mxfp8"
        with pytest.raises(ValueError, match="Ascend NPU"):
            resolve_quant_config(dict_form, device="cpu")

        # Plain BF16 request still short-circuits before option checks.
        bf16_out = resolve_quant_config("bf16", device="cpu")
        assert bf16_out.default == "bf16"


_QWEN2_ADDED_TEXTS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
    "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
    "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>",
    "</tool_call>", "<tool_response>", "</tool_response>", "<|fim_pad|>", "<|fim_rep|>",
    "<|fim_sep|>", "<|file_sep|>",
]

_BPE_COMPARE_TEXTS = [
    "目标物体：苹果；初始位置：(12, 34)；速度：0.5 m/s。",
    "Pick a package... collector: 曾祥煜 ...",
    "(a)",
    "vision-language-action",
    "系统提示\n\n第一行：抓取苹果。\r\n第二行  \n尾部空格   ",
    "Cafe\u0301 与 Café，e\u0301té",
    "I'm testing it's we're they'll I'd you've 25000 12 34",
    "，苹果：（目标）；“测试”…… 9.75 kg",
]


def _build_synthetic_qwen2_bpe_dirs(tokenizers, bpe_dir: Path, ref_dir: Path):
    """Export BPE vocab+merges via model.save and reference tokenizer.json via tokenizers API."""
    from tokenizers import AddedToken, Regex, Tokenizer
    from tokenizers.models import BPE
    from tokenizers.normalizers import NFC
    from tokenizers.pre_tokenizers import ByteLevel as BLPre, Sequence, Split

    from xinfer.models.wall_oss_0_5.config import BASE_VOCAB_SIZE, PAD_TOKEN_ID, PROPRI_TOKEN_ID

    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    # Standard ByteLevel byte->unicode mapping (all values are single-character strings).
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    bl_map = {b: chr(c) for b, c in zip(bs, cs)}
    assert set(bl_map.values()) == set(tokenizers.pre_tokenizers.ByteLevel.alphabet())

    vocab = {bl_map[b]: i for i, b in enumerate(range(256))}
    merges: list[tuple[str, str]] = []
    merge_set: set[tuple[str, str]] = set()

    def merge_piece(text: str) -> None:
        seq = [bl_map[b] for b in text.encode("utf-8")]
        while len(seq) >= 2:
            a, b = seq[0], seq[1]
            pair = (a, b)
            merged = a + b
            if pair not in merge_set:
                merges.append(pair)
                merge_set.add(pair)
            if merged not in vocab:
                vocab[merged] = len(vocab)
            seq = [merged] + seq[2:]

    for piece in (
        "目", "标", "物", "体", "苹", "果", "位", "置", "速", "度", "：", "（", "）", "。", "12", "34", "0.5",
        "vision", "language", "action", "vision-language-action", "m/s",
    ):
        merge_piece(piece)

    while len(vocab) < PAD_TOKEN_ID:
        vocab[f"<unused_base_{len(vocab)}>"] = len(vocab)
    assert len(vocab) == PAD_TOKEN_ID

    bpe_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    model = BPE(vocab=vocab, merges=merges)
    ref = Tokenizer(model)
    ref.normalizer = NFC()
    ref.pre_tokenizer = Sequence([
        Split(Regex(pattern), behavior="isolated", invert=False),
        BLPre(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    ref.decoder = tokenizers.decoders.ByteLevel()
    ref.model.save(str(bpe_dir))

    extra_tokens, declared = [], {}
    for offset, content in enumerate(_QWEN2_ADDED_TEXTS):
        assert len(_QWEN2_ADDED_TEXTS) == BASE_VOCAB_SIZE - PAD_TOKEN_ID
        tid = PAD_TOKEN_ID + offset
        special = not content.startswith("<tool_") and not content.startswith("</tool_")
        extra_tokens.append(AddedToken(content, single_word=False, lstrip=False, rstrip=False,
                                       normalized=False, special=special))
        declared[str(tid)] = {
            "content": content, "single_word": False, "lstrip": False, "rstrip": False,
            "normalized": False, "special": special,
        }
    ref.add_tokens(extra_tokens)
    assert ref.get_vocab_size(with_added_tokens=True) == PROPRI_TOKEN_ID
    ref.save(str(ref_dir / "tokenizer.json"))
    (bpe_dir / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": declared}, ensure_ascii=False), encoding="utf-8"
    )


def _assert_bpe_fallback_token_ids_match(bpe_tok, ref_tok, extra_texts):
    from xinfer.models.processing import SegmentTokenizer
    from xinfer.models.wall_oss_0_5.config import (
        ACTION_TOKEN, ACTION_TOKEN_ID, PROPRI_TOKEN, PROPRI_TOKEN_ID,
    )

    assert bpe_tok.token_to_id(PROPRI_TOKEN) == ref_tok.token_to_id(PROPRI_TOKEN) == PROPRI_TOKEN_ID
    assert bpe_tok.token_to_id(ACTION_TOKEN) == ref_tok.token_to_id(ACTION_TOKEN) == ACTION_TOKEN_ID
    assert bpe_tok.token_to_id("<|image_pad|>") == ref_tok.token_to_id("<|image_pad|>")
    assert bpe_tok.token_to_id("<|image_pad|>") is not None

    seg_bpe, seg_ref = SegmentTokenizer(bpe_tok), SegmentTokenizer(ref_tok)
    for text in list(_BPE_COMPARE_TEXTS) + list(extra_texts):
        ids_bpe = bpe_tok.encode(text, add_special_tokens=False).ids
        ids_ref = ref_tok.encode(text, add_special_tokens=False).ids
        assert len(ids_bpe) > 0
        assert ids_bpe == ids_ref, f"BPE fallback token ids differ for {text!r}: {ids_bpe[:12]} != {ids_ref[:12]}"
        assert seg_bpe(text) == seg_ref(text)


def test_wall_oss_0_5_bpe_fallback_matches_reference_tokenizer(tmp_path):
    """oss05-f1 / oss05-f6: BPE vocab+merges fallback produces exact Qwen2 reference token ids (API-built model)."""
    tokenizers = pytest.importorskip("tokenizers")
    from xinfer.models.wall_oss_0_5.processing import load_tokenizer

    bpe_dir = tmp_path / "bpe_only"
    ref_dir = tmp_path / "ref_json_only"
    _build_synthetic_qwen2_bpe_dirs(tokenizers, bpe_dir, ref_dir)
    assert (bpe_dir / "vocab.json").is_file() and (bpe_dir / "merges.txt").is_file()
    assert not (bpe_dir / "tokenizer.json").exists()

    bpe_tok = load_tokenizer(bpe_dir)
    ref_loaded = load_tokenizer(ref_dir)
    extra_texts = [
        "<|vision_start|><|image_pad|><|vision_end|>识别目标<|propri|><|action|><|action|>",
        "Cafe\u0301<|image_pad|>初始位置：(12, 34)",
    ]
    _assert_bpe_fallback_token_ids_match(bpe_tok, ref_loaded, extra_texts)

    # Independent behavioral oracles: Qwen2 single-digit \p{N} split and NFC normalization.
    assert bpe_tok.encode("12", add_special_tokens=False).ids == (
        bpe_tok.encode("1", add_special_tokens=False).ids + bpe_tok.encode("2", add_special_tokens=False).ids
    )
    assert bpe_tok.encode("Cafe\u0301", add_special_tokens=False).ids == bpe_tok.encode(
        "Café", add_special_tokens=False
    ).ids

    # Adding tokenizer.json then removing it again yields identical ids.
    ref_json = (ref_dir / "tokenizer.json").read_bytes()
    (bpe_dir / "tokenizer.json").write_bytes(ref_json)
    with_json = load_tokenizer(bpe_dir)
    (bpe_dir / "tokenizer.json").unlink()
    without_json = load_tokenizer(bpe_dir)
    for text in _BPE_COMPARE_TEXTS:
        assert with_json.encode(text, add_special_tokens=False).ids == without_json.encode(
            text, add_special_tokens=False
        ).ids


def test_wall_oss_0_5_bpe_fallback_matches_real_checkpoint_tokenizer(tmp_path):
    """oss05-f6: against a real Qwen2.5 tokenizer.json asset via model.save export (real load_tokenizer paths)."""
    import os

    tokenizers = pytest.importorskip("tokenizers")
    from xinfer.models.wall_oss_0_5.processing import load_tokenizer

    asset_root = Path(os.environ.get(
        "XINFER_TEST_WALL05_CKPT",
        "/home/michael.zhao/xinfer-pr36-rebase-20261214/assets/wall_oss_0_5/5_25000",
    ))
    if not (asset_root / "tokenizer.json").is_file() or not (asset_root / "tokenizer_config.json").is_file():
        pytest.skip("real wall-oss-0.5 tokenizer.json asset not present")

    bpe_dir, ref_dir = tmp_path / "real_bpe", tmp_path / "real_ref"
    bpe_dir.mkdir()
    ref_dir.mkdir()
    ref_backend = tokenizers.Tokenizer.from_file(str(asset_root / "tokenizer.json"))
    ref_backend.model.save(str(bpe_dir))
    (bpe_dir / "tokenizer_config.json").write_bytes((asset_root / "tokenizer_config.json").read_bytes())
    (ref_dir / "tokenizer.json").write_bytes((asset_root / "tokenizer.json").read_bytes())
    assert not (bpe_dir / "tokenizer.json").exists()

    bpe_tok = load_tokenizer(bpe_dir)
    ref_loaded = load_tokenizer(ref_dir)
    assert bpe_tok.token_to_id("<|image_pad|>") == 151655 and bpe_tok.token_to_id("<|vision_start|>") == 151652
    extra = [
        "<|vision_start|><|image_pad|><|vision_end|>识别前方物体与位置。",
        "指令：移动到 (x, y) = (12, 34) 后夹取<|propri|>",
    ]
    _assert_bpe_fallback_token_ids_match(bpe_tok, ref_loaded, extra)
    assert ref_loaded.token_to_id("<|propri|>") is not None
