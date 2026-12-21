"""Ascend measurement recipe and kernel provenance checks."""

import hashlib
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import performance  # noqa: E402


def _load_ascend_module(module_name):
    spec = importlib.util.spec_from_file_location(
        f"_recipe_{module_name}", ROOT / "xinfer/ops/backends/ascend" / f"{module_name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("module_name", "variable", "expected"),
    [
        ("layout_reuse", "XINFER_ASCEND_LAYOUT_REUSE",
         {"contiguous_qkv", "cache_fp32_bias", "fuse_bias_cast", "reuse_query_buffer"}),
        ("fused_rmsnorm", "XINFER_ASCEND_FUSED_RMSNORM", {"m16", "f32in", "h2048w"}),
        ("buffered_add_rmsnorm", "XINFER_ASCEND_BUFFERED_ADD_RMSNORM", {"v1280", "p2048"}),
        ("action_gemm_m16", "XINFER_ASCEND_ACTION_GEMM_M16", {"oproj", "gateup", "down"}),
        ("finishbf16", "XINFER_FINISHBF16", {"gateup", "zba"}),
        ("projection_norm_epilogue", "XINFER_ASCEND_PROJECTION_NORM_EPILOGUE",
         {"normprep", "zbasplit", "vropepack"}),
        ("fp32_accumulator_epilogue", "XINFER_ASCEND_FP32_ACCUMULATOR_EPILOGUE", {"finish", "vrope"}),
        ("gdn_layout", "XINFER_ASCEND_GDN_LAYOUT", {"gdrapply", "gdrtailmix"}),
        ("gdn_vendor", "XINFER_GDNV", {"gdrprep"}),
        ("square_cast", "XINFER_ASCEND_SQUARE_CAST", {"qksq", "rawsq", "finplain", "quant"}),
    ],
)
def test_default_kernel_families_are_enabled_without_env_overrides(monkeypatch, module_name, variable, expected):
    monkeypatch.delenv(variable, raising=False)
    module = _load_ascend_module(module_name)
    families = getattr(module, "_FAMILIES", None) or getattr(module, "FAMILIES")
    assert {family for family in families if module.enabled(family)} == expected


def test_ascend_recipes_do_not_require_op_backend_or_kernel_env_exports():
    for recipe in sorted((ROOT / "examples/ascend").glob("*.env")):
        text = recipe.read_text(encoding="utf-8")
        assert "ASCEND_OP_BACKENDS" not in text
        assert "export XINFER_" not in text


@pytest.mark.parametrize("available", [False, True])
def test_npu_environment_identifies_the_in_tree_aot_library_and_jit_source(monkeypatch, tmp_path, available):
    from xinfer.ops.backends.ascend import _native

    installed_version = importlib.metadata.version
    find_spec = importlib.util.find_spec

    def version(name):
        if name == "tilelang":
            if not available:
                raise importlib.metadata.PackageNotFoundError(name)
            return "test-ascend-fork"
        return "test-torch-npu" if name == "torch-npu" else installed_version(name)

    def compiler_spec(name):
        if name == "tilelang.ascend.torch_exchange":
            return object() if available else None
        return find_spec(name)

    library = tmp_path / "xinfer_kernels_ascend.so"
    library.write_bytes(b"native-library")
    monkeypatch.setattr(_native, "LIBRARY_PATH", str(library))
    monkeypatch.setenv("XINFER_XCOMPUTE_LIBRARY", str(tmp_path / "retired.so"))
    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(importlib.util, "find_spec", compiler_spec)
    monkeypatch.setattr(performance, "HERE", tmp_path)
    monkeypatch.setenv("BISHENG_HOME", "/compiler")
    monkeypatch.setenv("TILELANG_CACHE_DIR", "/cache")

    result = performance.environment(True)
    assert result["kernel_library"] == str(library)
    assert result["kernel_library_sha256"] == hashlib.sha256(library.read_bytes()).hexdigest()
    assert result["torch_npu"] == "test-torch-npu"
    identity = result["tilelang"]
    actual_source = ROOT / "xinfer/ops/backends/ascend/src/gemm/g2112_tilelang.py"
    assert identity["version"] == ("test-ascend-fork" if available else None)
    assert identity["ascend_available"] is available
    assert Path(identity["jit_source"]).resolve() == actual_source.resolve()
    assert identity["jit_source_sha256"] == hashlib.sha256(actual_source.read_bytes()).hexdigest()
    assert identity["bisheng_home"] == "/compiler" and identity["cache_dir"] == "/cache"
