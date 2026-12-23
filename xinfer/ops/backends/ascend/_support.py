"""Ascend entry discovery and cached partial-support adapters.

Unsupported layouts fall back before launch; execution errors for an admitted
layout propagate. Native implementations share one library and fingerprint.
"""

import inspect
from functools import wraps
from importlib import import_module
from pathlib import Path

import torch

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend import core as _glue_core

class _AscendKernelsNamespace:
    __name__ = "kernels"

    def __getattr__(self, name):
        return getattr(_glue_core, name)

    @staticmethod
    def explicit_export(name):
        return _glue_core.explicit_export(name)


xc = _AscendKernelsNamespace() if _native.lib is not None else None
PRIORITY = 10
PLATFORMS = _native.BUILD_SOCS
VERSION = _native.NATIVE["version"]


def _explicit_export(name):
    """The namespace's explicitly defined ``name``, or None — never a ``__getattr__`` product.

    The paired-loader rule ``canonical`` keeps through this re-homing: a module-level
    ``__getattr__`` may expose raw, output-first launcher functions, whose names alone do
    not establish the XInfer operator contract. A package answers from its own definitions;
    the in-tree namespace answers through its ``explicit_export`` (the core module's
    curated registry — the surface its own dynamic lookups serve).
    """
    if xc is None:
        return None
    reader = getattr(type(xc), "explicit_export", None)
    if callable(reader):
        return reader(name)
    return vars(xc).get(name)


def canonical(name, reference):
    """An explicit glue export with the operator's call signature, or None.

    Inspect the glue namespace's explicitly defined surface only: a module-level
    ``__getattr__`` may expose raw, output-first launcher functions, whose names
    alone do not establish the XInfer operator contract. The registry checks our
    wrappers' signatures, so the wrapped provider also needs this check.
    """
    function = _explicit_export(name)
    if not callable(function):
        return None
    expected = inspect.signature(reference)
    try:
        actual = inspect.signature(function)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"glue.{name} must expose the Python operator signature {expected}") from exc
    actual_parameters = tuple((p.name, p.kind) for p in actual.parameters.values())
    expected_parameters = tuple((p.name, p.kind) for p in expected.parameters.values())
    if actual_parameters != expected_parameters:
        raise TypeError(f"glue.{name} has signature {actual}; expected {expected}")
    return function


def has_functions(*names):
    """Whether the core library exports every requested launcher.

    The former tvm_ffi probe over the paired v22 library; here the glue core
    owns the entries, so probe its namespace (entries are absent exactly when
    the kernels are not built or the envelope is not carried).
    """
    return xc is not None and all(callable(getattr(xc, name, None)) for name in names)


def entry(*names):
    """The kernel namespace when every Python entry is available, otherwise None for ``requires``."""
    return xc if xc is not None and all(callable(getattr(xc, name, None)) for name in names) else None


def bridge(name):
    """A backend kernel module by name; missing modules still raise, absent families return None."""
    if xc is None:
        return None
    for module_name in (f"xinfer.ops.backends.ascend.bf16.{name}", f"xinfer.ops.backends.ascend.{name}"):
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == module_name or module_name.startswith(missing + "."):
                continue
            raise
        path = getattr(module, "__file__", None)
        if not path or not Path(path).resolve().is_relative_to(Path(__file__).resolve().parent):
            raise RuntimeError(f"{module_name} must come from the in-tree ascend backend package")
        return module
    return None


def _key(value):
    """Layout key of one argument. ``data_ptr() % 16`` records the alignment class, not the address, so the
    support cache stays bounded by (device, dtype, shape, stride, alignment) combinations instead of growing with
    every new allocation."""
    if torch.is_tensor(value):
        return (value.device, value.dtype, tuple(value.shape), value.stride(), value.data_ptr() % 16)
    if isinstance(value, (tuple, list)):
        return tuple(_key(item) for item in value)
    return value


def call_key(args, kwargs):
    """Layout and scalar options of an operator call, without reading device tensor values."""
    return (_key(args), tuple((name, _key(value)) for name, value in sorted(kwargs.items())))


def partial(reference, *, check=None, key=None):
    """Cache whether the first eager call of each layout is supported.

    Entries reject unsupported layouts with ValueError before launching work. Once a layout succeeds, errors
    propagate: a later execution failure must not silently switch its numerical implementation.
    """
    def decorate(function):
        supported = {}

        @wraps(function)
        def dispatch(*args, **kwargs):
            layout = key(*args, **kwargs) if key is not None else call_key(args, kwargs)
            admitted = supported.get(layout)
            if admitted is False:
                return reference(*args, **kwargs)
            if admitted is True:
                return function(*args, **kwargs)
            if check is not None and not check(*args, **kwargs):
                supported[layout] = False
                return reference(*args, **kwargs)
            try:
                result = function(*args, **kwargs)
            except ValueError:
                supported[layout] = False
                return reference(*args, **kwargs)
            supported[layout] = True
            return result

        return dispatch

    return decorate
