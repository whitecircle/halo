"""Device-aware kernel dispatch: transformers 5.24's fallback captures the CUDA-only package, so without the shim
every CPU forward of a conv/linear-attention family raises ``Expected x.is_cuda()``."""

import os
import subprocess
import sys
import types

import pytest
import torch
from transformers.integrations import hub_kernels

from halo.kernels import hub_kernel_dispatch
from halo.kernels.hub_kernel_dispatch import ensure_device_aware_kernel_dispatch
from tests.common.repo import REPO_ROOT, probe_findings


def _decorate_probe():
    calls = []

    @hub_kernels.use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")
    def probe(x, weight=None):
        calls.append("torch_path")
        return x + 1

    return probe, calls


def test_cpu_tensor_takes_torch_path_even_with_cuda_only_package_installed():
    pytest.importorskip("causal_conv1d")
    ensure_device_aware_kernel_dispatch()
    probe, calls = _decorate_probe()
    out = probe(torch.zeros(2, 3), weight=torch.ones(3))
    assert calls == ["torch_path"], "CPU call dispatched to the CUDA-only package kernel"
    assert torch.equal(out, torch.ones(2, 3))


def test_patch_is_idempotent():
    ensure_device_aware_kernel_dispatch()
    factory = hub_kernels.use_kernel_func_from_hub_with_fallback
    ensure_device_aware_kernel_dispatch()
    assert hub_kernels.use_kernel_func_from_hub_with_fallback is factory


def test_tensorless_call_reaches_the_captured_implementation():
    """No tensor argument, no device verdict."""
    ensure_device_aware_kernel_dispatch()

    @hub_kernels.use_kernel_func_from_hub_with_fallback(
        "definitely_not_a_real_symbol", "definitely_not_a_real_package"
    )
    def probe(n):
        return n * 2

    assert probe(21) == 42


def test_cpu_delta_rule_restarts_recurrent_state_per_document():
    """A cumsum stands in for the recurrence; the torch fallback ignores ``cu_seqlens``, so document B would start
    from A's state."""
    ensure_device_aware_kernel_dispatch()

    @hub_kernels.use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
    def probe(query, key, value, g=None, beta=None, **kwargs):
        return value.cumsum(dim=1), value.new_zeros(1)

    v = torch.ones(1, 6, 2)
    out, _ = probe(v, v, v, g=v, beta=v, cu_seqlens=torch.tensor([0, 3, 6]))
    assert out[0, :, 0].tolist() == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0], "state leaked across the boundary"
    leaked, _ = probe(v, v, v, g=v, beta=v)
    assert leaked[0, :, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_cpu_delta_rule_segments_by_the_host_bounds_and_consumes_them():
    """The device copy is on the meta device here, which a read would fault; the torch body takes no such argument."""
    ensure_device_aware_kernel_dispatch()

    @hub_kernels.use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
    def probe(query, key, value, g=None, beta=None, initial_state=None):
        return value.cumsum(dim=1), value.new_zeros(1)

    v = torch.ones(1, 6, 2)
    device_bounds = torch.tensor([0, 2, 6], device="meta")
    out, _ = probe(v, v, v, g=v, beta=v, cu_seqlens=device_bounds, cu_seqlens_cpu=torch.tensor([0, 2, 6]))
    assert out[0, :, 0].tolist() == [1.0, 2.0, 1.0, 2.0, 3.0, 4.0]


def test_cuda_capture_resolves_a_submodule_only_package_kernel():
    """The captured CUDA implementation is the kernel from FLA's mapped submodule."""
    script = """
import sys

import fla
import halo
from transformers.integrations import hub_kernels

SUBMODULE = "fla.ops.gated_delta_rule"
findings = []


@hub_kernels.use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
def probe(query, key, value, **kwargs):
    return value, None


def closure_functions(fn, seen):
    if callable(fn) and id(fn) not in seen:
        seen.add(id(fn))
        yield fn
        for cell in getattr(fn, "__closure__", None) or ():
            yield from closure_functions(getattr(cell, "cell_contents", None), seen)


closure = list(closure_functions(probe, set()))
kernel = getattr(sys.modules.get(SUBMODULE), "chunk_gated_delta_rule", None)
if kernel is None or not any(fn is kernel for fn in closure):
    fla_functions = sorted(
        f"{fn.__module__}.{fn.__qualname__}" for fn in closure if getattr(fn, "__module__", "").startswith("fla.")
    )
    findings.append(
        f"decoration did not capture {SUBMODULE}.chunk_gated_delta_rule, so CUDA forwards would silently run "
        f"the torch fallback (fla functions in its closure: {fla_functions or 'none'})"
    )
print("FINDINGS:" + "|".join(findings))
"""
    findings = probe_findings(script, "FINDINGS:")
    assert not findings, "\n".join(findings)


def test_torch_capture_with_the_package_installed_warns(caplog, monkeypatch):
    """A capture landing on torch with the package importable is a silent 10x."""
    ensure_device_aware_kernel_dispatch()
    monkeypatch.setitem(hub_kernels._KERNELS_INTERNAL_PATH_MAPPINGS, "chunk_gated_delta_rule", "ops.no_such_submodule")
    monkeypatch.setattr(hub_kernel_dispatch, "_warned_torch_captures", set())

    with caplog.at_level("WARNING"):

        @hub_kernels.use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
        def probe(query, key, value, **kwargs):
            return value, None

    assert any("captured the torch fallback" in r.message for r in caplog.records), (
        "no warning for a torch capture with the package installed — the fallback is silent again"
    )


def test_a_kernel_package_that_fails_its_own_import_raises(tmp_path, monkeypatch):
    """Swallowed, upstream captures the torch body and every CUDA forward runs the slow scan."""
    ensure_device_aware_kernel_dispatch()
    ops = tmp_path / "halo_broken_kernel_pkg" / "ops"
    ops.mkdir(parents=True)
    (ops.parent / "__init__.py").write_text("")
    (ops / "__init__.py").write_text("")
    (ops / "scan.py").write_text("raise RuntimeError('simulated triton ABI fault')\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(RuntimeError, match="simulated triton ABI fault"):
        hub_kernels.use_kernel_func_from_hub_with_fallback("halo_probe_scan", "halo_broken_kernel_pkg", "ops.scan")


def test_importing_src_installs_the_shim_before_anything_binds_the_factory():
    """Other tests observe install-then-bind only. Fresh interpreter: this process installed the shim long ago."""
    probe = (
        "import halo;"
        "from transformers.integrations import hub_kernels;"
        "print('INSTALLED', getattr(hub_kernels, '_halo_device_aware_kernel_dispatch', False))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(REPO_ROOT), "HF_HUB_OFFLINE": "1"},
        timeout=600,
    )
    assert result.returncode == 0, f"importing halo failed:\n{result.stderr[-2000:]}"
    assert "INSTALLED True" in result.stdout, (
        "importing `halo` no longer installs the device-aware kernel dispatch — every modeling module "
        f"imported afterwards binds the CUDA-only kernel. stdout={result.stdout[-500:]!r}"
    )


def test_importing_halo_redecorates_what_a_module_imported_earlier_bound():
    """A module imported ahead of ``halo`` holds upstream's capture. The premise check is the negative control.
    Fresh interpreter: this process installed the shim long ago."""
    pytest.importorskip("causal_conv1d")
    script = """
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

x, weight = torch.randn(1, 4, 6), torch.randn(4, 3)
reference = F.silu(F.conv1d(x, weight.unsqueeze(1), padding=2, groups=4)[..., :6])


def cpu_error(fn):
    try:
        out = fn(x, weight, None, activation="silu")
    except RuntimeError as exc:
        return str(exc)
    return None if torch.allclose(out, reference) else "a CPU result off the torch conv"


findings = []
if cpu_error(modeling_qwen3_5.causal_conv1d_fn) is None:
    findings.append("premise: the capture bound ahead of halo ran on CPU, so a missed re-decoration would pass unseen")

# After the modeling module, as a test module whose third-party imports sort above its first-party ones.
import halo

for where, fn in (("the modeling module", modeling_qwen3_5.causal_conv1d_fn), ("a by-name import", causal_conv1d_fn)):
    if error := cpu_error(fn):
        findings.append(f"{where} still holds upstream's capture after importing halo: {error}")
if causal_conv1d_fn is not modeling_qwen3_5.causal_conv1d_fn:
    findings.append("the by-name import was re-decorated apart from its source")
print("FINDINGS:" + "|".join(findings))
"""
    findings = probe_findings(script, "FINDINGS:")
    assert not findings, "\n".join(findings)


def _kernels_module(func_name, package, torch_function):
    """A stand-in for the module ``kernels`` substitutes for a decorated function."""

    def wrapped(*args, **kwargs):
        return func_name, package, torch_function(*args, **kwargs)

    func = wrapped

    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func()


def test_a_kernels_module_capture_is_redecorated():
    """transformers 5.26's factory returns a module, which has no ``__code__``."""
    seen = {}

    def torch_function(x):
        return x + 1

    def original_factory(func_name, package, internal_path=None):
        def decorate(fn):
            return _kernels_module(func_name, package, fn)

        return decorate

    def factory(func_name, package, internal_path=None):
        def decorate(fn):
            def device_aware(*args, **kwargs):
                seen["called"] = (func_name, package)
                return fn(*args, **kwargs)

            return device_aware

        return decorate

    module = types.ModuleType("halo_kernel_capture_probe")
    module.captured = original_factory("causal_conv1d_fn", "causal_conv1d")(torch_function)
    sys.modules[module.__name__] = module
    try:
        hub_kernel_dispatch._redecorate_earlier_captures(original_factory, factory)
        out = module.captured(torch.zeros(1))
    finally:
        sys.modules.pop(module.__name__, None)

    assert seen["called"] == ("causal_conv1d_fn", "causal_conv1d")
    assert torch.equal(out, torch.ones(1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
