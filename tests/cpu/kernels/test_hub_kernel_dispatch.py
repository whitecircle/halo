"""Kernel dispatch repair: transformers' fallback refuses a packed CPU call of the causal conv and fla's scans, and
turns a failing kernel import into a silent capture of the torch body."""

import os
import re
import subprocess
import sys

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
import torch
from transformers.integrations import hub_kernels

SUBMODULE = "fla.ops.gated_delta_rule"
findings = []


@hub_kernels.use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
def probe(query, key, value, **kwargs):
    return value, None


# A kernels-decorated function is a module, whose class's forward holds the function in its closure.
def closure_functions(fn, seen):
    if callable(fn) and id(fn) not in seen:
        seen.add(id(fn))
        yield fn
        if isinstance(fn, torch.nn.Module):
            yield from closure_functions(type(fn).forward, seen)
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
    """A module imported ahead of ``halo`` holds upstream's capture, which refuses a packed CPU call. The premise check
    is the negative control. Fresh interpreter: this process installed the shim long ago."""
    script = """
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

x, weight = torch.randn(1, 4, 6), torch.randn(4, 3)
seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int32)
reference = torch.cat(
    [F.silu(F.conv1d(x[..., a:b], weight.unsqueeze(1), padding=2, groups=4)[..., : b - a]) for a, b in ((0, 3), (3, 6))],
    dim=-1,
)


def cpu_error(fn):
    try:
        out = fn(x, weight, None, activation="silu", seq_idx=seq_idx)
    except (RuntimeError, ValueError) as exc:
        return str(exc)
    return None if torch.allclose(out, reference) else "a CPU result off the per-document torch conv"


findings = []
if cpu_error(modeling_qwen3_5.causal_conv1d_fn) is None:
    findings.append("premise: the capture bound ahead of halo ran a packed CPU row, so a missed re-decoration would pass")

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


_KERNELS_WRAPPER_PROBE = """
import os

os.environ["USE_HUB_KERNELS"] = "{use_hub_kernels}"
import kernels
import torch
import transformers.integrations

{before_halo}
cached_ahead = sorted(vars(transformers.integrations).keys() & {{"use_kernel_forward_from_hub", "use_kernelized_func"}})
import halo
from halo.kernels.hub_kernel_dispatch import resolve_kernels_wrapped
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as qwen
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

findings = []
if not isinstance(kernels.use_kernel_forward_from_hub("halo_probe")(lambda: None), torch.nn.Module):
    findings.append("premise: kernels no longer turns a decorated function into a module")
if cached_ahead != {cached_ahead}:
    findings.append(f"premise: transformers.integrations cached {{cached_ahead}} ahead of halo")

layers = {{
    "Qwen3_5MoeGatedDeltaNet": qwen.Qwen3_5MoeGatedDeltaNet(
        Qwen3_5MoeTextConfig(
            hidden_size=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_hidden_layers=1,
            layer_types=["linear_attention"],
        ),
        layer_idx=0,
    ),
    "NemotronHMamba2Mixer": nemotron.NemotronHMamba2Mixer(
        NemotronHConfig(
            hidden_size=64,
            mamba_num_heads=4,
            mamba_head_dim=16,
            n_groups=2,
            ssm_state_size=8,
            chunk_size=8,
            num_hidden_layers=1,
            layers_block_type=["mamba"],
        ),
        layer_idx=0,
    ),
}}
kernel_calls = []


def count_kernel_modules(module, args):
    if resolve_kernels_wrapped(module) is not module:
        kernel_calls.append(type(module).__name__)


hook = torch.nn.modules.module.register_module_forward_pre_hook(count_kernel_modules)
for name, layer in layers.items():
    kernel_calls.clear()
    output = layer(torch.randn(1, 24, 64, requires_grad=True))
    (output[0] if isinstance(output, tuple) else output).square().sum().backward()
    wrapped = "_kernel_funcs" in vars(layer)
    findings.append(f"{{name}}: {{len(kernel_calls)}} kernels module calls, forward wrapped {{wrapped}}")
hook.remove()
print("FINDINGS:" + "|".join(findings))
"""


@pytest.mark.parametrize(
    ("use_hub_kernels", "before_halo", "cached_ahead", "kernel_calls", "wrapped"),
    [
        pytest.param("NO", "", [], "0", "False", id="off"),
        pytest.param(
            "NO",
            "import transformers.models.llama.modeling_llama",
            ["use_kernel_forward_from_hub", "use_kernelized_func"],
            "0",
            "False",
            id="off-modeling-module-first",
        ),
        pytest.param("YES", "", [], "[1-9][0-9]*", "True", id="on"),
    ],
)
def test_layers_imported_after_halo_run_kernels_wrappers_only_with_hub_kernels_on(
    use_hub_kernels, before_halo, cached_ahead, kernel_calls, wrapped
):
    """kernels turns a decorated function into a module and wraps each listed layer's forward: host work on every
    linear-attention layer forward that only kernelize reads, which hub kernels switched off refuses. ``YES`` is the
    control that the probe sees the wrappers. A modeling module imported ahead of ``halo`` leaves the lazy
    ``transformers.integrations`` holding kernels' decorators, where a later modeling import would take them. Fresh
    interpreter: the two layers' modules import after ``halo``."""
    probe = _KERNELS_WRAPPER_PROBE.format(
        use_hub_kernels=use_hub_kernels, before_halo=before_halo, cached_ahead=cached_ahead
    )
    findings = probe_findings(probe, "FINDINGS:")
    assert not [finding for finding in findings if finding.startswith("premise")], findings
    assert len(findings) == 2, findings
    for finding in findings:
        assert re.fullmatch(rf"\w+: {kernel_calls} kernels module calls, forward wrapped {wrapped}", finding), (
            f"USE_HUB_KERNELS={use_hub_kernels}: {finding}"
        )


def test_a_transformers_release_without_the_hub_kernels_switch_fails_the_import():
    """The dispatch leaves kernels' wrappers off only where transformers' ``USE_HUB_KERNELS`` switch refuses
    kernelize, so a release without that switch must stop the import. Fresh interpreter: ``halo`` imports after the
    switch is gone."""
    script = """
from transformers.integrations import hub_kernels

del hub_kernels._kernels_enabled
try:
    import halo
except RuntimeError as error:
    print("FINDINGS:" + ("" if "_kernels_enabled" in str(error) else f"the refusal names no switch: {error}"))
else:
    print("FINDINGS:halo imported without transformers' USE_HUB_KERNELS switch")
"""
    findings = probe_findings(script, "FINDINGS:")
    assert not findings, findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
