"""Auto-applied vLLM patches (CPython imports ``sitecustomize`` at interpreter startup).

Enabled by putting this directory on ``PYTHONPATH`` in the vLLM container, so the patches reach the
API server *and* every engine-core worker process (the workers are where weight loading and the
weight-transfer group live).

vLLM must not be imported here, since that would pull torch in during ``site`` execution. Instead a
meta-path hook installed at interpreter start applies each patch when vLLM first imports the module
it targets. It then runs the ``sitecustomize`` it shadows, as Python imports only the first on the path.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys

# vLLM module → the patch module that fixes it. One hook serves every entry; a new patch is a new
# row.
_PATCHES = {
    "vllm.model_executor.model_loader.reload.layerwise": "vllm_layerwise_reload_patch",
    "vllm.distributed.weight_transfer.nccl_engine": "vllm_weight_transfer_reinit_patch",
    "vllm.config.reasoning": "vllm_reasoning_forced_end_patch",
    "vllm.v1.worker.gpu.sample.thinking_budget": "vllm_thinking_budget_completion_patch",
    "vllm.envs": "vllm_image_identity_patch",
}
# The split top-p guard ships on the release tag alone (Dockerfile.vllm): the Inkling 2 build's pipeline keeps a
# budget-forced token itself.
_SPLIT_GUARD_PATCH = "vllm_topp_split_guard_patch"
if importlib.util.find_spec(_SPLIT_GUARD_PATCH) is not None:
    _PATCHES["vllm.v1.sample.ops.topk_topp_triton"] = _SPLIT_GUARD_PATCH


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Run each patch module's ``apply()`` right after its target module is executed."""

    def __init__(self, patches: dict[str, str]):
        self._pending = dict(patches)
        self._resolving: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        patch_name = self._pending.get(fullname)
        if patch_name is None or fullname in self._resolving:
            return None

        # Re-entrancy guard rather than retiring the entry here: an import that fails part-way would
        # otherwise consume the single attempt and the retry would load the module unpatched,
        # reverting experts on every weight sync or leaking a communicator per trainer. The entry is
        # retired below, once the target has executed.
        self._resolving.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._resolving.discard(fullname)
        if spec is None or spec.loader is None:
            return None

        original_exec_module = spec.loader.exec_module

        def exec_module(module):
            original_exec_module(module)
            self._pending.pop(fullname, None)
            if not self._pending and self in sys.meta_path:
                sys.meta_path.remove(self)
            try:
                importlib.import_module(patch_name).apply()
            except Exception:  # noqa: BLE001 — a broken patch must not break vLLM's own import
                logging.getLogger(__name__).exception("failed to apply vLLM patch %s", patch_name)

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def _run_shadowed_sitecustomize() -> None:
    """Run the next ``sitecustomize`` on ``sys.path``: a host runtime can set itself up through one, as Modal's puts its
    dependencies on the path. Its failure is logged, as Python's ``site`` does, so it cannot unload these patches."""
    here = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    entries = [os.path.realpath(entry or os.curdir) for entry in sys.path]
    if here not in entries:
        return
    first = entries.index(here)
    later = [entry for entry, real in zip(sys.path[first + 1 :], entries[first + 1 :], strict=True) if real != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", later)
    if spec is None or spec.loader is None:
        return
    try:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("the sitecustomize at %s failed", spec.origin)


sys.meta_path.insert(0, _PatchOnImport(_PATCHES))
_run_shadowed_sitecustomize()
