#!/usr/bin/env python
"""A forward's logits, training or eval, survive the scoped Liger cross-entropy, whose kernel writes its gradient into
the plane it scores and zeros over the ignored rows. fp32 logits pass transformers' upcast as they are, and a gradient
plane reads as an accuracy of 0 and an entropy near ln(vocab). Liger's Triton kernel runs under ``TRITON_INTERPRET=1`` in a fresh process
(``tests/common/liger_logits.py``)."""

import pytest

from tests.common.liger_logits import CASES, FP32_LOGIT_CASES
from tests.common.repo import probe_findings

_MARKER = "LIGER_LOGITS_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common import liger_logits
liger_logits.patch_on_cpu(tracked={tracked})
print({marker!r} + "|".join(liger_logits.{check}))
"""


def _findings(check: str, *, tracked: bool = True) -> list[str]:
    return probe_findings(_PROBE.format(tracked=tracked, marker=_MARKER, check=check), _MARKER)


def test_a_forward_with_labels_returns_its_own_logits_and_torchs_loss_and_gradients():
    findings = _findings("forward_findings()")
    assert not findings, "\n".join(findings)


def test_sft_logs_the_accuracy_and_entropy_of_the_logits_its_model_computed(tmp_path):
    findings = _findings(f"trainer_findings({str(tmp_path)!r})")
    assert not findings, "\n".join(findings)


def test_the_forward_check_sees_liger_write_into_fp32_logits_when_the_loss_is_untracked():
    """The negative control: with the loss property transformers ships, every fp32-logit case reports its training and
    eval logits overwritten, and a bf16 one nothing."""
    findings = _findings("forward_findings()", tracked=False)
    for name in CASES:
        reported = [finding for finding in findings if finding.startswith(f"{name}:")]
        if name in FP32_LOGIT_CASES:
            assert any("training forward's logits" in f for f in reported), (name, findings)
            assert any("own fp32 logits" in f for f in reported), (name, findings)
            assert any("eval forward's logits" in f for f in reported), (name, findings)
        else:
            assert not reported, (name, findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
