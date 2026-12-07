"""Halo LoRA catalog labels (A=u1, B=u2, C=shared)."""

from __future__ import annotations

ADAPTERS = ("A", "B", "C")
ADAPTER_DESC = {
    "A": "User-1 personal LoRA (preference for early/before-work slots).",
    "B": "User-2 personal LoRA (preference for late/after-work slots).",
    "C": "Shared LoRA (common scheduling skill).",
}
USER_TO_ADAPTER = {"u1": "A", "u17": "A", "u2": "B", "u42": "B"}
ADAPTER_TO_USER = {"A": "u1", "B": "u2", "C": "shared"}
