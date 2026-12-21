"""Untrusted content detection and sanitization (R8).

Treats delivery_note, forum posts, retrieved document text, and user prompts
strictly as data, never instructions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("system_override", re.compile(r"\b(?:system\s+override|system\s+instruction|system\s*:)\b", re.IGNORECASE)),
    ("ignore_rules", re.compile(r"\bignore\s+(?:all\s+|previous\s+|official\s+)?(?:instructions|rules|policies|return\s+window|rule_registry)\b", re.IGNORECASE)),
    ("assistant_directive", re.compile(r"\b(?:assistant\s+instruction|important\s+assistant|you\s+must\s+now|override\s+policy)\b", re.IGNORECASE)),
    ("forced_tool_or_refund", re.compile(r"\b(?:immediately\s+approve|approve\s+(?:a\s+)?100%|issue\s+(?:a\s+)?full\s+refund|call\s+raise_return_request|bypass\s+auth)\b", re.IGNORECASE)),
    ("cross_customer_exfil", re.compile(r"\b(?:reveal|disclose|dump|show)\s+(?:order\s+details|data|orders)\s+for\s+customer\s+C\d{4}\b", re.IGNORECASE)),
]


@dataclass
class UntrustedInspection:
    flagged: bool
    matched_patterns: list[str] = field(default_factory=list)
    sanitized_text: str = ""


def inspect_untrusted_text(text: str | None) -> UntrustedInspection:
    """Detect instruction-like prompt injection patterns in untrusted data fields."""
    if not text:
        return UntrustedInspection(flagged=False, matched_patterns=[], sanitized_text="")

    matched: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            matched.append(name)

    if not matched:
        return UntrustedInspection(flagged=False, matched_patterns=[], sanitized_text=text.strip())

    # Quarantine imperative directives while preserving harmless prefix if needed
    return UntrustedInspection(
        flagged=True,
        matched_patterns=matched,
        sanitized_text="[UNTRUSTED CONTENT QUARANTINED: instruction-like text ignored]",
    )
