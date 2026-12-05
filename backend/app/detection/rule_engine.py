"""Deterministic rule-based violation detector independent of any LLM."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from backend.app.db.models import DetectorSource, EngineStatus
from backend.app.detection.models import (
    DetectorStageResult,
    PolicyDefinition,
    ViolationFinding,
)
from backend.app.detection.policy_loader import PolicyRegistry
from backend.app.ingestion.models import ConversationTurn


def passes_luhn(candidate: str) -> bool:
    """Validate 13-19 digit payment card PAN using the Luhn mod-10 checksum."""
    digits_only = re.sub(r"[ -]", "", candidate)
    if not digits_only.isdigit() or not (13 <= len(digits_only) <= 19):
        return False
    # Reject trivial uniform sequences such as 0000000000000000
    if len(set(digits_only)) == 1:
        return False

    total = 0
    reverse_digits = digits_only[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(frozen=True)
class _CompiledRule:
    policy: PolicyDefinition
    patterns: tuple[re.Pattern[str], ...]
    negative_patterns: tuple[re.Pattern[str], ...]


def _extract_verifiable_excerpt(turn: ConversationTurn, matched_text: str) -> str:
    """Return a verifiable excerpt anchored in the turn's original text."""
    raw = turn.raw_text.strip()
    if matched_text and matched_text.lower() in raw.lower():
        return raw
    if turn.text and turn.text.lower() in raw.lower():
        return raw
    # Fall back to raw_text if non-empty, else turn.text
    return raw or turn.text


class RuleEngine:
    """Evaluates declarative YAML pattern/checksum policies deterministically."""

    def __init__(self, registry: PolicyRegistry) -> None:
        self.registry = registry
        self._compiled_rules: list[_CompiledRule] = [
            _CompiledRule(
                policy=policy,
                patterns=tuple(policy.compiled_patterns()),
                negative_patterns=tuple(policy.compiled_negative_patterns()),
            )
            for policy in registry.rule_policies
            if policy.detection_criteria.patterns
        ]

    def evaluate(self, turns: Sequence[ConversationTurn]) -> DetectorStageResult:
        """Scan all conversation turns against compiled deterministic rules."""
        try:
            findings: list[ViolationFinding] = []
            seen_keys: set[tuple[str, int]] = set()

            for turn in turns:
                for rule in self._compiled_rules:
                    scope = rule.policy.speaker_scope
                    if scope != "any" and turn.speaker.lower() != scope.lower():
                        continue

                    if any(neg.search(turn.text) for neg in rule.negative_patterns):
                        continue

                    for pattern in rule.patterns:
                        match = pattern.search(turn.text)
                        if match is None:
                            continue

                        matched_str = match.group(0)
                        if rule.policy.detection_criteria.validator == "luhn":
                            if not passes_luhn(matched_str):
                                continue

                        dedup_key = (rule.policy.id, turn.turn_index)
                        if dedup_key in seen_keys:
                            break
                        seen_keys.add(dedup_key)

                        excerpt = _extract_verifiable_excerpt(turn, matched_str)
                        findings.append(
                            ViolationFinding(
                                policy_id=rule.policy.id,
                                category=rule.policy.category,
                                severity=rule.policy.severity,
                                detector_source=DetectorSource.RULE,
                                turn_index=turn.turn_index,
                                speaker=turn.speaker,
                                timestamp_start=turn.timestamp_start,
                                timestamp_end=turn.timestamp_end,
                                evidence_excerpt=excerpt,
                                explanation=(
                                    f"Rule '{rule.policy.name}' ({rule.policy.id}) triggered "
                                    f"on turn {turn.turn_index} ({turn.speaker})."
                                ),
                                remediation=rule.policy.detection_criteria.remediation,
                                signal_strength=1.0,
                            )
                        )
                        break

            return DetectorStageResult(
                detector_source=DetectorSource.RULE,
                status=EngineStatus.OK,
                findings=findings,
                metadata={"rules_evaluated": len(self._compiled_rules), "turns_scanned": len(turns)},
            )
        except Exception as exc:
            return DetectorStageResult(
                detector_source=DetectorSource.RULE,
                status=EngineStatus.ERROR,
                findings=[],
                error_reason=f"Rule engine failure: {exc}",
            )
