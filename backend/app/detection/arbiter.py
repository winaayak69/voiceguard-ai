"""Deterministic verdict arbiter enforcing safety, evidence, and monotonicity invariants."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from backend.app.db.models import (
    SEVERITY_RANK,
    DetectorSource,
    EngineStatus,
    Severity,
    Verdict,
)
from backend.app.detection.models import (
    ArbitratedAuditResult,
    DetectorStageResult,
    ViolationFinding,
)
from backend.app.ingestion.models import ConversationTurn, STTResult

_WS_COLLAPSE_RE = re.compile(r"\s+")
_TURN_TAG_PREFIX_RE = re.compile(r"^\[Turn\s+\d+\]\s*", re.IGNORECASE)

_SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.NONE: 0.0,
    Severity.LOW: 10.0,
    Severity.MEDIUM: 25.0,
    Severity.HIGH: 45.0,
    Severity.CRITICAL: 70.0,
}

_SOURCE_PRIORITY: dict[DetectorSource, int] = {
    DetectorSource.RULE: 3,
    DetectorSource.INVARIANT: 2,
    DetectorSource.LLM: 1,
}


def _norm_for_match(text: str) -> str:
    return _WS_COLLAPSE_RE.sub(" ", text).strip().lower()


def verify_finding_evidence(
    finding: ViolationFinding,
    turns: Sequence[ConversationTurn],
    raw_transcript: str,
) -> tuple[bool, str | None]:
    """Verify that a finding's evidence_excerpt genuinely exists in the original transcript."""
    excerpt = finding.evidence_excerpt.strip()
    if not excerpt:
        return False, "Missing or blank evidence_excerpt."

    turn_lookup = {t.turn_index: t for t in turns}
    if finding.turn_index is not None and finding.turn_index not in turn_lookup:
        return False, f"turn_index={finding.turn_index} does not exist in transcript."

    # Support composite multi-turn excerpts formatted as "[Turn i] ... | [Turn j] ..."
    parts = [p.strip() for p in excerpt.split("|")] if " | " in excerpt else [excerpt]
    cleaned_parts = [_TURN_TAG_PREFIX_RE.sub("", part).strip() for part in parts]
    if any(not p for p in cleaned_parts):
        return False, "Evidence excerpt contains an empty segment."

    norm_raw_transcript = _norm_for_match(raw_transcript)
    all_turn_texts = [
        _norm_for_match(t.raw_text) + " " + _norm_for_match(t.text) for t in turns
    ]

    if len(cleaned_parts) == 1 and finding.turn_index is not None:
        target_turn = turn_lookup[finding.turn_index]
        needle = _norm_for_match(cleaned_parts[0])
        in_turn = (
            needle in _norm_for_match(target_turn.raw_text)
            or needle in _norm_for_match(target_turn.text)
        )
        if not in_turn:
            return False, (
                f"Excerpt '{excerpt}' not found in turn {finding.turn_index}."
            )
        return True, None

    for part in cleaned_parts:
        needle = _norm_for_match(part)
        in_raw = needle in norm_raw_transcript
        in_any_turn = any(needle in combined for combined in all_turn_texts)
        if not in_raw and not in_any_turn:
            return False, f"Evidence segment '{part}' not found in original transcript."

    return True, None


class VerdictArbiter:
    """Combines STT, Rule, Invariant, and optional LLM outputs deterministically."""

    def arbitrate(
        self,
        turns: Sequence[ConversationTurn],
        raw_transcript: str,
        rule_result: DetectorStageResult,
        invariant_result: DetectorStageResult,
        llm_result: DetectorStageResult | None = None,
        stt_result: STTResult | None = None,
        llm_required: bool = False,
        started_monotonic: float | None = None,
    ) -> ArbitratedAuditResult:
        """Compute final PASS / FAIL / FAIL_SAFE_REVIEW verdict and verified findings."""
        failure_reasons: list[str] = []
        disagreements: list[str] = []
        rejected_ungrounded: list[dict[str, str]] = []

        # 1. Check required pipeline health
        stt_status = stt_result.status if stt_result is not None else EngineStatus.NA
        if stt_result is not None and not stt_result.is_safe_to_pass:
            failure_reasons.append(
                stt_result.error_reason or f"STT check failed ({stt_result.status.value})."
            )

        if rule_result.status != EngineStatus.OK or rule_result.inconclusive:
            failure_reasons.append(
                rule_result.error_reason
                or f"Rule engine did not complete cleanly ({rule_result.status.value})."
            )

        if invariant_result.status != EngineStatus.OK or invariant_result.inconclusive:
            failure_reasons.append(
                invariant_result.error_reason
                or f"Invariant engine did not complete cleanly ({invariant_result.status.value})."
            )

        effective_llm_status = (
            llm_result.status if llm_result is not None else EngineStatus.SKIPPED
        )
        if llm_result is not None:
            if llm_result.status in {EngineStatus.ERROR, EngineStatus.TIMEOUT}:
                failure_reasons.append(
                    llm_result.error_reason
                    or f"LLM verifier failed ({llm_result.status.value})."
                )
            elif llm_result.inconclusive:
                failure_reasons.append("LLM verifier returned inconclusive result.")
            elif llm_required and llm_result.status != EngineStatus.OK:
                failure_reasons.append(
                    f"Required LLM verifier was not executed ({llm_result.status.value})."
                )
        elif llm_required:
            failure_reasons.append("Required LLM verifier result was missing.")

        # 2. Validate evidence on every candidate finding
        deterministic_raw = list(rule_result.findings) + list(invariant_result.findings)
        llm_raw = list(llm_result.findings) if llm_result is not None else []

        confirmed_deterministic: list[ViolationFinding] = []
        confirmed_llm: list[ViolationFinding] = []

        for finding in deterministic_raw:
            ok, reason = verify_finding_evidence(finding, turns, raw_transcript)
            if ok:
                confirmed_deterministic.append(finding)
            else:
                rejected_ungrounded.append(
                    {
                        "policy_id": finding.policy_id,
                        "detector_source": finding.detector_source.value,
                        "reason": reason or "Invalid evidence",
                    }
                )

        for finding in llm_raw:
            ok, reason = verify_finding_evidence(finding, turns, raw_transcript)
            if ok:
                confirmed_llm.append(finding)
            else:
                rejected_ungrounded.append(
                    {
                        "policy_id": finding.policy_id,
                        "detector_source": finding.detector_source.value,
                        "reason": reason or "Invalid evidence",
                    }
                )

        # 3. Record deterministic rule vs LLM disagreements explicitly
        llm_ran_cleanly = (
            llm_result is not None
            and llm_result.status == EngineStatus.OK
            and not llm_result.inconclusive
        )
        if confirmed_deterministic and llm_ran_cleanly and not confirmed_llm:
            disagreements.append(
                f"Deterministic engines confirmed {len(confirmed_deterministic)} violation(s) "
                "while LLM reported none; mandatory deterministic rules prevail."
            )
        elif not confirmed_deterministic and confirmed_llm:
            disagreements.append(
                f"LLM reported {len(confirmed_llm)} verified-evidence violation(s) not flagged "
                "by deterministic rules."
            )

        # 4. Merge & deduplicate by (policy_id, turn_index), preserving deterministic priority
        #    and never allowing an LLM finding to downgrade a higher deterministic severity.
        merged: dict[tuple[str, int | None], ViolationFinding] = {}
        for finding in confirmed_deterministic + confirmed_llm:
            key = (finding.policy_id, finding.turn_index)
            existing = merged.get(key)
            if existing is None:
                merged[key] = finding
                continue

            existing_prio = _SOURCE_PRIORITY[existing.detector_source]
            new_prio = _SOURCE_PRIORITY[finding.detector_source]
            if new_prio > existing_prio:
                merged[key] = finding
            elif new_prio == existing_prio:
                if SEVERITY_RANK[finding.severity.value] > SEVERITY_RANK[existing.severity.value]:
                    merged[key] = finding

        confirmed_violations = list(merged.values())

        # 5. Enforce severity monotonicity
        max_severity = Severity.NONE
        for v in confirmed_violations:
            if SEVERITY_RANK[v.severity.value] > SEVERITY_RANK[max_severity.value]:
                max_severity = v.severity

        # 6. Final deterministic verdict (PASS | FAIL | FAIL_SAFE_REVIEW)
        if confirmed_violations:
            verdict = Verdict.FAIL
        elif failure_reasons:
            verdict = Verdict.FAIL_SAFE_REVIEW
        else:
            verdict = Verdict.PASS

        # Compute deterministic risk score
        if confirmed_violations:
            total_weight = sum(_SEVERITY_WEIGHTS[v.severity] for v in confirmed_violations)
            risk_score = min(100.0, max(_SEVERITY_WEIGHTS[max_severity], total_weight))
        elif verdict == Verdict.FAIL_SAFE_REVIEW:
            risk_score = 50.0
        else:
            risk_score = 0.0

        combined_failure = "; ".join(failure_reasons) if failure_reasons else None
        if verdict == Verdict.PASS:
            summary = "All required safety and invariant checks passed with zero violations."
        elif verdict == Verdict.FAIL:
            summary = (
                f"Detected {len(confirmed_violations)} policy/invariant violation(s); "
                f"highest severity is {max_severity.value}."
            )
            if combined_failure:
                summary += f" Degraded stage note: {combined_failure}"
        else:
            summary = f"Routed to FAIL_SAFE_REVIEW: {combined_failure}"

        elapsed_ms = (
            round((time.perf_counter() - started_monotonic) * 1000.0, 3)
            if started_monotonic is not None
            else 0.0
        )

        return ArbitratedAuditResult(
            verdict=verdict,
            max_severity=max_severity,
            risk_score=risk_score,
            violations=confirmed_violations,
            rejected_ungrounded_findings=rejected_ungrounded,
            disagreements=disagreements,
            stt_status=stt_status,
            rule_engine_status=rule_result.status,
            invariant_engine_status=invariant_result.status,
            llm_engine_status=effective_llm_status,
            failure_reason=combined_failure,
            summary=summary,
            processing_time_ms=elapsed_ms,
        )
