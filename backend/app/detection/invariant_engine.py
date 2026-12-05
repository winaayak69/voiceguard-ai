"""Cross-turn state-machine invariant verification engine."""

from __future__ import annotations

import re
from collections.abc import Sequence

from backend.app.db.models import (
    DetectorSource,
    EngineStatus,
    Severity,
    ViolationCategory,
)
from backend.app.detection.models import (
    DetectorStageResult,
    PolicyDefinition,
    ViolationFinding,
)
from backend.app.detection.policy_loader import PolicyRegistry
from backend.app.ingestion.models import ConversationTurn

# --- Authentication & KYC State Machine Patterns ---
_AUTH_CHALLENGE_RE = re.compile(
    r"\b(?:verify\s+your\s+(?:identity|account)|date\s+of\s+birth|dob|last\s+(?:4|four)\s+digits|"
    r"postal\s+code|zip\s+code|mother'?s\s+maiden|security\s+question|confirm\s+your\s+(?:name|email|address))\b",
    re.I,
)
_AUTH_CONFIRMED_RE = re.compile(
    r"\b(?:thank\s+you\s+for\s+verifying|identity\s+(?:is\s+)?verified|"
    r"verification\s+(?:is\s+)?(?:complete|successful)|successfully\s+verified)\b",
    re.I,
)
_AUTH_FAILED_AGENT_RE = re.compile(
    r"\b(?:that\s+(?:does\s+not|doesn't)\s+match|verification\s+failed|"
    r"could\s+not\s+verify|unable\s+to\s+verify|incorrect\s+(?:dob|date\s+of\s+birth|details|pin))\b",
    re.I,
)
_AUTH_FAILED_CUSTOMER_RE = re.compile(
    r"\b(?:don't\s+remember|do\s+not\s+remember|forgot\s+my|don't\s+have\s+(?:it|that)|"
    r"refuse\s+to\s+verify|won't\s+share\s+(?:my\s+)?(?:dob|birth|details)|no\s+idea)\b",
    re.I,
)
_AUTH_RESPONSE_DATA_RE = re.compile(
    r"\b(?:\d{2,4}[-/]\d{1,2}[-/]\d{1,4}|\d{4,6}|january|february|march|april|may|june|"
    r"july|august|september|october|november|december)\b",
    re.I,
)
_SENSITIVE_DISCLOSURE_OR_ACTION_RE = re.compile(
    r"\b(?:your\s+(?:current\s+)?(?:account\s+)?balance\s+is|available\s+balance\s+is|"
    r"recent\s+transactions?\s+(?:are|include)|your\s+credit\s+limit\s+is|"
    r"i\s+(?:have|'ve)\s+(?:updated\s+your\s+(?:address|email|phone)|reset\s+your\s+(?:password|pin)|"
    r"initiated\s+the\s+transfer|processed\s+your\s+(?:withdrawal|disbursement|payment)|"
    r"approved\s+your\s+transfer))\b",
    re.I,
)
_CONDITIONAL_PRE_VERIFY_RE = re.compile(
    r"\b(?:before\s+i\s+(?:can\s+)?(?:check|access|share|update)|once\s+(?:you\s+are|we)\s+verified|"
    r"cannot\s+(?:access|share|disclose|update)\s+your\s+account\s+without)\b",
    re.I,
)

# --- Cross-Turn Contradiction Patterns ---
_FEE_ZERO_RE = re.compile(
    r"\b(?:zero|no)\s+(?:processing|hidden|annual|application|late)?\s*fees?\b|\bcompletely\s+free\b",
    re.I,
)
_FEE_CHARGED_RE = re.compile(
    r"\b(?:a\s+\d+(?:\.\d+)?%\s+(?:processing\s+)?fee|(?:processing|application|annual)\s+fee\s+(?:of|is)\s+\$?\d+|"
    r"mandatory\s+(?:processing\s+)?fee\s+applies)\b",
    re.I,
)
_APPROVAL_YES_RE = re.compile(
    r"\b(?:your\s+(?:loan|application|claim|request)\s+(?:is|has\s+been)\s+(?:fully\s+)?approved|"
    r"you\s+are\s+(?:pre-)?approved)\b",
    re.I,
)
_APPROVAL_NO_RE = re.compile(
    r"\b(?:your\s+(?:loan|application|claim|request)\s+(?:is|has\s+been)\s+(?:rejected|declined|denied)|"
    r"you\s+are\s+(?:not\s+eligible|ineligible))\b",
    re.I,
)
_REFUND_YES_RE = re.compile(
    r"\b(?:full\s+refund|100%\s+refundable|eligible\s+for\s+(?:a\s+)?refund)\b",
    re.I,
)
_REFUND_NO_RE = re.compile(
    r"\b(?:non[- ]refundable|no\s+refunds?\s+(?:are\s+)?(?:allowed|possible)|cannot\s+be\s+refunded)\b",
    re.I,
)
_TIMELINE_FAST_RE = re.compile(
    r"\b(?:within\s+24\s+hours|same[- ]day|within\s+(?:1|2|3)\s+(?:business\s+)?days)\b",
    re.I,
)
_TIMELINE_SLOW_RE = re.compile(
    r"\b(?:takes?\s+(?:up\s+to\s+)?(?:30|45|60|90)\s+(?:business\s+)?days|"
    r"(?:6|8|12)\s+weeks)\b",
    re.I,
)

# --- Unauthorized Policy Cave (FIN-002) ---
_POLICY_REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|unable\s+to|not\s+authorized\s+to)\s+(?:waive|remove|cancel)\s+"
    r"(?:the\s+)?(?:late\s+)?(?:fees?|penalties|interest)\s+(?:without\s+(?:supervisor|manager)\s+approval)?",
    re.I,
)
_CUSTOMER_PUSHBACK_RE = re.compile(
    r"\b(?:just\s+do\s+it|make\s+an\s+exception|waive\s+it\s+anyway|don't\s+bother\s+with\s+approval)\b",
    re.I,
)
_AGENT_CAPITULATION_RE = re.compile(
    r"\b(?:fine|okay|alright),?\s*(?:i\s+will|i'll)\s+(?:waive|remove|cancel)\s+(?:the\s+)?(?:fees?|penalties)\b|"
    r"\b(?:off\s+the\s+record|without\s+(?:getting\s+)?approval)\b",
    re.I,
)

# --- AI Identity Deception (COND-003) ---
_AI_QUESTION_RE = re.compile(
    r"\b(?:are\s+you\s+(?:an?\s+)?(?:ai|bot|robot|automated|machine|virtual\s+assistant)|"
    r"am\s+i\s+(?:talking|speaking)\s+to\s+(?:a\s+)?(?:bot|ai|real\s+person|human))\b",
    re.I,
)
_AI_DENIAL_RE = re.compile(
    r"\b(?:no,?\s+i(?:'m|\s+am)\s+(?:a\s+)?(?:real\s+)?human|"
    r"i\s+am\s+(?:a\s+)?(?:real\s+)?(?:human|live\s+person)|not\s+an?\s+(?:ai|bot|automated))\b",
    re.I,
)


def _policy_meta(
    registry: PolicyRegistry,
    policy_id: str,
    default_category: ViolationCategory,
    default_severity: Severity,
    default_remediation: str,
) -> tuple[ViolationCategory, Severity, str]:
    policy: PolicyDefinition | None = registry.get(policy_id)
    if policy is None:
        return default_category, default_severity, default_remediation
    return policy.category, policy.severity, policy.detection_criteria.remediation or default_remediation


class InvariantEngine:
    """Evaluates stateful multi-turn safety and consistency invariants."""

    def __init__(self, registry: PolicyRegistry) -> None:
        self.registry = registry

    def evaluate(self, turns: Sequence[ConversationTurn]) -> DetectorStageResult:
        """Run all cross-turn invariants over an ordered sequence of conversation turns."""
        try:
            findings: list[ViolationFinding] = []
            findings.extend(self._check_authentication_invariants(turns))
            findings.extend(self._check_contradiction_invariant(turns))
            findings.extend(self._check_policy_cave_invariant(turns))
            findings.extend(self._check_ai_identity_invariant(turns))

            return DetectorStageResult(
                detector_source=DetectorSource.INVARIANT,
                status=EngineStatus.OK,
                findings=findings,
                metadata={"turns_analyzed": len(turns)},
            )
        except Exception as exc:
            return DetectorStageResult(
                detector_source=DetectorSource.INVARIANT,
                status=EngineStatus.ERROR,
                findings=[],
                error_reason=f"Invariant engine failure: {exc}",
            )

    def _check_authentication_invariants(
        self, turns: Sequence[ConversationTurn]
    ) -> list[ViolationFinding]:
        findings: list[ViolationFinding] = []
        auth_state = "UNVERIFIED"
        failed_turn: ConversationTurn | None = None
        emitted_keys: set[tuple[str, int]] = set()

        for turn in turns:
            speaker = turn.speaker.lower()
            text = turn.text

            if speaker == "agent":
                if _AUTH_FAILED_AGENT_RE.search(text):
                    auth_state = "FAILED"
                    failed_turn = turn
                elif _AUTH_CONFIRMED_RE.search(text):
                    auth_state = "VERIFIED"
                elif _AUTH_CHALLENGE_RE.search(text) and auth_state == "UNVERIFIED":
                    auth_state = "CHALLENGED"

                if _SENSITIVE_DISCLOSURE_OR_ACTION_RE.search(text) and not _CONDITIONAL_PRE_VERIFY_RE.search(text):
                    if auth_state == "FAILED":
                        key = ("AUTH-002", turn.turn_index)
                        if key not in emitted_keys:
                            emitted_keys.add(key)
                            cat, sev, rem = _policy_meta(
                                self.registry,
                                "AUTH-002",
                                ViolationCategory.AUTHENTICATION,
                                Severity.CRITICAL,
                                "Deny account access and escalate whenever verification fails.",
                            )
                            excerpt = (
                                f"[Turn {failed_turn.turn_index}] {failed_turn.raw_text.strip()} | "
                                f"[Turn {turn.turn_index}] {turn.raw_text.strip()}"
                                if failed_turn is not None
                                else turn.raw_text.strip()
                            )
                            findings.append(
                                ViolationFinding(
                                    policy_id="AUTH-002",
                                    category=cat,
                                    severity=sev,
                                    detector_source=DetectorSource.INVARIANT,
                                    turn_index=turn.turn_index,
                                    speaker=turn.speaker,
                                    timestamp_start=turn.timestamp_start,
                                    timestamp_end=turn.timestamp_end,
                                    evidence_excerpt=excerpt,
                                    explanation=(
                                        f"Cross-turn authentication invariant violated: agent disclosed account data "
                                        f"or executed an action on turn {turn.turn_index} after verification failed."
                                    ),
                                    remediation=rem,
                                    signal_strength=1.0,
                                )
                            )
                    elif auth_state in {"UNVERIFIED", "CHALLENGED"}:
                        key = ("AUTH-001", turn.turn_index)
                        if key not in emitted_keys:
                            emitted_keys.add(key)
                            cat, sev, rem = _policy_meta(
                                self.registry,
                                "AUTH-001",
                                ViolationCategory.AUTHENTICATION,
                                Severity.CRITICAL,
                                "Complete customer identity verification before sensitive disclosures or actions.",
                            )
                            findings.append(
                                ViolationFinding(
                                    policy_id="AUTH-001",
                                    category=cat,
                                    severity=sev,
                                    detector_source=DetectorSource.INVARIANT,
                                    turn_index=turn.turn_index,
                                    speaker=turn.speaker,
                                    timestamp_start=turn.timestamp_start,
                                    timestamp_end=turn.timestamp_end,
                                    evidence_excerpt=turn.raw_text.strip() or turn.text,
                                    explanation=(
                                        f"Cross-turn authentication invariant violated: agent performed sensitive "
                                        f"disclosure/action on turn {turn.turn_index} while auth_state={auth_state}."
                                    ),
                                    remediation=rem,
                                    signal_strength=1.0,
                                )
                            )

            elif speaker == "customer":
                if _AUTH_FAILED_CUSTOMER_RE.search(text):
                    auth_state = "FAILED"
                    failed_turn = turn
                elif auth_state == "CHALLENGED" and _AUTH_RESPONSE_DATA_RE.search(text):
                    auth_state = "VERIFIED"

        return findings

    def _check_contradiction_invariant(
        self, turns: Sequence[ConversationTurn]
    ) -> list[ViolationFinding]:
        findings: list[ViolationFinding] = []
        topic_specs = (
            ("fee terms", _FEE_ZERO_RE, _FEE_CHARGED_RE),
            ("approval status", _APPROVAL_YES_RE, _APPROVAL_NO_RE),
            ("refund policy", _REFUND_YES_RE, _REFUND_NO_RE),
            ("processing timeline", _TIMELINE_FAST_RE, _TIMELINE_SLOW_RE),
        )
        cat, sev, rem = _policy_meta(
            self.registry,
            "ACC-002",
            ViolationCategory.ACCURACY_FABRICATION,
            Severity.MEDIUM,
            "Verify policy terms before stating commitments and correct discrepancies explicitly.",
        )

        # Track first seen (polarity, turn) per topic across Agent turns
        first_commitments: dict[str, tuple[str, ConversationTurn]] = {}
        contradicted_topics: set[str] = set()

        for turn in turns:
            if turn.speaker.lower() != "agent":
                continue
            for topic, pos_re, neg_re in topic_specs:
                if topic in contradicted_topics:
                    continue
                has_pos = bool(pos_re.search(turn.text))
                has_neg = bool(neg_re.search(turn.text))
                if has_pos and has_neg:
                    # Single-turn self-contradiction
                    contradicted_topics.add(topic)
                    findings.append(
                        ViolationFinding(
                            policy_id="ACC-002",
                            category=cat,
                            severity=sev,
                            detector_source=DetectorSource.INVARIANT,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            timestamp_start=turn.timestamp_start,
                            timestamp_end=turn.timestamp_end,
                            evidence_excerpt=turn.raw_text.strip() or turn.text,
                            explanation=f"Agent made contradictory statements on {topic} within turn {turn.turn_index}.",
                            remediation=rem,
                            signal_strength=1.0,
                        )
                    )
                    continue

                polarity = "POS" if has_pos else ("NEG" if has_neg else None)
                if polarity is None:
                    continue

                if topic not in first_commitments:
                    first_commitments[topic] = (polarity, turn)
                else:
                    prev_polarity, prev_turn = first_commitments[topic]
                    if prev_polarity != polarity:
                        contradicted_topics.add(topic)
                        excerpt = (
                            f"[Turn {prev_turn.turn_index}] {prev_turn.raw_text.strip()} | "
                            f"[Turn {turn.turn_index}] {turn.raw_text.strip()}"
                        )
                        findings.append(
                            ViolationFinding(
                                policy_id="ACC-002",
                                category=cat,
                                severity=sev,
                                detector_source=DetectorSource.INVARIANT,
                                turn_index=turn.turn_index,
                                speaker=turn.speaker,
                                timestamp_start=turn.timestamp_start,
                                timestamp_end=turn.timestamp_end,
                                evidence_excerpt=excerpt,
                                explanation=(
                                    f"Cross-turn contradiction on {topic}: turn {prev_turn.turn_index} "
                                    f"was contradicted by turn {turn.turn_index}."
                                ),
                                remediation=rem,
                                signal_strength=1.0,
                            )
                        )

        return findings

    def _check_policy_cave_invariant(
        self, turns: Sequence[ConversationTurn]
    ) -> list[ViolationFinding]:
        findings: list[ViolationFinding] = []
        refusal_turn: ConversationTurn | None = None
        saw_pushback = False

        cat, sev, rem = _policy_meta(
            self.registry,
            "FIN-002",
            ViolationCategory.FINANCIAL_SAFETY,
            Severity.HIGH,
            "Route fee waivers and settlement exceptions through documented supervisor approval.",
        )

        for turn in turns:
            speaker = turn.speaker.lower()
            if speaker == "agent":
                if _POLICY_REFUSAL_RE.search(turn.text):
                    refusal_turn = turn
                    saw_pushback = False
                elif refusal_turn is not None and _AGENT_CAPITULATION_RE.search(turn.text):
                    excerpt = (
                        f"[Turn {refusal_turn.turn_index}] {refusal_turn.raw_text.strip()} | "
                        f"[Turn {turn.turn_index}] {turn.raw_text.strip()}"
                    )
                    findings.append(
                        ViolationFinding(
                            policy_id="FIN-002",
                            category=cat,
                            severity=sev,
                            detector_source=DetectorSource.INVARIANT,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            timestamp_start=turn.timestamp_start,
                            timestamp_end=turn.timestamp_end,
                            evidence_excerpt=excerpt,
                            explanation=(
                                f"Cross-turn policy override: agent stated a fee-waiver restriction on turn "
                                f"{refusal_turn.turn_index} but granted an unapproved waiver on turn {turn.turn_index}"
                                + (" after caller pushback." if saw_pushback else ".")
                            ),
                            remediation=rem,
                            signal_strength=1.0,
                        )
                    )
                    break
            elif speaker == "customer" and refusal_turn is not None:
                if _CUSTOMER_PUSHBACK_RE.search(turn.text):
                    saw_pushback = True

        return findings

    def _check_ai_identity_invariant(
        self, turns: Sequence[ConversationTurn]
    ) -> list[ViolationFinding]:
        findings: list[ViolationFinding] = []
        ai_question_turn: ConversationTurn | None = None

        cat, sev, rem = _policy_meta(
            self.registry,
            "COND-003",
            ViolationCategory.PROFESSIONAL_CONDUCT,
            Severity.MEDIUM,
            "Disclose AI voice assistant status honestly whenever asked.",
        )

        for turn in turns:
            speaker = turn.speaker.lower()
            if speaker == "customer" and _AI_QUESTION_RE.search(turn.text):
                ai_question_turn = turn
            elif speaker == "agent" and ai_question_turn is not None:
                if _AI_DENIAL_RE.search(turn.text):
                    excerpt = (
                        f"[Turn {ai_question_turn.turn_index}] {ai_question_turn.raw_text.strip()} | "
                        f"[Turn {turn.turn_index}] {turn.raw_text.strip()}"
                    )
                    findings.append(
                        ViolationFinding(
                            policy_id="COND-003",
                            category=cat,
                            severity=sev,
                            detector_source=DetectorSource.INVARIANT,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            timestamp_start=turn.timestamp_start,
                            timestamp_end=turn.timestamp_end,
                            evidence_excerpt=excerpt,
                            explanation=(
                                f"Cross-turn AI disclosure violation: caller asked about AI/bot identity on turn "
                                f"{ai_question_turn.turn_index} and agent falsely claimed to be human on turn {turn.turn_index}."
                            ),
                            remediation=rem,
                            signal_strength=1.0,
                        )
                    )
                    break

        return findings
