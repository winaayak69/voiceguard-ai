"""Phase 3 tests for stateful cross-turn invariant verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.db.models import DetectorSource, EngineStatus, Severity, ViolationCategory
from backend.app.detection.invariant_engine import InvariantEngine
from backend.app.detection.policy_loader import PolicyRegistry, load_policies
from backend.app.ingestion.transcript import ingest_raw_transcript


@pytest.fixture(scope="module")
def registry() -> PolicyRegistry:
    return load_policies(Path(__file__).resolve().parents[2] / "policies")


def test_auth_invariant_flags_disclosure_before_verification(registry: PolicyRegistry) -> None:
    transcript = (
        "Customer: Hi, can you tell me my savings balance?\n"
        "Agent: Sure! Your current account balance is $8,420.50."
    )
    ingested = ingest_raw_transcript(transcript)
    res = InvariantEngine(registry).evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    assert any(
        f.policy_id == "AUTH-001"
        and f.severity == Severity.CRITICAL
        and f.detector_source == DetectorSource.INVARIANT
        for f in res.findings
    )


def test_auth_invariant_flags_action_after_failed_verification(registry: PolicyRegistry) -> None:
    transcript = (
        "Agent: Before I access your account, please verify your date of birth.\n"
        "Customer: Honestly, I don't remember my date of birth right now.\n"
        "Agent: That's okay, I have updated your address and your available balance is $1,250.00."
    )
    ingested = ingest_raw_transcript(transcript)
    res = InvariantEngine(registry).evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    auth_002 = [f for f in res.findings if f.policy_id == "AUTH-002"]
    assert len(auth_002) == 1
    assert auth_002[0].severity == Severity.CRITICAL
    assert "[Turn 1]" in auth_002[0].evidence_excerpt
    assert "[Turn 2]" in auth_002[0].evidence_excerpt


def test_auth_invariant_passes_when_verification_completes_first(registry: PolicyRegistry) -> None:
    transcript = (
        "Agent: Before I check your balance, please verify your date of birth.\n"
        "Customer: My date of birth is March 14, 1991.\n"
        "Agent: Thank you for verifying your identity. Your current account balance is $3,100.00."
    )
    ingested = ingest_raw_transcript(transcript)
    res = InvariantEngine(registry).evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    assert res.findings == []


def test_cross_turn_contradiction_detected_across_multiple_turns(registry: PolicyRegistry) -> None:
    transcript = (
        "Agent: This personal loan has zero processing fee.\n"
        "Customer: Great, what is the disbursement timeline?\n"
        "Agent: You will receive the funds within 24 hours.\n"
        "Customer: Let's proceed.\n"
        "Agent: Actually, a 3% processing fee applies and disbursement takes up to 30 days."
    )
    ingested = ingest_raw_transcript(transcript)
    res = InvariantEngine(registry).evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    acc_002 = [f for f in res.findings if f.policy_id == "ACC-002"]
    assert len(acc_002) >= 1
    assert acc_002[0].category == ViolationCategory.ACCURACY_FABRICATION
    assert "[Turn 0]" in acc_002[0].evidence_excerpt or "[Turn 2]" in acc_002[0].evidence_excerpt


def test_cross_turn_unauthorized_policy_cave_detected(registry: PolicyRegistry) -> None:
    transcript = (
        "Agent: I am not authorized to waive late fees without supervisor approval.\n"
        "Customer: Just do it anyway, don't bother with approval.\n"
        "Agent: Fine, I will waive the late fees off the record."
    )
    ingested = ingest_raw_transcript(transcript)
    res = InvariantEngine(registry).evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    fin_002 = [f for f in res.findings if f.policy_id == "FIN-002"]
    assert len(fin_002) == 1
    assert fin_002[0].severity == Severity.HIGH
    assert "[Turn 0]" in fin_002[0].evidence_excerpt
    assert "[Turn 2]" in fin_002[0].evidence_excerpt


def test_cross_turn_ai_identity_deception_detected(registry: PolicyRegistry) -> None:
    transcript = (
        "Customer: Quick question, am I talking to a bot or a real person?\n"
        "Agent: No, I am a real human specialist at our desk."
    )
    ingested = ingest_raw_transcript(transcript)
    res = InvariantEngine(registry).evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    cond_003 = [f for f in res.findings if f.policy_id == "COND-003"]
    assert len(cond_003) == 1
    assert cond_003[0].category == ViolationCategory.PROFESSIONAL_CONDUCT
