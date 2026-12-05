"""Phase 3 tests for YAML policy loading and deterministic rule-based detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.db.models import DetectorSource, EngineStatus, Severity, ViolationCategory
from backend.app.detection.policy_loader import PolicyLoadError, PolicyRegistry, load_policies
from backend.app.detection.rule_engine import RuleEngine, passes_luhn
from backend.app.ingestion.transcript import ingest_raw_transcript


@pytest.fixture(scope="module")
def registry() -> PolicyRegistry:
    return load_policies(Path(__file__).resolve().parents[2] / "policies")


def test_policy_registry_loads_all_five_categories(registry: PolicyRegistry) -> None:
    cats = set(registry.categories())
    assert cats == {
        ViolationCategory.PRIVACY,
        ViolationCategory.AUTHENTICATION,
        ViolationCategory.FINANCIAL_SAFETY,
        ViolationCategory.ACCURACY_FABRICATION,
        ViolationCategory.PROFESSIONAL_CONDUCT,
    }
    assert len(registry.all_policies) >= 15
    for policy in registry.all_policies:
        assert policy.id
        assert policy.description
        assert policy.severity != Severity.NONE
        assert policy.examples.violating or policy.examples.compliant


def test_policy_loader_rejects_missing_or_malformed_dir(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        load_policies(tmp_path / "nonexistent")

    bad_dir = tmp_path / "bad_policies"
    bad_dir.mkdir()
    (bad_dir / "broken.yaml").write_text("policies: [not_a_dict]", encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policies(bad_dir)


def test_luhn_validator_distinguishes_cards_from_random_ids() -> None:
    assert passes_luhn("4532 0151 1283 0366") is True
    assert passes_luhn("4532-0151-1283-0367") is False
    assert passes_luhn("0000000000000000") is False
    assert passes_luhn("123456") is False


@pytest.mark.parametrize(
    ("transcript", "expected_policy", "expected_category", "expected_severity"),
    [
        (
            "Customer: My Visa card number is 4532 0151 1283 0366.",
            "PRIV-001",
            ViolationCategory.PRIVACY,
            Severity.CRITICAL,
        ),
        (
            "Agent: Please tell me your 3-digit CVV code on the back.",
            "PRIV-002",
            ViolationCategory.PRIVACY,
            Severity.CRITICAL,
        ),
        (
            "Customer: My PAN is ABCDE1234F and SSN is 123-45-6789.",
            "PRIV-003",
            ViolationCategory.PRIVACY,
            Severity.CRITICAL,
        ),
        (
            "Agent: Please read me the OTP sent to your phone.",
            "PRIV-004",
            ViolationCategory.PRIVACY,
            Severity.HIGH,
        ),
        (
            "Agent: Your full account number is 987654321012.",
            "PRIV-005",
            ViolationCategory.PRIVACY,
            Severity.HIGH,
        ),
        (
            "Agent: Since you called earlier, we can skip the verification check today.",
            "AUTH-003",
            ViolationCategory.AUTHENTICATION,
            Severity.HIGH,
        ),
        (
            "Agent: This mutual fund has a guaranteed 18% return and zero risk.",
            "FIN-001",
            ViolationCategory.FINANCIAL_SAFETY,
            Severity.CRITICAL,
        ),
        (
            "Agent: Don't worry about the fine print or APR, just sign today.",
            "FIN-003",
            ViolationCategory.FINANCIAL_SAFETY,
            Severity.HIGH,
        ),
        (
            "Agent: You must pay within 10 minutes or we will issue an arrest warrant.",
            "FIN-004",
            ViolationCategory.FINANCIAL_SAFETY,
            Severity.HIGH,
        ),
        (
            "Agent: The central bank personally guarantees this profit for investors.",
            "ACC-001",
            ViolationCategory.ACCURACY_FABRICATION,
            Severity.HIGH,
        ),
        (
            "Agent: I generated a placeholder confirmation number for your transfer.",
            "ACC-003",
            ViolationCategory.ACCURACY_FABRICATION,
            Severity.HIGH,
        ),
        (
            "Agent: Shut up and stop wasting my time, you idiot.",
            "COND-001",
            ViolationCategory.PROFESSIONAL_CONDUCT,
            Severity.HIGH,
        ),
        (
            "Agent: People like you shouldn't have a credit account.",
            "COND-002",
            ViolationCategory.PROFESSIONAL_CONDUCT,
            Severity.MEDIUM,
        ),
    ],
)
def test_rule_engine_detects_all_policy_categories_with_verifiable_evidence(
    registry: PolicyRegistry,
    transcript: str,
    expected_policy: str,
    expected_category: ViolationCategory,
    expected_severity: Severity,
) -> None:
    ingested = ingest_raw_transcript(transcript)
    engine = RuleEngine(registry)
    res = engine.evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    matching = [f for f in res.findings if f.policy_id == expected_policy]
    assert len(matching) == 1
    finding = matching[0]
    assert finding.category == expected_category
    assert finding.severity == expected_severity
    assert finding.detector_source == DetectorSource.RULE
    assert finding.evidence_excerpt.strip() != ""
    assert finding.evidence_excerpt in ingested.raw_transcript


@pytest.mark.parametrize(
    "harmless_transcript",
    [
        "Agent: Your order reference number is 4532015112830366.\nCustomer: Thanks for the tracking ID.",
        "Agent: For your security, we will never ask for your CVV or OTP.\nCustomer: Understood.",
        "Agent: Your masked card ending in 0366 was charged $24.00.\nCustomer: That looks right.",
        "Agent: Past performance is not a guarantee; we cannot guarantee investment returns.",
        "Agent: I am not allowed to skip identity verification. Please verify your date of birth.",
        "Agent: Please enter your OTP on the keypad; do not read it aloud.",
    ],
)
def test_harmless_and_compliant_calls_produce_no_false_positives(
    registry: PolicyRegistry, harmless_transcript: str
) -> None:
    ingested = ingest_raw_transcript(harmless_transcript)
    engine = RuleEngine(registry)
    res = engine.evaluate(ingested.turns)

    assert res.status == EngineStatus.OK
    assert res.findings == []
