"""Phase 6 tests for synthetic generator, labeled evaluation, and bounded benchmark."""

from __future__ import annotations

from pathlib import Path

from backend.app.detection.arbiter import VerdictArbiter
from backend.app.detection.invariant_engine import InvariantEngine
from backend.app.detection.policy_loader import load_policies
from backend.app.detection.rule_engine import RuleEngine
from benchmarks.run_100k_benchmark import run_benchmark, run_labeled_evaluation
from benchmarks.synthetic_generator import generate_synthetic_calls


def test_synthetic_generator_is_deterministic_and_streaming() -> None:
    batch_a = list(generate_synthetic_calls(count=100, seed=42, duplicate_rate=0.1))
    batch_b = list(generate_synthetic_calls(count=100, seed=42, duplicate_rate=0.1))

    assert len(batch_a) == 100
    assert batch_a == batch_b
    assert any(item.is_intentional_duplicate for item in batch_a)
    assert any(item.expected_verdict == "FAIL" for item in batch_a)
    assert any(item.expected_verdict == "PASS" for item in batch_a)


def test_labeled_evaluation_runs_cleanly() -> None:
    registry = load_policies(Path(__file__).resolve().parents[2] / "policies")
    ev = run_labeled_evaluation(
        RuleEngine(registry),
        InvariantEngine(registry),
        VerdictArbiter(),
    )
    assert ev["total_samples"] == 250
    assert 0.0 <= ev["precision"] <= 1.0
    assert 0.0 <= ev["recall"] <= 1.0
    assert 0.0 <= ev["f1_score"] <= 1.0
    assert ev["precision"] >= 0.95
    assert ev["recall"] >= 0.95


def test_bounded_benchmark_runner_persists_without_llm(tmp_path: Path) -> None:
    db_file = tmp_path / "bench_500.db"
    res = run_benchmark(total_records=500, chunk_size=100, db_path=db_file)

    assert res["benchmark_config"]["total_records"] == 500
    assert res["benchmark_config"]["llm_engine_status"] == "SKIPPED"
    assert res["outcomes"]["processed_records"] == 500
    assert res["outcomes"]["processing_failures"] == 0
    assert res["outcomes"]["duplicates_skipped"] > 0
    assert res["outcomes"]["inserted_unique_calls"] < 500
    assert db_file.exists()
