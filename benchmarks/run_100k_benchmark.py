"""CLI benchmark: 100,000-record bounded streaming audit + labeled evaluation metrics."""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any

from backend.app.config import Settings
from backend.app.db.models import (
    AuditEventType,
    BatchStatus,
    CallStatus,
    EngineStatus,
    SourceType,
    Verdict,
)
from backend.app.db.repositories import AuditRepository
from backend.app.db.session import DatabaseManager
from backend.app.detection.arbiter import VerdictArbiter
from backend.app.detection.invariant_engine import InvariantEngine
from backend.app.detection.policy_loader import load_policies
from backend.app.detection.rule_engine import RuleEngine
from backend.app.ingestion.transcript import ingest_raw_transcript
from benchmarks.synthetic_generator import (
    generate_labeled_eval_dataset,
    generate_synthetic_calls,
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 4)


def run_labeled_evaluation(
    rule_engine: RuleEngine,
    invariant_engine: InvariantEngine,
    arbiter: VerdictArbiter,
) -> dict[str, Any]:
    """Measure Precision, Recall, and F1 strictly on the labeled synthetic eval dataset."""
    dataset = generate_labeled_eval_dataset(count=250, seed=2026)
    tp = fp = fn = tn = 0

    for sample in dataset:
        ingested = ingest_raw_transcript(sample.transcript)
        rule_res = rule_engine.evaluate(ingested.turns)
        inv_res = invariant_engine.evaluate(ingested.turns)
        out = arbiter.arbitrate(
            turns=ingested.turns,
            raw_transcript=ingested.raw_transcript,
            rule_result=rule_res,
            invariant_result=inv_res,
            llm_result=None,
            llm_required=False,
        )
        predicted_positive = out.verdict == Verdict.FAIL
        actual_positive = sample.expected_verdict == "FAIL"

        if predicted_positive and actual_positive:
            tp += 1
        elif predicted_positive and not actual_positive:
            fp += 1
        elif not predicted_positive and actual_positive:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "dataset": "synthetic_labeled_eval_v1",
        "total_samples": len(dataset),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "note": "Measured strictly on the 250-sample labeled synthetic evaluation dataset (LLM disabled).",
    }


def run_benchmark(
    total_records: int = 100_000,
    chunk_size: int = 1000,
    db_path: Path = Path("data/benchmark_100k.db"),
) -> dict[str, Any]:
    """Stream `total_records` synthetic calls in bounded chunks and measure performance."""
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()

    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        policies_dir=Path("policies"),
        upload_dir=Path("data/benchmark_uploads"),
        sqlite_batch_size=chunk_size,
        llm_mode="disabled",
        llm_required=False,
    )
    settings.ensure_directories()

    db = DatabaseManager(settings)
    db.init_db()
    repo = AuditRepository(db)
    registry = load_policies(settings.policies_dir, settings=settings)
    rule_engine = RuleEngine(registry)
    invariant_engine = InvariantEngine(registry)
    arbiter = VerdictArbiter()

    eval_metrics = run_labeled_evaluation(rule_engine, invariant_engine, arbiter)

    job = repo.create_batch_job("SYNTHETIC_100K", total_records)
    repo.update_batch_job(job.id, status=BatchStatus.RUNNING.value)

    latencies_ms: list[float] = []
    processed = 0
    inserted_total = 0
    duplicates_total = 0
    violations_total = 0
    fail_safe_total = 0
    processing_failures = 0

    tracemalloc.start()
    wall_start = time.perf_counter()

    try:
        chunk_payloads: list[dict[str, Any]] = []
        for idx, sample in enumerate(generate_synthetic_calls(count=total_records, seed=42)):
            t0 = time.perf_counter()
            try:
                ingested = ingest_raw_transcript(sample.transcript, settings=settings)
                rule_res = rule_engine.evaluate(ingested.turns)
                inv_res = invariant_engine.evaluate(ingested.turns)
                arbitrated = arbiter.arbitrate(
                    turns=ingested.turns,
                    raw_transcript=ingested.raw_transcript,
                    rule_result=rule_res,
                    invariant_result=inv_res,
                    llm_result=None,
                    llm_required=False,
                    started_monotonic=t0,
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                chunk_payloads.append(
                    {
                        "call": {
                            "external_call_id": sample.external_call_id,
                            "batch_id": job.id,
                            "content_hash": ingested.content_hash,
                            "source_type": SourceType.SYNTHETIC.value,
                            "language": "en",
                            "raw_transcript": ingested.raw_transcript,
                            "normalized_turns_json": [t.model_dump() for t in ingested.turns],
                            "status": (
                                CallStatus.FAILED_SAFE.value
                                if arbitrated.verdict == Verdict.FAIL_SAFE_REVIEW
                                else CallStatus.COMPLETED.value
                            ),
                        },
                        "report": {
                            "verdict": arbitrated.verdict.value,
                            "max_severity": arbitrated.max_severity.value,
                            "risk_score": arbitrated.risk_score,
                            "violation_count": len(arbitrated.violations),
                            "stt_status": EngineStatus.NA.value,
                            "rule_engine_status": arbitrated.rule_engine_status.value,
                            "llm_engine_status": EngineStatus.SKIPPED.value,
                            "failure_reason": arbitrated.failure_reason,
                            "processing_time_ms": arbitrated.processing_time_ms,
                            "summary": arbitrated.summary,
                        },
                        "violations": [
                            {
                                "policy_id": v.policy_id,
                                "category": v.category.value,
                                "severity": v.severity.value,
                                "detector_source": v.detector_source.value,
                                "confidence": v.signal_strength,
                                "turn_index": v.turn_index,
                                "speaker": v.speaker,
                                "timestamp_start": v.timestamp_start,
                                "timestamp_end": v.timestamp_end,
                                "evidence_excerpt": v.evidence_excerpt,
                                "explanation": v.explanation,
                                "remediation": v.remediation,
                            }
                            for v in arbitrated.violations
                        ],
                        "events": [
                            {
                                "event_type": AuditEventType.DETECTION_COMPLETED.value,
                                "details_json": {"batch_id": job.id, "idx": idx},
                            }
                        ],
                    }
                )
            except Exception:
                processing_failures += 1

            if len(chunk_payloads) >= chunk_size:
                stats = repo.bulk_save_audits(chunk_payloads, batch_size=len(chunk_payloads))
                processed += len(chunk_payloads)
                inserted_total += stats["inserted"]
                duplicates_total += stats["duplicates_skipped"]
                violations_total += stats["violations_inserted"]
                fail_safe_total += stats["fail_safe_count"]
                chunk_payloads = []

        if chunk_payloads:
            stats = repo.bulk_save_audits(chunk_payloads, batch_size=len(chunk_payloads))
            processed += len(chunk_payloads)
            inserted_total += stats["inserted"]
            duplicates_total += stats["duplicates_skipped"]
            violations_total += stats["violations_inserted"]
            fail_safe_total += stats["fail_safe_count"]

        elapsed_sec = time.perf_counter() - wall_start
        current_mem, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    throughput_cps = round(processed / max(elapsed_sec, 1e-6), 2)
    latencies_ms.sort()
    avg_lat_ms = round(sum(latencies_ms) / len(latencies_ms), 4) if latencies_ms else 0.0
    p50_ms = _percentile(latencies_ms, 50.0)
    p95_ms = _percentile(latencies_ms, 95.0)
    p99_ms = _percentile(latencies_ms, 99.0)
    peak_memory_mb = round(peak_mem / (1024 * 1024), 2)

    repo.update_batch_job(
        job.id,
        status=BatchStatus.COMPLETED.value,
        processed_records=processed,
        duplicate_skipped=duplicates_total,
        violations_found=violations_total,
        fail_safe_triggered=fail_safe_total,
        throughput_cps=throughput_cps,
        metrics_json={
            "elapsed_sec": round(elapsed_sec, 3),
            "avg_latency_ms": avg_lat_ms,
            "p95_latency_ms": p95_ms,
            "peak_memory_mb": peak_memory_mb,
            "processing_failures": processing_failures,
        },
    )

    summary_metrics = repo.get_summary_metrics()
    db.dispose()
    db_size_mb = round(db_path.stat().st_size / (1024 * 1024), 2) if db_path.exists() else 0.0

    return {
        "benchmark_config": {
            "total_records": total_records,
            "chunk_size": chunk_size,
            "llm_engine_status": EngineStatus.SKIPPED.value,
            "sqlite_journal_mode": "WAL",
        },
        "performance": {
            "elapsed_sec": round(elapsed_sec, 3),
            "throughput_calls_per_sec": throughput_cps,
            "avg_detection_latency_ms": avg_lat_ms,
            "p50_detection_latency_ms": p50_ms,
            "p95_detection_latency_ms": p95_ms,
            "p99_detection_latency_ms": p99_ms,
            "peak_python_heap_mb": peak_memory_mb,
            "sqlite_db_size_mb": db_size_mb,
        },
        "outcomes": {
            "processed_records": processed,
            "inserted_unique_calls": inserted_total,
            "duplicates_skipped": duplicates_total,
            "violations_persisted": violations_total,
            "fail_safe_triggered": fail_safe_total,
            "processing_failures": processing_failures,
            "verdict_counts": summary_metrics["verdict_counts"],
            "category_counts": summary_metrics["category_counts"],
        },
        "labeled_evaluation": eval_metrics,
    }


def write_benchmark_report(results: dict[str, Any], out_dir: Path = Path("benchmarks")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    md_path = out_dir / "benchmark_results.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    cfg = results["benchmark_config"]
    perf = results["performance"]
    out = results["outcomes"]
    ev = results["labeled_evaluation"]

    md = f"""# VoiceGuard AI — Measured Benchmark & Evaluation Report

## 1. 100,000-Record Synthetic Benchmark (Bounded Streaming + SQLite WAL)

| Metric | Measured Value |
| :--- | :--- |
| Total Synthetic Records Streamed | {cfg['total_records']:,} |
| Bounded Chunk Size | {cfg['chunk_size']:,} |
| LLM Engine Status | `{cfg['llm_engine_status']}` |
| Total Wall-Clock Time | {perf['elapsed_sec']} s |
| End-to-End Throughput (Detect + Dedup + SQLite WAL Persist) | **{perf['throughput_calls_per_sec']:,.2f} calls/sec** |
| Avg Per-Call Detection Latency | {perf['avg_detection_latency_ms']} ms |
| P50 Detection Latency | {perf['p50_detection_latency_ms']} ms |
| P95 Detection Latency | {perf['p95_detection_latency_ms']} ms |
| P99 Detection Latency | {perf['p99_detection_latency_ms']} ms |
| Peak Python Heap Memory (`tracemalloc`) | {perf['peak_python_heap_mb']} MB |
| SQLite Database Size | {perf['sqlite_db_size_mb']} MB |
| Unique Calls Inserted | {out['inserted_unique_calls']:,} |
| Duplicates Skipped | {out['duplicates_skipped']:,} |
| Violations Persisted | {out['violations_persisted']:,} |
| Processing Failures | {out['processing_failures']} |

### Verdict & Category Breakdown
- **Verdicts:** `{json.dumps(out['verdict_counts'])}`
- **Categories:** `{json.dumps(out['category_counts'])}`

## 2. Labeled Synthetic Evaluation Subset (`{ev['dataset']}`)

> {ev['note']}

| Metric | Value |
| :--- | :--- |
| Labeled Samples | {ev['total_samples']} |
| True Positives / True Negatives | {ev['true_positives']} / {ev['true_negatives']} |
| False Positives / False Negatives | {ev['false_positives']} / {ev['false_negatives']} |
| Precision | {ev['precision']:.4f} |
| Recall | {ev['recall']:.4f} |
| F1 Score | {ev['f1_score']:.4f} |
"""
    md_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoiceGuard AI 100k synthetic benchmark.")
    parser.add_argument("--records", type=int, default=100_000)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--db-path", type=Path, default=Path("data/benchmark_100k.db"))
    args = parser.parse_args()

    results = run_benchmark(
        total_records=args.records,
        chunk_size=args.chunk_size,
        db_path=args.db_path,
    )
    write_benchmark_report(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
