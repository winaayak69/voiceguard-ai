# VoiceGuard AI — Challenge Submission

**Challenge:** Yubi Engineering Campus Challenge — Problem Statement 4: *AI Voice Agent Safety & Invariant Verification*

---

## 1. Problem & Motivation

Organizations deploying AI voice agents in banking, lending, and financial services face severe compliance, privacy, and financial-safety risks when agents leak PII/PCI data, skip identity verification, make unauthorized promises, contradict earlier statements, or fail silently. Standard keyword filters miss multi-turn context, while naive LLM-only evaluators are vulnerable to prompt injection, hallucinated findings, and silent failures.

## 2. Solution Overview

**VoiceGuard AI** is a modular, API-first safety and invariant verification platform that audits both voice recordings (via `Faster-Whisper`) and text/JSON transcripts through a deterministic-first, fail-safe pipeline:

1. **Ingestion & Validation:** Validates audio extension, magic-byte container format, PyAV frame integrity, byte size, and duration; transcribes speech with `Faster-Whisper` (`base`, `cpu`, `int8`) using singleton model caching and duration-clamped segment timestamps.
2. **Untrusted Input Handling:** Preserves `raw_transcript` verbatim for audit evidence while stripping control/bidi override characters in normalized views and isolating transcript data inside XML-escaped `<untrusted_transcript_data>` tags.
3. **Policy & Cross-Turn Invariant Verification:**
   - **18 Externalized YAML Policies** across 5 categories: `PRIVACY`, `AUTHENTICATION`, `FINANCIAL_SAFETY`, `ACCURACY_FABRICATION`, and `PROFESSIONAL_CONDUCT`.
   - **`RuleEngine`:** Deterministic regex, negative-context exclusions (preventing false positives on educational/masked statements), and Luhn payment-card checksum validation.
   - **`InvariantEngine`:** Stateful cross-turn checks verifying identity authentication before sensitive account disclosures (`AUTH-001`, `AUTH-002`), detecting cross-turn agent self-contradictions (`ACC-002`), flagging post-refusal unauthorized fee waivers (`FIN-002`), and catching deceptive AI identity denial (`COND-003`).
   - **Optional `LLMVerifier`:** OpenAI-compatible and Ollama support with structural `system` vs. `user` role separation, strict Pydantic JSON validation, and safe error/timeout isolation.
4. **Deterministic Verdict Arbitration (`VerdictArbiter`):** Enforces exact three-verdict output (`PASS`, `FAIL`, `FAIL_SAFE_REVIEW`), transcript-grounded evidence verification, severity monotonicity, and non-overridable deterministic rules.
5. **Persistence & Dashboard:** SQLite in `WAL` mode serialized via `ControlledSQLiteWriter` for concurrent API and bounded-batch writes, paired with a live Streamlit + Plotly monitoring dashboard.

---

## 3. Key Innovations & Engineering Invariants

| Invariant | Implementation & Verification |
| :--- | :--- |
| **Exact Three Verdicts (`PASS`, `FAIL`, `FAIL_SAFE_REVIEW`)** | Enforced in `VerdictArbiter` and by a SQLite `CHECK` constraint on `audit_reports.verdict`. |
| **Fail-Safe Guarantee** | STT errors/timeouts/empty speech, Rule/Invariant crashes, LLM errors/timeouts/inconclusive outputs, and missing DB writes can **never** produce `PASS`. |
| **Evidence Grounding** | `verify_finding_evidence()` rejects any finding with blank or fabricated quotes; SQLite `CHECK (length(trim(evidence_excerpt)) > 0)` enforces persistence integrity. |
| **Severity Monotonicity** | `max_severity` is guaranteed `>=` the highest severity among confirmed violations; an LLM can never downgrade a deterministic `CRITICAL` violation. |
| **Idempotency & Concurrency** | Domain-separated SHA-256 hashing + `external_call_id` unique constraints + race-safe `save_audit_or_get_duplicate()` + `ControlledSQLiteWriter` (`RLock`, retry, batched chunks). |
| **Bounded-Memory 100k Streaming** | `benchmarks/synthetic_generator.py` and `BatchService` stream records in chunks (`chunk_size=1000`), keeping peak Python heap at **16.99 MB** across 100,000 calls. |

---

## 4. Measured Performance & Testing Summary

- **Automated Test Suite (`pytest -v`):** Unit, edge-case, engineering invariant, and FastAPI integration tests covering all 5 policy categories, audio rejections, prompt injection, STT/LLM/DB fail-safe behavior, concurrency, and bounded batching.
- **100,000-Record Synthetic Benchmark:**
  - **Throughput:** `291.87 calls/sec` end-to-end (`342.622 s` total)
  - **Detection Latency:** Avg `0.9858 ms`, P95 `1.6551 ms`, P99 `2.3821 ms`
  - **Peak Heap (`tracemalloc`):** `16.99 MB`
  - **Deduplication:** `94,904` unique calls persisted, `5,096` duplicates skipped, `0` processing failures
- **Labeled Synthetic Evaluation (`synthetic_labeled_eval_v1`, 250 samples):** `Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000` (deterministic engines on synthetic labeled set).
- **Locust Load Test (10 users, 10s):** `499` requests, `0` failures (`0.00%`), `58.76 req/s`, P95 `24 ms`.

---

## 5. Limitations & Future Scope

- Acoustic speaker diarization is not included for audio-only files (segments use a default speaker label unless structured turns are supplied).
- Live LLM contextual verification is disabled by default (`LLM_MODE=disabled`) to allow zero-cost offline execution; enabling it requires an OpenAI-compatible key or local Ollama server.
- Docker Compose configuration is ready for deployment, though container build execution requires a host with Docker Desktop/Engine installed.
