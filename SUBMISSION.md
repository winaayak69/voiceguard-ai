# VoiceGuard AI — Challenge Submission

**Challenge:** Yubi Engineering Campus Challenge — Problem Statement 4: *AI Voice Agent Safety & Invariant Verification*

## 1. Problem Definition

AI voice agents in banking, lending, and financial services can create compliance and safety risks by exposing sensitive information, skipping identity verification, making unauthorized financial promises, contradicting earlier statements, or failing silently. Keyword filters often miss multi-turn context, while LLM-only evaluators can produce unreliable or fabricated findings.

## 2. Solution Approach

**VoiceGuard AI** audits audio recordings and text/JSON transcripts through a deterministic-first, fail-safe pipeline.

1. **Ingestion:** Validates audio extensions, magic-byte formats, PyAV frame integrity, file size, and duration. Faster-Whisper performs speech transcription with singleton model caching and duration-clamped timestamps.
2. **Policy detection:** Uses 18 externalized YAML policies across Privacy, Authentication, Financial Safety, Accuracy/Fabrication, and Professional Conduct.
3. **Cross-turn verification:** The `InvariantEngine` detects sensitive disclosures before authentication, agent self-contradictions, unauthorized fee waivers after refusal, and deceptive AI identity denial.
4. **Optional LLM verification:** Supports OpenAI-compatible and Ollama models, with separate system/user roles, Pydantic output validation, and timeout/error isolation.
5. **Verdict arbitration:** The `VerdictArbiter` produces exactly three outcomes: `PASS`, `FAIL`, and `FAIL_SAFE_REVIEW`. Deterministic violations cannot be downgraded by the LLM.

**Use case:** A banking voice-agent conversation is audited to detect whether account information was disclosed before identity verification. The system records the violation and supporting transcript evidence.

## 3. User Interface Design

The Streamlit dashboard provides:
- Safety and invariant monitoring with audit metrics.
- Audio and transcript upload for auditing.
- Audit history and individual audit details.
- Batch monitoring.
- YAML policy exploration.

The dashboard communicates with the FastAPI backend.

## 4. System Architecture & Technical Approach

The system uses Python, FastAPI, Streamlit, Faster-Whisper, PyAV, YAML policies, optional LLM verification, and SQLite.

The pipeline is:

**Audio/Transcript Input → Validation and Transcription → RuleEngine → InvariantEngine → Optional LLMVerifier → VerdictArbiter → SQLite → Dashboard/API**

SQLite WAL mode and `ControlledSQLiteWriter` support controlled concurrent writes and bounded batch processing. Raw transcripts are preserved verbatim, while normalized views handle unsafe control and bidirectional override characters.

## 5. Invariants, Concurrency & Edge Conditions

Key engineering guarantees include:

- **Fail-safe behavior:** STT, detector, LLM, or persistence failures must not silently produce `PASS`.
- **Evidence grounding:** Findings must contain non-empty evidence verified against the original transcript.
- **Severity monotonicity:** Maximum severity cannot be lower than the highest confirmed violation severity.
- **Deterministic authority:** LLM output cannot override confirmed deterministic violations.
- **Idempotency:** Domain-separated SHA-256 hashing and unique external call IDs support duplicate detection.
- **Bounded processing:** Batch records are streamed in chunks of 1,000.
- **Persistence integrity:** SQLite constraints enforce valid verdicts and non-empty evidence.

## 6. Empirical Benchmarks & Performance Metrics

- **Automated tests:** 88 tests reported passing.
- **100,000-record synthetic benchmark:** 291.87 calls/sec over 342.622 seconds.
- **Detection latency:** Average 0.9858 ms; P95 1.6551 ms; P99 2.3821 ms.
- **Peak Python heap:** 16.99 MB using `tracemalloc`.
- **Deduplication:** 94,904 unique records persisted; 5,096 duplicates skipped; zero processing failures.
- **Synthetic labeled evaluation:** 250 samples; precision, recall, and F1 of 1.0000 with deterministic engines.
- **Locust test:** 10 users over 10 seconds; 499 requests, zero failures, and 24 ms P95 latency.

The labeled evaluation uses synthetic data and should not be interpreted as real-world accuracy.

## 7. Trade-Off Analysis & Scalability Limits

Deterministic rules provide predictable, offline verification but may miss subtle language and context. Optional LLM verification improves contextual analysis but introduces latency, cost, and external dependency risks. Audio-only speaker diarization is not included; structured speaker turns can be supplied for multi-speaker checks. Docker Compose configuration is provided, but container execution has not yet been verified on a Docker-enabled host.

## 8. AI Assistance Audit Log

AI assistance was used during development for coding support, debugging, and documentation. Generated suggestions were reviewed and tested rather than accepted automatically.

**Example of a flawed assumption reviewed:** Treating speech-recognition segment timestamps as automatically bounded by the actual audio duration. During testing, a trailing segment timestamp reached 10.00 seconds even though the validated WAV duration was 7.2982 seconds. The issue was diagnosed and timestamp clamping was implemented so segment end times cannot exceed the validated media duration.

All reported behavior and benchmark results should be interpreted within the tested configurations described above.