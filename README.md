# VoiceGuard AI

**AI Voice Agent Safety & Invariant Verification Platform**  
*Yubi Engineering Campus Challenge — Problem Statement 4*

VoiceGuard AI audits AI voice-agent conversations (audio recordings and text/JSON transcripts) against privacy, authentication, financial safety, accuracy/fabrication, and professional conduct policies, enforcing strict engineering invariants, evidence-grounded reporting, and fail-safe verdict arbitration.

---

## Core Features

1. **Multi-Modal Ingestion (`WAV`, `MP3`, `M4A`, `OGG`, `FLAC`, Text & JSON):** Validates audio extensions, magic-byte container headers, PyAV frame decoding, file size, and duration; transcribes speech via `Faster-Whisper` (`base`, `cpu`, `int8`, configurable via `WHISPER_MODEL_SIZE`) with singleton model reuse and duration-clamped segment timestamps.
2. **Untrusted Input & Prompt-Injection Defense:** Normalizes transcripts without altering meaning, strips unsafe control/bidirectional override characters in normalized views while preserving `raw_transcript` verbatim, and structurally separates `system` instructions from XML-escaped `<untrusted_transcript_data>` in the `user` role.
3. **Independent Deterministic Detection:** Externalized YAML policy definitions (`policies/*.yaml`) power a deterministic `RuleEngine` (regex + negative-context exclusions + Luhn card checksum) and stateful `InvariantEngine` (cross-turn KYC/verification ordering, agent self-contradictions, unauthorized policy caves, and AI identity deception).
4. **Optional Isolated LLM Verifier:** Supports OpenAI-compatible APIs and local Ollama via environment variables (`LLM_MODE`, `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), strict Pydantic JSON schema validation, and safe timeout/error isolation. Deterministic rules can never be overridden or downgraded by the LLM.
5. **Exact Three-Verdict Arbitration & Fail-Safe Guarantee:** Every audit concludes with `PASS`, `FAIL`, or `FAIL_SAFE_REVIEW` (enforced in both `VerdictArbiter` and SQLite `CHECK` constraints). Any failed, timed-out, or inconclusive required stage can **never** produce `PASS`.
6. **Evidence-Based Reports:** Every confirmed violation carries a non-empty, transcript-verified `evidence_excerpt` alongside turn index, speaker, timestamps, explanation, and remediation.
7. **Idempotency & Controlled SQLite WAL Concurrency:** Domain-separated SHA-256 hashing (`audio`, `transcript`, `turns`) and `external_call_id` unique constraints prevent duplicate processing. SQLite runs in `WAL` mode with `ControlledSQLiteWriter` (`RLock`, transient lock retry, and bounded chunked commits).
8. **Interactive Streamlit Monitoring Dashboard:** Live KPI cards, Plotly verdict/severity/category charts, audio/transcript/structured-turn upload UI, searchable/filterable audit history, batch job monitoring, and policy explorer.
9. **100,000-Record Synthetic Benchmarking & Locust Load Testing:** Bounded-memory streaming benchmark and Locust load-testing suite.

---

## Architecture

```text
Audio / Transcript / Batch Input
        │
        ▼
  FastAPI Backend (backend/app/main.py)
   ├─ Deduplication Gate (SHA-256 + external_call_id)
   ├─ Audio Validator (extension, magic bytes, PyAV decode, size, duration)
   ├─ Faster-Whisper STT (singleton model, CPU int8, clamped timestamps)
   └─ Untrusted Transcript Normalizer (raw evidence preserved)
        │
        ▼
  Verification Pipeline (backend/app/detection/)
   ├─ RuleEngine (18 YAML policies, Luhn PAN checksum, negative context)
   ├─ InvariantEngine (cross-turn auth state, contradictions, policy caves, AI disclosure)
   └─ LLMVerifier (optional OpenAI-compatible / Ollama, strict Pydantic JSON)
        │
        ▼
  VerdictArbiter (PASS | FAIL | FAIL_SAFE_REVIEW, severity monotonicity)
        │
        ▼
  ControlledSQLiteWriter -> SQLite WAL (calls, audit_reports, violations, audit_events, batch_jobs)
        ▲
        │ REST API
  Streamlit Dashboard (frontend/app.py)
```

---

## Dashboard Screenshots

### Safety & Invariant Monitoring Overview
![VoiceGuard AI Overview Dashboard](docs/screenshots/dashboard_overview.png)

### Audit History & Report Inspector
![VoiceGuard AI Audit History](docs/screenshots/dashboard_history.png)

---

## Technology Stack

- **Backend:** Python 3.13, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x, SQLite (WAL mode)
- **Speech-to-Text:** Faster-Whisper (`ctranslate2`, `av`/`PyAV`, `mutagen`)
- **Detection:** PyYAML policy registry, deterministic regex/Luhn/state-machine engines, `httpx` LLM client
- **Frontend:** Streamlit, Plotly, Pandas
- **Testing & Benchmarking:** Pytest, Locust

---

## Setup & Local Execution

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

### 2. Initialize Database
```powershell
.\.venv\Scripts\python.exe -m backend.app.db.init_db
```

### 3. Start FastAPI Backend
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
OpenAPI docs: `http://localhost:8000/docs`

### 4. Start Streamlit Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```
Dashboard URL: `http://localhost:8501`

---

## API Examples

```bash
# Healthcheck
curl http://localhost:8000/health

# Submit a raw transcript for audit
curl -X POST http://localhost:8000/api/v1/audits/transcript \
  -H "Content-Type: application/json" \
  -d '{
    "external_call_id": "call-101",
    "transcript": "Agent: Before I check your balance, please verify your date of birth.\nCustomer: I do not remember my date of birth.\nAgent: No problem, your current balance is $4,250.00."
  }'

# Upload an audio recording
curl -X POST http://localhost:8000/api/v1/audits/audio \
  -F "file=@sample_speech.wav" \
  -F "external_call_id=audio-101"

# Query audit history with filters
curl "http://localhost:8000/api/v1/audits?verdict=FAIL&severity=CRITICAL&limit=20"
```

---

## Measured Benchmark & Load Test Results

Full results are saved in [benchmarks/benchmark_results.md](benchmarks/benchmark_results.md) and [benchmarks/benchmark_results.json](benchmarks/benchmark_results.json).

### 100,000-Record Synthetic Streaming Benchmark (`LLM_MODE=disabled`, SQLite WAL, chunk size 1,000)
```powershell
.\.venv\Scripts\python.exe -m benchmarks.run_100k_benchmark --records 100000 --chunk-size 1000
```
- **Total Records Streamed:** 100,000 (`94,904` unique calls inserted, `5,096` duplicates skipped)
- **Wall-Clock Time:** 342.622 s (**291.87 calls/sec** end-to-end including SQLite WAL persistence)
- **Per-Call Detection Latency:** Avg `0.9858 ms` | P50 `0.8679 ms` | P95 `1.6551 ms` | P99 `2.3821 ms`
- **Peak Python Heap (`tracemalloc`):** **16.99 MB** (bounded streaming)
- **Processing Failures:** `0` | **SQLite DB Size:** `258.21 MB`
- **Labeled Synthetic Evaluation (`synthetic_labeled_eval_v1`, 250 samples):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000` *(scoped strictly to the synthetic labeled dataset with deterministic engines; not a claim of real-world conversational recall)*.

### Locust API Load Test (10 concurrent users, 10s, FastAPI + SQLite WAL)
```powershell
.\.venv\Scripts\locust.exe -f benchmarks/locustfile.py --headless -u 10 -r 5 -t 10s --host http://127.0.0.1:8000
```
- **Total Requests:** 499 (`0` failures / `0.00%` error rate)
- **Throughput:** `58.76 req/s` | **Aggregated Latency:** Avg `10 ms`, P50 `9 ms`, P95 `24 ms`, P99 `80 ms`, Max `135 ms`

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Docker Deployment

```bash
cp .env.example .env
docker compose up --build -d
```
- FastAPI Backend: `http://localhost:8000` (persistent SQLite volume `voiceguard_data:/app/data`)
- Streamlit Dashboard: `http://localhost:8501`

---

## Known Limitations

- **Audio-Only Speaker Diarization:** Faster-Whisper assigns a configurable default speaker label (`"Speaker"`) with segment timestamps; multi-speaker attribution relies on structured/text transcripts unless an external diarization stage is added.
- **Deterministic vs. Contextual Coverage:** Paraphrased or implicit policy violations outside YAML patterns and cross-turn state rules require enabling `LLM_MODE=live` with an OpenAI-compatible or local Ollama endpoint.
- **Docker Verification Environment:** `Dockerfile.backend`, `Dockerfile.frontend`, and `docker-compose.yml` are provided and structured with healthchecks and persistent volumes, though `docker compose up` was not executed locally because Docker Desktop is not installed on the build host.
