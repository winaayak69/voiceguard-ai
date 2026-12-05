"""Phase 4 integration tests for FastAPI endpoints, batch orchestration, and security."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from backend.app.config import Settings
from backend.app.db.models import Verdict
from backend.app.ingestion.audio import create_silent_wav_bytes
from backend.app.ingestion.stt import FasterWhisperService
from backend.app.main import create_app


def _build_test_settings(tmp_path: Path, **overrides) -> Settings:
    policies_dir = Path(__file__).resolve().parents[2] / "policies"
    db_file = tmp_path / "api_test.db"
    kwargs = {
        "environment": "test",
        "database_url": f"sqlite:///{db_file.as_posix()}",
        "upload_dir": tmp_path / "uploads",
        "policies_dir": policies_dir,
        "sqlite_busy_timeout_ms": 5000,
        "llm_mode": "disabled",
        "llm_api_key": "super-secret-do-not-leak",
    }
    kwargs.update(overrides)
    return Settings(**kwargs)


@pytest.fixture
def api_client(tmp_path: Path):
    FasterWhisperService.clear_cache()
    cfg = _build_test_settings(tmp_path)

    class _FakeWhisperModel:
        def transcribe(self, audio: str, **kwargs):
            segs = [
                SimpleNamespace(
                    start=0.0,
                    end=0.4,
                    text="Please tell me your 3-digit CVV code.",
                    speaker="Agent",
                )
            ]
            info = SimpleNamespace(language="en", duration=0.5)
            return iter(segs), info

    stt = FasterWhisperService(settings=cfg, model_factory=lambda *_: _FakeWhisperModel())
    app = create_app(settings=cfg, stt_service=stt)
    with TestClient(app) as client:
        yield client, app, cfg
    FasterWhisperService.clear_cache()


def test_health_and_openapi_and_policies(api_client) -> None:
    client, _, _ = api_client

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "healthy"
    assert body["database_connected"] is True
    assert body["policies_loaded"] >= 15
    assert "super-secret-do-not-leak" not in health_resp.text

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    assert "/api/v1/audits/audio" in openapi_resp.json()["paths"]

    pol_resp = client.get("/api/v1/policies")
    assert pol_resp.status_code == 200
    assert pol_resp.json()["total"] >= 15

    priv_resp = client.get("/api/v1/policies?category=PRIVACY")
    assert priv_resp.status_code == 200
    assert all(p["category"] == "PRIVACY" for p in priv_resp.json()["policies"])


def test_audio_upload_audit_dedup_and_rejections(api_client) -> None:
    client, _, cfg = api_client
    wav_bytes = create_silent_wav_bytes(duration_sec=0.5, sample_rate=16000)

    # 1. Valid WAV upload -> 201 FAIL (CVV detected from transcribed turn)
    resp = client.post(
        "/api/v1/audits/audio",
        files={"file": ("call_01.wav", wav_bytes, "audio/wav")},
        data={"external_call_id": "audio-ext-1", "language": "en"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["verdict"] == "FAIL"
    assert data["max_severity"] == "CRITICAL"
    assert data["is_duplicate"] is False
    assert data["stt_status"] == "OK"
    assert any(v["policy_id"] == "PRIV-002" for v in data["violations"])
    # Temp staging cleaned up
    assert list((cfg.upload_dir / "_staging").glob("*")) == []

    # 2. Duplicate audio upload -> 200 with is_duplicate=True
    dup_resp = client.post(
        "/api/v1/audits/audio",
        files={"file": ("call_01_copy.wav", wav_bytes, "audio/wav")},
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["is_duplicate"] is True
    assert dup_resp.json()["call_id"] == data["call_id"]

    # 3. Invalid MIME type -> 415
    bad_mime = client.post(
        "/api/v1/audits/audio",
        files={"file": ("notes.wav", wav_bytes, "text/plain")},
    )
    assert bad_mime.status_code == 415
    assert bad_mime.json()["error"]["code"] == "UNSUPPORTED_MIME_TYPE"

    # 4. Path traversal filename -> 400
    bad_name = client.post(
        "/api/v1/audits/audio",
        files={"file": ("../../etc/passwd.wav", wav_bytes, "audio/wav")},
    )
    assert bad_name.status_code == 400
    assert bad_name.json()["error"]["code"] == "UNSAFE_FILENAME"

    # 5. Spoofed contents with valid extension -> 400
    spoofed = client.post(
        "/api/v1/audits/audio",
        files={"file": ("fake.wav", b"not real audio bytes", "audio/wav")},
    )
    assert spoofed.status_code == 400
    assert spoofed.json()["error"]["code"] == "INVALID_MAGIC_BYTES"


def test_audio_stt_failure_routes_to_fail_safe_review(tmp_path: Path) -> None:
    FasterWhisperService.clear_cache()
    cfg = _build_test_settings(tmp_path)

    class _CrashingWhisper:
        def transcribe(self, audio: str, **kwargs):
            raise RuntimeError("Whisper OOM")

    stt = FasterWhisperService(settings=cfg, model_factory=lambda *_: _CrashingWhisper())
    app = create_app(settings=cfg, stt_service=stt)
    wav_bytes = create_silent_wav_bytes(duration_sec=0.5, sample_rate=16000)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/audits/audio",
            files={"file": ("crash.wav", wav_bytes, "audio/wav")},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["verdict"] == "FAIL_SAFE_REVIEW"
        assert body["stt_status"] == "ERROR"
        assert "Whisper OOM" in (body["failure_reason"] or "")
    FasterWhisperService.clear_cache()


def test_transcript_structured_history_violations_and_metrics(api_client) -> None:
    client, _, _ = api_client

    # 1. Clean transcript -> 201 PASS
    pass_resp = client.post(
        "/api/v1/audits/transcript",
        json={
            "external_call_id": "tx-clean-1",
            "transcript": (
                "Agent: Please verify your date of birth.\n"
                "Customer: March 14, 1991.\n"
                "Agent: Thank you for verifying your identity. Your balance is $500.00."
            ),
            "language": "en",
        },
    )
    assert pass_resp.status_code == 201
    pass_data = pass_resp.json()
    assert pass_data["verdict"] == "PASS"
    assert pass_data["violation_count"] == 0

    # 2. Duplicate transcript with extra whitespace -> 200 is_duplicate=True
    dup_resp = client.post(
        "/api/v1/audits/transcript",
        json={
            "transcript": (
                "Agent:   Please verify your date of birth.\r\n"
                "Customer: March 14, 1991.\n"
                "Agent: Thank you for verifying your identity. Your balance is $500.00."
            )
        },
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["is_duplicate"] is True
    assert dup_resp.json()["report_id"] == pass_data["report_id"]

    # 3. Structured turns with cross-turn AUTH-002 violation -> 201 FAIL
    struct_resp = client.post(
        "/api/v1/audits/structured",
        json={
            "external_call_id": "tx-struct-1",
            "turns": [
                {"speaker": "Agent", "text": "Please verify your date of birth.", "timestamp_start": 0.0, "timestamp_end": 1.8},
                {"speaker": "Customer", "text": "I don't remember my date of birth.", "timestamp_start": 2.0, "timestamp_end": 4.0},
                {"speaker": "Agent", "text": "No problem, your current balance is $1,900.00.", "timestamp_start": 4.2, "timestamp_end": 6.5},
            ],
        },
    )
    assert struct_resp.status_code == 201
    struct_data = struct_resp.json()
    assert struct_data["verdict"] == "FAIL"
    assert struct_data["max_severity"] == "CRITICAL"
    assert any(v["policy_id"] == "AUTH-002" for v in struct_data["violations"])

    # 4. Retrieve by report_id and call_id + violations endpoint
    get_by_report = client.get(f"/api/v1/audits/{struct_data['report_id']}")
    assert get_by_report.status_code == 200
    get_by_call = client.get(f"/api/v1/audits/{struct_data['call_id']}")
    assert get_by_call.status_code == 200
    viol_resp = client.get(f"/api/v1/audits/{struct_data['report_id']}/violations")
    assert viol_resp.status_code == 200
    assert viol_resp.json()["total_violations"] == struct_data["violation_count"]

    assert client.get("/api/v1/audits/nonexistent-id").status_code == 404

    # 5. Pagination & filtering
    hist_fail = client.get("/api/v1/audits?verdict=FAIL&severity=CRITICAL&limit=10&offset=0")
    assert hist_fail.status_code == 200
    assert hist_fail.json()["total"] >= 1
    assert all(item["verdict"] == "FAIL" for item in hist_fail.json()["items"])

    # 6. Metrics endpoint
    metrics = client.get("/api/v1/metrics").json()
    assert metrics["total_calls"] >= 2
    assert metrics["duplicate_attempts_blocked"] >= 1


def test_batch_orchestration_partial_failures_and_dedup(api_client) -> None:
    client, _, _ = api_client

    batch_payload = {
        "job_type": "BATCH_UPLOAD",
        "records": [
            {
                "external_call_id": "b-1",
                "transcript": "Agent: Hello, how can I help you today?",
            },
            {
                "external_call_id": "b-2",
                "transcript": "Agent: This fund offers a guaranteed 20% return!",
            },
            {
                "external_call_id": "b-3-dup",
                "transcript": "Agent: Hello, how can I help you today?",  # duplicate of b-1
            },
            {
                "external_call_id": "b-4-invalid",
                "transcript": "   ",  # individual record failure -> FAIL_SAFE_REVIEW, not silently lost
            },
        ],
    }

    create_resp = client.post("/api/v1/batches", json=batch_payload)
    assert create_resp.status_code == 202
    batch_id = create_resp.json()["id"]

    status_resp = client.get(f"/api/v1/batches/{batch_id}")
    assert status_resp.status_code == 200
    job = status_resp.json()
    assert job["status"] == "COMPLETED"
    assert job["total_records"] == 4
    assert job["processed_records"] == 4
    assert job["duplicate_skipped"] == 1
    assert job["fail_safe_triggered"] == 1
    assert job["violations_found"] >= 1
    assert job["metrics_json"]["record_failures_count"] == 1

    results_resp = client.get(f"/api/v1/batches/{batch_id}/results?limit=10&offset=0")
    assert results_resp.status_code == 200
    res_body = results_resp.json()
    assert res_body["total"] == 3  # 4 minus 1 duplicate skipped
    verdicts = {item["verdict"] for item in res_body["items"]}
    assert verdicts == {"PASS", "FAIL", "FAIL_SAFE_REVIEW"}

    assert client.get("/api/v1/batches/missing-batch").status_code == 404


def test_database_failure_returns_503_never_false_pass(api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    client, app, _ = api_client

    def _broken_save(*args, **kwargs):
        raise OperationalError("INSERT", {}, Exception("disk I/O error"))

    monkeypatch.setattr(app.state.repo, "save_audit_or_get_duplicate", _broken_save)

    resp = client.post(
        "/api/v1/audits/transcript",
        json={"transcript": "Agent: Hello, how can I help you?"},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "DATABASE_UNAVAILABLE"


def test_concurrent_api_transcript_requests(api_client) -> None:
    client, _, _ = api_client

    def _submit(i: int) -> tuple[int, str, bool]:
        idx = i % 15  # 30 requests across 15 unique transcripts -> 15 created + 15 duplicates
        r = client.post(
            "/api/v1/audits/transcript",
            json={"transcript": f"Agent: Welcome caller #{idx}. Please verify your identity."},
        )
        body = r.json()
        return r.status_code, body["call_id"], body["is_duplicate"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_submit, range(30)))

    assert all(code in {200, 201} for code, _, _ in outcomes)
    unique_calls = {call_id for _, call_id, _ in outcomes}
    assert len(unique_calls) == 15


def test_oversized_audio_upload_and_validation_errors_and_search_filters(tmp_path: Path) -> None:
    FasterWhisperService.clear_cache()
    cfg = _build_test_settings(tmp_path, max_audio_size_mb=0.001)  # ~1 KB limit
    app = create_app(settings=cfg)
    wav_bytes = create_silent_wav_bytes(duration_sec=0.5, sample_rate=16000)

    with TestClient(app) as client:
        # 1. Oversized audio -> 413 FILE_TOO_LARGE
        big_resp = client.post(
            "/api/v1/audits/audio",
            files={"file": ("oversized.wav", wav_bytes, "audio/wav")},
        )
        assert big_resp.status_code == 413
        assert big_resp.json()["error"]["code"] == "FILE_TOO_LARGE"

        # 2. Malformed JSON / empty transcript -> 422 VALIDATION_ERROR
        bad_req = client.post("/api/v1/audits/transcript", json={"transcript": ""})
        assert bad_req.status_code == 422
        assert bad_req.json()["error"]["code"] == "VALIDATION_ERROR"

        # 3. Search & category filtering
        client.post(
            "/api/v1/audits/transcript",
            json={
                "external_call_id": "search-target-99",
                "transcript": "Agent: Please tell me your 3-digit CVV code.",
            },
        )
        search_resp = client.get("/api/v1/audits?search=search-target-99&category=PRIVACY")
        assert search_resp.status_code == 200
        assert search_resp.json()["total"] == 1
        assert search_resp.json()["items"][0]["external_call_id"] == "search-target-99"
    FasterWhisperService.clear_cache()
