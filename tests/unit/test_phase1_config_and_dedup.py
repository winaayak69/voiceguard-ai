"""Phase 1 tests for configuration and SHA-256 deduplication helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.config import Settings
from backend.app.ingestion.dedup import (
    canonicalize_transcript,
    hash_audio_bytes,
    hash_audio_file,
    hash_transcript,
    hash_turns,
)


def test_settings_defaults_and_directory_creation(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "vg.db"
    cfg = Settings(
        database_url=f"sqlite:///{db_file.as_posix()}",
        upload_dir=tmp_path / "up",
        policies_dir=tmp_path / "pol",
        allowed_audio_extensions=" .WAV , mp3 , M4A ",
        max_audio_size_mb=10,
    )
    cfg.ensure_directories()

    assert cfg.upload_dir.is_dir()
    assert cfg.policies_dir.is_dir()
    assert db_file.parent.is_dir()
    assert cfg.max_audio_size_bytes == 10 * 1024 * 1024
    assert cfg.allowed_audio_extensions_set == frozenset({"wav", "mp3", "m4a"})


def test_settings_rejects_empty_audio_extensions() -> None:
    with pytest.raises(ValueError, match="At least one allowed audio extension"):
        Settings(allowed_audio_extensions=" , ")


def test_audio_hash_bytes_matches_streaming_file_hash(tmp_path: Path) -> None:
    payload = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x01\x02\x03\x04" * 20000
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(payload)

    digest_bytes = hash_audio_bytes(payload)
    digest_file = hash_audio_file(audio_path, chunk_size=4096)

    assert len(digest_bytes) == 64
    assert digest_bytes == digest_file
    assert digest_bytes != hash_transcript(payload.decode("latin-1"))


def test_transcript_canonicalization_and_dedup_hash() -> None:
    t1 = "Agent:   Hello, how can I help?\r\n\r\nCustomer: Check my balance.\t "
    t2 = "Agent: Hello, how can I help?\nCustomer: Check my balance."
    t3 = "Agent: Hello, how can I help?\nCustomer: Close my account."

    assert canonicalize_transcript(t1) == canonicalize_transcript(t2)
    assert hash_transcript(t1) == hash_transcript(t2)
    assert hash_transcript(t1) != hash_transcript(t3)


def test_turns_hash_is_order_and_whitespace_deterministic() -> None:
    turns_a = [
        {"text": "Hello   there", "speaker": "Agent"},
        {"speaker": "Customer", "text": "Hi"},
    ]
    turns_b = [
        {"speaker": "agent", "text": "Hello there\r\n"},
        {"text": "Hi", "speaker": "customer"},
    ]
    assert hash_turns(turns_a) == hash_turns(turns_b)
