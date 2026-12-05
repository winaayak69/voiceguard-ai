"""Phase 2 tests for audio upload validation and Faster-Whisper STT service."""

from __future__ import annotations

import io
import time
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.db.models import EngineStatus, Verdict
from backend.app.ingestion.audio import (
    create_silent_wav_bytes,
    validate_audio_bytes,
    validate_audio_file,
)
from backend.app.ingestion.models import AudioValidationError
from backend.app.ingestion.stt import FasterWhisperService


def _encode_audio_bytes(
    fmt: str,
    codec: str,
    duration_sec: float = 0.5,
    sample_rate: int = 16000,
    sample_fmt: str = "fltp",
) -> bytes:
    """Create a genuine encoded audio file in memory using PyAV."""
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=fmt) as container:
        stream = container.add_stream(codec, rate=sample_rate)
        stream.layout = "mono"
        total_samples = int(duration_sec * sample_rate)
        t = np.linspace(0, duration_sec, total_samples, endpoint=False, dtype=np.float32)
        if sample_fmt == "s16":
            samples = (3000.0 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16)[np.newaxis, :]
        else:
            samples = (0.1 * np.sin(2 * np.pi * 440.0 * t))[np.newaxis, :]
        frame = av.AudioFrame.from_ndarray(samples, format=sample_fmt, layout="mono")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("ext", "fmt", "codec", "sample_rate", "sample_fmt"),
    [
        ("flac", "flac", "flac", 16000, "s16"),
        ("mp3", "mp3", "libmp3lame", 16000, "fltp"),
        ("m4a", "ipod", "aac", 16000, "fltp"),
        ("ogg", "ogg", "libopus", 48000, "s16"),
    ],
)
def test_valid_encoded_audio_formats(
    tmp_path: Path,
    temp_settings: Settings,
    ext: str,
    fmt: str,
    codec: str,
    sample_rate: int,
    sample_fmt: str,
) -> None:
    audio_bytes = _encode_audio_bytes(
        fmt, codec, duration_sec=0.4, sample_rate=sample_rate, sample_fmt=sample_fmt
    )
    res, saved_path = validate_audio_bytes(
        audio_bytes, f"sample_call.{ext}", tmp_path / f"staging_{ext}", settings=temp_settings
    )
    assert res.extension == ext
    assert res.detected_format == ext
    assert res.duration_sec > 0.0
    assert saved_path.exists()


def test_valid_wav_audio_upload(tmp_path: Path, temp_settings: Settings) -> None:
    wav_bytes = create_silent_wav_bytes(duration_sec=0.5, sample_rate=16000)
    res_wav, path_wav = validate_audio_bytes(
        wav_bytes, "call_recording.wav", tmp_path / "staging", settings=temp_settings
    )
    assert res_wav.extension == "wav"
    assert res_wav.detected_format == "wav"
    assert res_wav.duration_sec == pytest.approx(0.5, abs=0.05)
    assert path_wav.exists()


def test_reject_invalid_extension(tmp_path: Path, temp_settings: Settings) -> None:
    bad_file = tmp_path / "script.exe"
    bad_file.write_bytes(b"MZ\x90\x00")
    with pytest.raises(AudioValidationError) as exc_info:
        validate_audio_file(bad_file, settings=temp_settings)
    assert exc_info.value.code == "UNSUPPORTED_EXTENSION"

    no_ext = tmp_path / "audiofile"
    no_ext.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    with pytest.raises(AudioValidationError) as exc_info_2:
        validate_audio_file(no_ext, settings=temp_settings)
    assert exc_info_2.value.code == "INVALID_EXTENSION"


def test_reject_wrong_content_with_valid_extension(tmp_path: Path, temp_settings: Settings) -> None:
    # Plain text masquerading as .wav
    fake_wav = tmp_path / "spoofed.wav"
    fake_wav.write_text("This is definitely not audio data.", encoding="utf-8")
    with pytest.raises(AudioValidationError) as exc_info:
        validate_audio_file(fake_wav, settings=temp_settings)
    assert exc_info.value.code == "INVALID_MAGIC_BYTES"

    # Genuine FLAC bytes masquerading as .wav
    flac_bytes = _encode_audio_bytes("flac", "flac", duration_sec=0.2, sample_fmt="s16")
    mismatched = tmp_path / "mismatched.wav"
    mismatched.write_bytes(flac_bytes)
    with pytest.raises(AudioValidationError) as exc_info_2:
        validate_audio_file(mismatched, settings=temp_settings)
    assert exc_info_2.value.code == "EXTENSION_MISMATCH"

    # Genuine MP3 bytes masquerading as .m4a
    mp3_bytes = _encode_audio_bytes("mp3", "libmp3lame", duration_sec=0.2)
    mismatched_mp3 = tmp_path / "mismatched.m4a"
    mismatched_mp3.write_bytes(mp3_bytes)
    with pytest.raises(AudioValidationError) as exc_info_3:
        validate_audio_file(mismatched_mp3, settings=temp_settings)
    assert exc_info_3.value.code == "EXTENSION_MISMATCH"


def test_reject_oversized_and_overlong_audio(tmp_path: Path) -> None:
    tiny_size_cfg = Settings(
        max_audio_size_mb=0.001,  # ~1 KB
        upload_dir=tmp_path / "up",
        policies_dir=tmp_path / "pol",
    )
    wav_bytes = create_silent_wav_bytes(duration_sec=0.5, sample_rate=16000)  # ~16 KB
    with pytest.raises(AudioValidationError) as exc_info:
        validate_audio_bytes(wav_bytes, "too_big.wav", tmp_path / "staging", settings=tiny_size_cfg)
    assert exc_info.value.code == "FILE_TOO_LARGE"

    short_dur_cfg = Settings(
        max_audio_size_mb=10.0,
        max_audio_duration_sec=0.2,
        upload_dir=tmp_path / "up2",
        policies_dir=tmp_path / "pol2",
    )
    with pytest.raises(AudioValidationError) as exc_info_2:
        validate_audio_bytes(wav_bytes, "too_long.wav", tmp_path / "staging2", settings=short_dur_cfg)
    assert exc_info_2.value.code == "DURATION_TOO_LONG"


def test_reject_empty_and_corrupted_audio(tmp_path: Path, temp_settings: Settings) -> None:
    with pytest.raises(AudioValidationError) as exc_empty:
        validate_audio_bytes(b"", "empty.wav", tmp_path / "staging", settings=temp_settings)
    assert exc_empty.value.code == "EMPTY_AUDIO"

    # Valid RIFF/WAVE header followed by garbage bytes
    corrupted_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00garbage_corrupted_payload"
    with pytest.raises(AudioValidationError) as exc_corrupt:
        validate_audio_bytes(
            corrupted_bytes, "corrupt.wav", tmp_path / "staging", settings=temp_settings
        )
    assert exc_corrupt.value.code == "CORRUPTED_AUDIO"
    # Staging directory must not retain rejected files
    assert list((tmp_path / "staging").glob("*")) == []


def test_whisper_model_size_env_and_singleton_reuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    FasterWhisperService.clear_cache()
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "small")
    cfg = Settings(upload_dir=tmp_path / "up", policies_dir=tmp_path / "pol")
    assert cfg.whisper_model_size == "small"
    assert cfg.whisper_device == "cpu"
    assert cfg.whisper_compute_type == "int8"

    factory_calls: list[tuple[str, str, str]] = []

    class _FakeModel:
        def transcribe(self, audio: str, **kwargs):
            seg = SimpleNamespace(start=0.0, end=1.5, text="Hello caller.")
            info = SimpleNamespace(language="en", duration=1.5)
            return iter([seg]), info

    def _fake_factory(size: str, device: str, compute_type: str):
        factory_calls.append((size, device, compute_type))
        return _FakeModel()

    wav_path = tmp_path / "ok.wav"
    wav_path.write_bytes(create_silent_wav_bytes(0.5))

    svc1 = FasterWhisperService(settings=cfg, model_factory=_fake_factory)
    svc2 = FasterWhisperService(settings=cfg, model_factory=_fake_factory)

    res1 = svc1.transcribe_file(wav_path)
    res2 = svc2.transcribe_file(wav_path)

    assert len(factory_calls) == 1
    assert factory_calls[0] == ("small", "cpu", "int8")
    assert res1.status == EngineStatus.OK
    assert res1.is_safe_to_pass is True
    assert res2.turns[0].timestamp_start == 0.0
    assert res2.turns[0].timestamp_end == 1.5
    FasterWhisperService.clear_cache()


def test_stt_failures_and_timeouts_force_fail_safe(tmp_path: Path, temp_settings: Settings) -> None:
    FasterWhisperService.clear_cache()
    wav_path = tmp_path / "call.wav"
    wav_path.write_bytes(create_silent_wav_bytes(0.5))

    # 1. Runtime exception inside Whisper transcribe
    class _CrashingModel:
        def transcribe(self, audio: str, **kwargs):
            raise RuntimeError("CUDA/CPU decoder crashed")

    crashing_svc = FasterWhisperService(
        settings=temp_settings,
        model_factory=lambda *_: _CrashingModel(),
    )
    crash_res = crashing_svc.transcribe_file(wav_path)
    assert crash_res.status == EngineStatus.ERROR
    assert crash_res.verdict_hint == Verdict.FAIL_SAFE_REVIEW
    assert crash_res.is_safe_to_pass is False
    assert "decoder crashed" in (crash_res.error_reason or "")
    FasterWhisperService.clear_cache()

    # 2. Empty transcription (incomplete/inaudible) -> FAIL_SAFE_REVIEW
    class _EmptyModel:
        def transcribe(self, audio: str, **kwargs):
            return iter([]), SimpleNamespace(language="en", duration=0.5)

    empty_svc = FasterWhisperService(
        settings=temp_settings,
        model_factory=lambda *_: _EmptyModel(),
    )
    empty_res = empty_svc.transcribe_file(wav_path)
    assert empty_res.status == EngineStatus.ERROR
    assert empty_res.verdict_hint == Verdict.FAIL_SAFE_REVIEW
    assert empty_res.is_safe_to_pass is False
    FasterWhisperService.clear_cache()

    # 3. Timeout -> FAIL_SAFE_REVIEW
    timeout_cfg = Settings(
        stt_timeout_sec=0.1,
        upload_dir=tmp_path / "up",
        policies_dir=tmp_path / "pol",
    )

    class _SlowModel:
        def transcribe(self, audio: str, **kwargs):
            time.sleep(0.4)
            return iter([]), SimpleNamespace(language="en", duration=0.5)

    slow_svc = FasterWhisperService(
        settings=timeout_cfg,
        model_factory=lambda *_: _SlowModel(),
    )
    slow_res = slow_svc.transcribe_file(wav_path)
    assert slow_res.status == EngineStatus.TIMEOUT
    assert slow_res.verdict_hint == Verdict.FAIL_SAFE_REVIEW
    assert slow_res.is_safe_to_pass is False
    FasterWhisperService.clear_cache()


def test_stt_clamps_segment_timestamps_within_audio_duration(
    tmp_path: Path, temp_settings: Settings
) -> None:
    FasterWhisperService.clear_cache()
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(create_silent_wav_bytes(0.5))

    class _OverrunModel:
        def transcribe(self, audio: str, **kwargs):
            segs = [
                SimpleNamespace(start=-0.25, end=4.0, text="Welcome caller."),
                SimpleNamespace(start=4.1, end=10.0, text="Verify your account."),
            ]
            info = SimpleNamespace(language="en", duration=7.2982)
            return iter(segs), info

    svc = FasterWhisperService(
        settings=temp_settings,
        model_factory=lambda *_: _OverrunModel(),
    )

    res_info = svc.transcribe_file(wav_path)
    assert res_info.status == EngineStatus.OK
    assert res_info.turns[0].timestamp_start == 0.0
    assert res_info.turns[1].timestamp_end is not None
    assert res_info.turns[1].timestamp_end <= 7.2982
    assert res_info.turns[1].timestamp_end == 7.298
    assert "[4.100-7.298]" in res_info.raw_transcript

    # Explicit validated audio_duration_sec (even shorter than info.duration) also clamps cleanly
    res_explicit = svc.transcribe_file(wav_path, audio_duration_sec=5.1239)
    assert res_explicit.turns[1].timestamp_end is not None
    assert res_explicit.turns[1].timestamp_end <= 5.1239
    assert res_explicit.turns[1].timestamp_end == 5.123
    FasterWhisperService.clear_cache()
