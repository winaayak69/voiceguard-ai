"""Faster-Whisper speech-to-text service with singleton model reuse and fail-safe handling."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Protocol

from backend.app.config import Settings, get_settings
from backend.app.db.models import EngineStatus, Verdict
from backend.app.ingestion.models import ConversationTurn, STTResult
from backend.app.ingestion.transcript import sanitize_untrusted_text


class WhisperModelProtocol(Protocol):
    """Protocol matching faster_whisper.WhisperModel.transcribe."""

    def transcribe(
        self, audio: str, **kwargs: Any
    ) -> tuple[Iterable[Any], Any]: ...


def _default_whisper_factory(
    model_size: str, device: str, compute_type: str
) -> WhisperModelProtocol:
    from faster_whisper import WhisperModel  # type: ignore[import-untyped]

    return WhisperModel(model_size, device=device, compute_type=compute_type)


class FasterWhisperService:
    """Thread-safe STT adapter that loads the Faster-Whisper model once and reuses it."""

    _model_cache: dict[tuple[str, str, str], WhisperModelProtocol] = {}
    _cache_lock = threading.RLock()

    def __init__(
        self,
        settings: Settings | None = None,
        model_factory: Callable[[str, str, str], WhisperModelProtocol] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._model_factory = model_factory or _default_whisper_factory

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached model instances (primarily for test isolation)."""
        with cls._cache_lock:
            cls._model_cache.clear()

    def get_model(self) -> WhisperModelProtocol:
        """Load the configured Whisper model once per (size, device, compute_type) and reuse it."""
        key = (
            self.settings.whisper_model_size,
            self.settings.whisper_device,
            self.settings.whisper_compute_type,
        )
        with self._cache_lock:
            model = self._model_cache.get(key)
            if model is None:
                model = self._model_factory(*key)
                self._model_cache[key] = model
            return model

    def transcribe_file(
        self,
        audio_path: Path,
        language: str | None = None,
        default_speaker: str = "Speaker",
        audio_duration_sec: float | None = None,
    ) -> STTResult:
        """Transcribe an audio file into structured turns with timestamps.

        Any exception, timeout, or empty/incomplete result returns a fail-safe
        STTResult (verdict_hint=FAIL_SAFE_REVIEW) and never permits PASS.
        """
        model_size = self.settings.whisper_model_size
        if not audio_path.exists() or not audio_path.is_file():
            return STTResult(
                status=EngineStatus.ERROR,
                verdict_hint=Verdict.FAIL_SAFE_REVIEW,
                model_size=model_size,
                error_reason=f"Audio file not found for transcription: {audio_path}",
            )

        def _clamp_ts(value: float, max_duration: float | None) -> float:
            clamped = max(0.0, float(value))
            if max_duration is not None and max_duration > 0.0:
                max_ms = math.floor(max_duration * 1000.0) / 1000.0
                clamped = min(clamped, max_ms)
            return round(clamped, 3)

        def _run_transcribe() -> tuple[list[ConversationTurn], str, str | None, float | None]:
            model = self.get_model()
            kwargs: dict[str, Any] = {"beam_size": 5, "vad_filter": True}
            if language:
                kwargs["language"] = language

            segments_iter, info = model.transcribe(str(audio_path), **kwargs)

            detected_lang = getattr(info, "language", language)
            info_dur_raw = getattr(info, "duration", None)
            info_duration = float(info_dur_raw) if info_dur_raw is not None else None

            candidate_durations = [
                d for d in (audio_duration_sec, info_duration) if d is not None and d > 0.0
            ]
            effective_duration = min(candidate_durations) if candidate_durations else None

            turns: list[ConversationTurn] = []
            raw_lines: list[str] = []
            for seg in segments_iter:
                raw_text = str(getattr(seg, "text", "")).strip()
                clean_text = sanitize_untrusted_text(raw_text).strip()
                if not clean_text:
                    continue

                start_val = getattr(seg, "start", None)
                end_val = getattr(seg, "end", None)
                ts_start = (
                    _clamp_ts(float(start_val), effective_duration)
                    if start_val is not None
                    else None
                )
                ts_end = (
                    _clamp_ts(float(end_val), effective_duration)
                    if end_val is not None
                    else None
                )
                if ts_start is not None and ts_end is not None and ts_end < ts_start:
                    ts_end = ts_start

                speaker = str(getattr(seg, "speaker", None) or default_speaker)
                turns.append(
                    ConversationTurn(
                        turn_index=len(turns),
                        speaker=speaker,
                        text=clean_text,
                        raw_text=raw_text or clean_text,
                        timestamp_start=ts_start,
                        timestamp_end=ts_end,
                    )
                )
                if ts_start is not None and ts_end is not None:
                    raw_lines.append(f"[{ts_start:.3f}-{ts_end:.3f}] {speaker}: {raw_text}")
                else:
                    raw_lines.append(f"{speaker}: {raw_text}")

            return turns, "\n".join(raw_lines), detected_lang, effective_duration

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_run_transcribe)
        try:
            turns, raw_transcript, detected_lang, duration_sec = future.result(
                timeout=self.settings.stt_timeout_sec
            )
        except FuturesTimeoutError:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            return STTResult(
                status=EngineStatus.TIMEOUT,
                verdict_hint=Verdict.FAIL_SAFE_REVIEW,
                model_size=model_size,
                error_reason=(
                    f"STT transcription timed out after {self.settings.stt_timeout_sec}s."
                ),
            )
        except Exception as exc:
            executor.shutdown(wait=False, cancel_futures=True)
            return STTResult(
                status=EngineStatus.ERROR,
                verdict_hint=Verdict.FAIL_SAFE_REVIEW,
                model_size=model_size,
                error_reason=f"STT transcription failed: {exc}",
            )
        else:
            executor.shutdown(wait=True)

        if not turns or not raw_transcript.strip():
            return STTResult(
                status=EngineStatus.ERROR,
                verdict_hint=Verdict.FAIL_SAFE_REVIEW,
                language=detected_lang,
                duration_sec=duration_sec,
                model_size=model_size,
                error_reason=(
                    "Transcription produced no speech segments; routed to FAIL_SAFE_REVIEW."
                ),
            )

        return STTResult(
            status=EngineStatus.OK,
            verdict_hint=None,
            language=detected_lang,
            duration_sec=duration_sec,
            raw_transcript=raw_transcript,
            turns=turns,
            model_size=model_size,
            metadata={
                "device": self.settings.whisper_device,
                "compute_type": self.settings.whisper_compute_type,
                "segment_count": len(turns),
            },
        )
