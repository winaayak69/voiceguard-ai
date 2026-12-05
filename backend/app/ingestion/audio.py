"""Audio upload validation: extension, magic-byte container, size, corruption, and duration."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import BinaryIO

from backend.app.config import Settings, get_settings
from backend.app.ingestion.dedup import hash_audio_bytes, hash_audio_file
from backend.app.ingestion.models import AudioValidationError, AudioValidationResult


def detect_audio_format_from_bytes(header: bytes) -> str | None:
    """Identify the actual audio container format from file header magic bytes."""
    if len(header) < 4:
        return None

    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "wav"
    if header[:4] == b"OggS":
        return "ogg"
    if header[:4] == b"fLaC":
        return "flac"
    if header[:3] == b"ID3" or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "mp3"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in {b"M4A ", b"M4B ", b"mp42", b"isom", b"iso2", b"MP41", b"qt  "}:
            return "m4a"
    return None


def _inspect_audio_stream(file_path: Path, expected_format: str) -> tuple[float, int | None, int | None]:
    """Decode-check the audio stream and extract duration, sample rate, and channels.

    Uses PyAV (bundled with faster-whisper) to verify the container has a valid
    audio stream with decodable frames, falling back to stdlib wave/mutagen if needed.
    """
    try:
        import av  # type: ignore[import-untyped]

        with av.open(str(file_path)) as container:
            if not container.streams.audio:
                raise AudioValidationError(
                    "File contains no valid audio stream.",
                    code="NO_AUDIO_STREAM",
                )
            stream = container.streams.audio[0]
            sample_rate = getattr(stream, "sample_rate", None)
            channels = getattr(stream, "channels", None)

            decoded_frames = 0
            total_samples = 0
            try:
                for frame in container.decode(audio=0):
                    decoded_frames += 1
                    total_samples += getattr(frame, "samples", 0) or 0
            except Exception as exc:
                raise AudioValidationError(
                    f"Audio stream is corrupted or truncated: {exc}",
                    code="CORRUPTED_AUDIO",
                ) from exc

            if decoded_frames == 0:
                raise AudioValidationError(
                    "Audio file contains zero decodable audio frames.",
                    code="CORRUPTED_AUDIO",
                )

            duration_sec: float | None = None
            if container.duration is not None and container.duration > 0:
                duration_sec = float(container.duration) / float(av.time_base)
            elif stream.duration is not None and stream.time_base is not None and stream.duration > 0:
                duration_sec = float(stream.duration * stream.time_base)
            elif sample_rate and total_samples > 0:
                duration_sec = float(total_samples) / float(sample_rate)

            if duration_sec is None or duration_sec <= 0.0:
                raise AudioValidationError(
                    "Unable to determine positive audio duration.",
                    code="INVALID_DURATION",
                )

            return duration_sec, sample_rate, channels
    except AudioValidationError:
        raise
    except ImportError:
        pass
    except Exception as exc:
        raise AudioValidationError(
            f"Corrupted or unreadable audio container: {exc}",
            code="CORRUPTED_AUDIO",
        ) from exc

    # Fallback inspection when PyAV is unavailable
    if expected_format == "wav":
        try:
            with wave.open(str(file_path), "rb") as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                if frames <= 0 or rate <= 0:
                    raise AudioValidationError("WAV file has zero audio frames.", code="CORRUPTED_AUDIO")
                raw = wav_file.readframes(frames)
                if not raw:
                    raise AudioValidationError("WAV file payload is empty.", code="CORRUPTED_AUDIO")
                return float(frames) / float(rate), rate, channels
        except AudioValidationError:
            raise
        except Exception as exc:
            raise AudioValidationError(f"Corrupted WAV file: {exc}", code="CORRUPTED_AUDIO") from exc

    try:
        from mutagen import File as MutagenFile  # type: ignore[import-untyped]

        parsed = MutagenFile(str(file_path))
        if parsed is None or parsed.info is None or getattr(parsed.info, "length", 0) <= 0:
            raise AudioValidationError("Corrupted or unrecognized audio metadata.", code="CORRUPTED_AUDIO")
        return (
            float(parsed.info.length),
            getattr(parsed.info, "sample_rate", None),
            getattr(parsed.info, "channels", None),
        )
    except AudioValidationError:
        raise
    except Exception as exc:
        raise AudioValidationError(f"Unable to inspect audio file: {exc}", code="CORRUPTED_AUDIO") from exc


def validate_audio_file(
    file_path: Path,
    original_filename: str | None = None,
    settings: Settings | None = None,
) -> AudioValidationResult:
    """Validate an audio file on disk for extension, magic bytes, size, corruption, and duration."""
    cfg = settings or get_settings()
    filename = Path(original_filename or file_path.name).name
    if not filename or "." not in filename:
        raise AudioValidationError("Audio filename must include a valid extension.", code="INVALID_EXTENSION")

    ext = filename.rsplit(".", 1)[-1].lower().strip()
    if ext not in cfg.allowed_audio_extensions_set:
        allowed = ", ".join(sorted(cfg.allowed_audio_extensions_set))
        raise AudioValidationError(
            f"Unsupported audio extension '.{ext}'. Allowed extensions: {allowed}.",
            code="UNSUPPORTED_EXTENSION",
        )

    if not file_path.exists() or not file_path.is_file():
        raise AudioValidationError("Audio file does not exist.", code="FILE_NOT_FOUND")

    size_bytes = file_path.stat().st_size
    if size_bytes <= 0:
        raise AudioValidationError("Uploaded audio file is empty (0 bytes).", code="EMPTY_AUDIO")

    if size_bytes > cfg.max_audio_size_bytes:
        raise AudioValidationError(
            f"Audio file size ({size_bytes} bytes) exceeds limit of {cfg.max_audio_size_mb} MB.",
            code="FILE_TOO_LARGE",
        )

    with file_path.open("rb") as handle:
        header = handle.read(64)

    detected_format = detect_audio_format_from_bytes(header)
    if detected_format is None:
        raise AudioValidationError(
            "File contents do not match any supported audio container format.",
            code="INVALID_MAGIC_BYTES",
        )

    if detected_format != ext:
        raise AudioValidationError(
            f"File content format '{detected_format}' does not match declared extension '.{ext}'.",
            code="EXTENSION_MISMATCH",
        )

    duration_sec, sample_rate, channels = _inspect_audio_stream(file_path, detected_format)
    if duration_sec > cfg.max_audio_duration_sec:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.2f}s) exceeds maximum allowed {cfg.max_audio_duration_sec:.0f}s.",
            code="DURATION_TOO_LONG",
        )

    content_hash = hash_audio_file(file_path)
    return AudioValidationResult(
        filename=filename,
        extension=ext,
        detected_format=detected_format,
        size_bytes=size_bytes,
        duration_sec=round(duration_sec, 4),
        content_hash=content_hash,
        sample_rate=sample_rate,
        channels=channels,
    )


def validate_audio_bytes(
    data: bytes,
    filename: str,
    temp_dir: Path,
    settings: Settings | None = None,
) -> tuple[AudioValidationResult, Path]:
    """Persist uploaded audio bytes to a temporary file and run full validation.

    Cleans up the temporary file if validation fails.
    """
    cfg = settings or get_settings()
    if not data:
        raise AudioValidationError("Uploaded audio payload is empty (0 bytes).", code="EMPTY_AUDIO")

    if len(data) > cfg.max_audio_size_bytes:
        raise AudioValidationError(
            f"Audio file size ({len(data)} bytes) exceeds limit of {cfg.max_audio_size_mb} MB.",
            code="FILE_TOO_LARGE",
        )

    temp_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    ext = safe_name.rsplit(".", 1)[-1].lower().strip() if "." in safe_name else "bin"
    content_hash = hash_audio_bytes(data)
    target_path = temp_dir / f"{content_hash}.{ext}"
    target_path.write_bytes(data)

    try:
        result = validate_audio_file(target_path, original_filename=safe_name, settings=cfg)
        return result, target_path
    except Exception:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise


def create_silent_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Helper for tests and healthchecks: generate valid PCM WAV audio bytes."""
    buf = io.BytesIO()
    n_frames = max(int(duration_sec * sample_rate), 1)
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()
