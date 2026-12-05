"""Canonical SHA-256 hashing utilities for call deduplication."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")


def hash_audio_bytes(data: bytes) -> str:
    """Return domain-separated SHA-256 hex digest for raw audio bytes."""
    hasher = hashlib.sha256()
    hasher.update(b"audio\x00")
    hasher.update(data)
    return hasher.hexdigest()


def hash_audio_file(file_path: Path, chunk_size: int = 65536) -> str:
    """Stream an audio file and return the identical SHA-256 digest as hash_audio_bytes."""
    hasher = hashlib.sha256()
    hasher.update(b"audio\x00")
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def canonicalize_transcript(text: str) -> str:
    """Normalize line endings, Unicode form, and redundant whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for raw_line in normalized.split("\n"):
        collapsed = _HORIZONTAL_WS_RE.sub(" ", raw_line).strip()
        if collapsed:
            lines.append(collapsed)
    return "\n".join(lines)


def hash_transcript(text: str) -> str:
    """Return canonical SHA-256 hex digest for a raw text transcript."""
    canonical = canonicalize_transcript(text)
    hasher = hashlib.sha256()
    hasher.update(b"transcript\x00")
    hasher.update(canonical.encode("utf-8"))
    return hasher.hexdigest()


def hash_turns(turns: Sequence[Mapping[str, Any]]) -> str:
    """Return deterministic SHA-256 digest for structured conversation turns."""
    canonical_turns = [
        {
            "speaker": canonicalize_transcript(str(turn.get("speaker", "unknown"))).lower(),
            "text": canonicalize_transcript(str(turn.get("text", ""))),
        }
        for turn in turns
    ]
    payload = json.dumps(canonical_turns, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    hasher = hashlib.sha256()
    hasher.update(b"turns\x00")
    hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()
