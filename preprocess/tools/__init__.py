"""Preprocessing tools."""
from __future__ import annotations

# Core tools
from .f0_extraction import F0Extractor
from .vocal_detection import VocalDetector

# Some tools may live outside this package in different layouts across branches.
# Keep the public surface stable while avoiding hard import failures.
try:
    from .note_transcription.model import NoteTranscriber  # type: ignore
except Exception:  # pragma: no cover
    NoteTranscriber = None  # type: ignore
try:
    from .lyric_transcription import LyricTranscriber
except Exception:  # pragma: no cover
    LyricTranscriber = None  # type: ignore

__all__ = [
    "F0Extractor",
    "VocalDetector",
]

if LyricTranscriber is not None:
    __all__.append("LyricTranscriber")
if NoteTranscriber is not None:
    __all__.append("NoteTranscriber")
