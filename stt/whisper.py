"""
Speech-to-Text using Groq Whisper API.
Supports: wav, mp3, m4a, ogg, webm
"""
import os
import time
from pathlib import Path
from groq import AsyncGroq
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}
MAX_FILE_SIZE_MB = 25  # Groq Whisper limit

_client = None


def get_groq_client() -> AsyncGroq:
    global _client
    if _client is None:
        _client = AsyncGroq(api_key=settings.groq_api_key)
    return _client


async def speech_to_text(audio_path: str) -> str:
    """
    Transcribe audio file using Groq Whisper API.

    Args:
        audio_path: Path to the audio file on disk

    Returns:
        Transcribed text string

    Raises:
        ValueError: Invalid file type or empty file
        RuntimeError: Whisper API failure
    """
    start = time.time()
    path = Path(audio_path)

    # Validate file exists
    if not path.exists():
        raise ValueError(f"Audio file not found: {audio_path}")

    # Validate extension
    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_FORMATS)}"
        )

    # Validate file size
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"Audio file too large: {size_mb:.1f}MB. Max: {MAX_FILE_SIZE_MB}MB")

    if path.stat().st_size == 0:
        raise ValueError("Audio file is empty.")

    logger.info("STT start: file=%s | size=%.2fMB", path.name, size_mb)

    try:
        client = get_groq_client()
        with open(audio_path, "rb") as audio_file:
            transcription = await client.audio.transcriptions.create(
                file=(path.name, audio_file),
                model="whisper-large-v3",
                response_format="text",
                language="en",
            )

        text = transcription.strip() if isinstance(transcription, str) else transcription.text.strip()

        latency = time.time() - start
        logger.info(
            "STT complete: file=%s | chars=%d | latency=%.2fs",
            path.name, len(text), latency,
        )

        if not text:
            logger.warning("STT returned empty transcription for: %s", path.name)
            return ""

        return text

    except Exception as exc:
        logger.error("STT failed: file=%s | error=%s", path.name, exc)
        raise RuntimeError(f"Whisper transcription failed: {exc}")


async def validate_audio(audio_path: str) -> dict:
    """Return metadata about an audio file without transcribing."""
    path = Path(audio_path)
    if not path.exists():
        return {"valid": False, "reason": "File not found"}

    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        return {"valid": False, "reason": f"Unsupported format: {ext}"}

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return {"valid": False, "reason": f"Too large: {size_mb:.1f}MB"}

    return {
        "valid": True,
        "filename": path.name,
        "size_mb": round(size_mb, 2),
        "format": ext,
    }