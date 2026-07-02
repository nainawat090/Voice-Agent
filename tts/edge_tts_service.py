"""
Text-to-Speech using Microsoft Edge TTS.
Supports multiple English neural voices with async generation.
"""
import os
import time
import uuid
from pathlib import Path
import edge_tts
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Available English voices
VOICES = {
    "aria":  "en-US-AriaNeural",
    "jenny": "en-US-JennyNeural",
    "guy":   "en-US-GuyNeural",
    "ana":   "en-US-AnaNeural",
    "tony":  "en-US-TonyNeural",
}

DEFAULT_VOICE = "aria"
AUDIO_OUTPUT_DIR = Path("./audio_outputs")
AUDIO_OUTPUT_DIR.mkdir(exist_ok=True)


def get_voice(voice_name: str | None = None) -> str:
    """Resolve voice name to Edge TTS voice string."""
    key = (voice_name or DEFAULT_VOICE).lower()
    return VOICES.get(key, VOICES[DEFAULT_VOICE])


async def text_to_speech(
    text: str,
    voice_name: str | None = None,
    output_path: str | None = None,
) -> str:
    """
    Convert text to speech using Edge TTS.

    Args:
        text: Text to synthesize
        voice_name: Voice key (aria, jenny, guy, ana, tony)
        output_path: Optional custom output path

    Returns:
        Path to generated audio file (.mp3)
    """
    if not text or not text.strip():
        raise ValueError("Cannot synthesize empty text.")

    start = time.time()
    voice = get_voice(voice_name)

    if output_path is None:
        filename = f"tts_{uuid.uuid4().hex[:8]}.mp3"
        output_path = str(AUDIO_OUTPUT_DIR / filename)

    logger.info("TTS start: voice=%s | chars=%d", voice, len(text))

    try:
        communicate = edge_tts.Communicate(text=text, voice=voice)
        await communicate.save(output_path)

        latency = time.time() - start
        file_size = Path(output_path).stat().st_size
        logger.info(
            "TTS complete: file=%s | size=%dB | latency=%.2fs",
            output_path, file_size, latency,
        )
        return output_path

    except Exception as exc:
        logger.error("TTS failed: voice=%s | error=%s", voice, exc)
        raise RuntimeError(f"Edge TTS synthesis failed: {exc}")


async def list_voices() -> list[dict]:
    """Return available English voices."""
    return [
        {"key": k, "voice": v}
        for k, v in VOICES.items()
    ]


def cleanup_audio_file(path: str, delay_seconds: int = 0) -> None:
    """Delete a generated audio file after serving."""
    try:
        p = Path(path)
        if p.exists():
            p.unlink()
            logger.debug("Cleaned up audio file: %s", path)
    except Exception as exc:
        logger.warning("Audio cleanup failed: %s | %s", path, exc)