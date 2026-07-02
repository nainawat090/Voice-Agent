"""
Streaming TTS - streams audio chunks over WebSocket for low-latency playback.
"""
import asyncio
import time
import edge_tts
from config.settings import get_settings
from utils.logger import get_logger
from tts.edge_tts_service import get_voice

logger = get_logger(__name__)
settings = get_settings()

CHUNK_SIZE = 4096  # bytes per audio chunk sent over WebSocket


async def stream_audio(
    text: str,
    voice_name: str | None = None,
):
    """
    Stream TTS audio as byte chunks.

    Usage:
        async for chunk in stream_audio("Hello world"):
            await websocket.send_bytes(chunk)

    Args:
        text: Text to synthesize
        voice_name: Voice key

    Yields:
        Raw audio bytes in chunks
    """
    if not text or not text.strip():
        raise ValueError("Cannot stream empty text.")

    voice = get_voice(voice_name)
    start = time.time()
    total_bytes = 0

    logger.info("Streaming TTS start: voice=%s | chars=%d", voice, len(text))

    try:
        communicate = edge_tts.Communicate(text=text, voice=voice)
        buffer = b""

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buffer += chunk["data"]
                # Emit chunks of fixed size for consistent streaming
                while len(buffer) >= CHUNK_SIZE:
                    yield buffer[:CHUNK_SIZE]
                    total_bytes += CHUNK_SIZE
                    buffer = buffer[CHUNK_SIZE:]

        # Emit remaining buffer
        if buffer:
            yield buffer
            total_bytes += len(buffer)

        latency = time.time() - start
        logger.info(
            "Streaming TTS complete: bytes=%d | latency=%.2fs",
            total_bytes, latency,
        )

    except Exception as exc:
        logger.error("Streaming TTS failed: %s", exc)
        raise RuntimeError(f"Streaming TTS error: {exc}")


async def stream_audio_sentences(
    text: str,
    voice_name: str | None = None,
):
    """
    Split text into sentences and stream each sentence's audio separately.
    Reduces perceived latency — first sentence starts playing immediately.

    Yields:
        {"type": "audio_chunk", "data": bytes, "sentence_index": int}
        {"type": "done", "total_sentences": int}
    """
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    logger.info("Sentence streaming: %d sentences", len(sentences))

    for i, sentence in enumerate(sentences):
        try:
            async for chunk in stream_audio(sentence, voice_name):
                yield {"type": "audio_chunk", "data": chunk, "sentence_index": i}
        except Exception as exc:
            logger.warning("Sentence %d TTS failed: %s", i, exc)
            continue

    yield {"type": "done", "total_sentences": len(sentences)}