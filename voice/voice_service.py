"""
Voice Service — orchestrates the full voice pipeline:
Audio → STT → LangGraph → LLM → TTS → Audio Response
"""
import time
import uuid
from pathlib import Path
from sqlalchemy.ext.asyncio import AsyncSession

from stt.whisper import speech_to_text
from tts.edge_tts_service import text_to_speech
from agent.graph import run_agent
from services.session_service import get_session_by_id, count_messages, update_session_title, update_session_summary
from services.message_service import save_message
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


async def process_voice_message(
    db: AsyncSession,
    session_id: str,
    audio_path: str,
    voice_name: str | None = None,
) -> dict:
    """
    Full voice pipeline:
    1. STT: Audio → Text (Groq Whisper)
    2. LangGraph: Text → AI Response
    3. TTS: Response → Audio (Edge TTS)

    Returns:
        {
            "text": transcribed user text,
            "response": AI response text,
            "audio_path": path to TTS audio file,
            "session_id": session_id,
            "stt_latency": float,
            "llm_latency": float,
            "tts_latency": float,
            "total_latency": float,
        }
    """
    total_start = time.time()

    # Validate session
    session = await get_session_by_id(db, session_id)
    if not session:
        raise ValueError(f"Session '{session_id}' not found.")

    # ── Step 1: Speech to Text ────────────────────────────────────────────
    stt_start = time.time()
    logger.info("Voice pipeline STT start: session=%s", session_id)

    transcribed_text = await speech_to_text(audio_path)
    stt_latency = time.time() - stt_start

    if not transcribed_text:
        raise ValueError("No speech detected in audio. Please speak clearly.")

    logger.info(
        "STT done: session=%s | text=%.60s | latency=%.2fs",
        session_id, transcribed_text, stt_latency,
    )

    # ── Step 2: LangGraph Agent ───────────────────────────────────────────
    llm_start = time.time()
    current_count = await count_messages(db, session_id)
    new_count = current_count + 2

    agent_result = await run_agent(
        session_id=session_id,
        user_message=transcribed_text,
        message_count=new_count,
        title_trigger=settings.title_trigger_count,
        summary_trigger=settings.summary_trigger_count,
    )

    ai_response = agent_result["response"]
    llm_latency = time.time() - llm_start

    logger.info(
        "LLM done: session=%s | reply=%.60s | latency=%.2fs",
        session_id, ai_response, llm_latency,
    )

    # ── Step 3: Save messages to SQLite ──────────────────────────────────
    await save_message(db, session_id, "user", f"[Voice] {transcribed_text}")
    await save_message(db, session_id, "assistant", ai_response)

    # Apply auto-generated title/summary
    if agent_result.get("new_title") and not session.title:
        await update_session_title(db, session_id, agent_result["new_title"])
    if agent_result.get("new_summary"):
        await update_session_summary(db, session_id, agent_result["new_summary"])

    # ── Step 4: Text to Speech ────────────────────────────────────────────
    tts_start = time.time()
    audio_output_path = await text_to_speech(ai_response, voice_name=voice_name)
    tts_latency = time.time() - tts_start

    total_latency = time.time() - total_start

    logger.info(
        "Voice pipeline complete: session=%s | stt=%.2fs | llm=%.2fs | tts=%.2fs | total=%.2fs",
        session_id, stt_latency, llm_latency, tts_latency, total_latency,
    )

    return {
        "text": transcribed_text,
        "response": ai_response,
        "audio_path": audio_output_path,
        "session_id": session_id,
        "stt_latency": round(stt_latency, 3),
        "llm_latency": round(llm_latency, 3),
        "tts_latency": round(tts_latency, 3),
        "total_latency": round(total_latency, 3),
    }


async def process_text_to_voice(
    text: str,
    voice_name: str | None = None,
) -> str:
    """Convert plain text to audio file. Returns audio path."""
    return await text_to_speech(text, voice_name=voice_name)