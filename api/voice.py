"""
Voice API — POST /voice
Accepts audio file + session_id, returns text + audio response.
"""
import uuid
import os
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from database.db import get_db
from voice.voice_service import process_voice_message
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/voice", tags=["Voice AI"])

VOICE_UPLOADS_DIR = Path("./uploads/voice")
VOICE_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_AUDIO = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}


@router.post("", status_code=status.HTTP_200_OK)
async def voice_chat(
    session_id: str = Form(..., description="Existing session UUID"),
    file: UploadFile = File(..., description="Audio file (wav/mp3/m4a/ogg/webm)"),
    voice: str = Form(default="aria", description="TTS voice: aria, jenny, guy, ana, tony"),
    db: AsyncSession = Depends(get_db),
):
    """
    Voice chat endpoint.

    Workflow:
    Audio Upload → Groq Whisper STT → LangGraph → Groq LLM → Edge TTS → Audio Response

    Returns JSON with transcription, AI response text, and audio_url.
    """
    # Validate file type
    filename = file.filename or "audio"
    ext = Path(filename).suffix.lower()
    if not ext:
        ext = ".wav"  # default assumption
    if ext not in SUPPORTED_AUDIO:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Supported: {', '.join(SUPPORTED_AUDIO)}",
        )

    # Save uploaded audio to disk
    audio_id = uuid.uuid4().hex[:8]
    save_name = f"voice_{audio_id}{ext}"
    save_path = VOICE_UPLOADS_DIR / save_name

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        save_path.write_bytes(content)
        logger.info("Voice upload saved: %s | size=%d bytes", save_name, len(content))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Voice upload failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"File upload error: {exc}")

    # Run full voice pipeline
    try:
        result = await process_voice_message(
            db=db,
            session_id=session_id,
            audio_path=str(save_path),
            voice_name=voice,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Voice pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Voice processing error: {exc}")
    finally:
        # Clean up uploaded input file
        if save_path.exists():
            save_path.unlink()

    # Return response with audio URL
    audio_filename = Path(result["audio_path"]).name
    return {
        "text": result["text"],
        "response": result["response"],
        "audio_url": f"/api/v1/voice/audio/{audio_filename}",
        "session_id": result["session_id"],
        "latency": {
            "stt": result["stt_latency"],
            "llm": result["llm_latency"],
            "tts": result["tts_latency"],
            "total": result["total_latency"],
        },
    }


@router.get("/audio/{filename}", tags=["Voice AI"])
async def get_audio(filename: str):
    """Serve a generated TTS audio file."""
    audio_path = Path("./audio_outputs") / filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(
        path=str(audio_path),
        media_type="audio/mpeg",
        filename=filename,
    )


@router.get("/voices", tags=["Voice AI"])
async def get_voices():
    """List available TTS voices."""
    from tts.edge_tts_service import list_voices
    return await list_voices()