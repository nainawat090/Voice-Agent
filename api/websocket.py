"""
WebSocket endpoint — /ws/chat
Supports:
  - Real-time text chat with streaming LLM responses
  - Real-time voice: audio chunks → VAD → STT → LLM → TTS → audio stream
"""
from database.db import AsyncSessionLocal
import asyncio
import json
import time
import uuid
from pathlib import Path
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from database.db import AsyncSessionLocal
from stt.whisper import speech_to_text
from stt.vad import StreamingVAD
from tts.streaming_tts import stream_audio
from agent.graph import run_agent
from services.session_service import get_session_by_id, count_messages, update_session_title, update_session_summary
from services.message_service import save_message
from memory.redis_memory import push_message
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()
router = APIRouter(prefix="/ws", tags=["WebSocket"])

VOICE_TEMP_DIR = Path("./uploads/voice_ws")
VOICE_TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Track active WebSocket connections
active_connections: dict[str, WebSocket] = {}


async def _send_json(ws: WebSocket, data: dict):
    """Send JSON message safely."""
    try:
        await ws.send_json(data)
    except Exception as exc:
        logger.warning("WS send_json failed: %s", exc)


async def _send_bytes(ws: WebSocket, data: bytes):
    """Send binary message safely."""
    try:
        await ws.send_bytes(data)
    except Exception as exc:
        logger.warning("WS send_bytes failed: %s", exc)


async def _handle_text_message(
    ws: WebSocket,
    session_id: str,
    message: str,
    db: AsyncSession,
):
    start = time.time()
    await _send_json(ws, {"type": "thinking", "session_id": session_id})

    try:
        # Check for documents in this session
        from sqlalchemy import select, func
        from database.models import Document
        doc_count_result = await db.execute(
            select(func.count()).where(Document.session_id == session_id)
        )
        has_docs = doc_count_result.scalar_one() > 0

        current_count = await count_messages(db, session_id)
        new_count = current_count + 2

        # Add hint if session has documents
        agent_message = message
        if has_docs:
            agent_message = f"{message} [SYSTEM: This session has uploaded documents. Use RAG if the question could relate to them.]"

        from groq import AsyncGroq
        from memory.redis_memory import get_messages as get_redis_msgs

        client = AsyncGroq(api_key=settings.groq_api_key)
        history = await get_redis_msgs(session_id)

        messages_for_llm = [
            {"role": "system", "content": "You are a helpful, concise AI assistant."},
            *history,
            {"role": "user", "content": agent_message},
        ]

        full_response = ""
        await _send_json(ws, {"type": "stream_start", "session_id": session_id})

        stream = await client.chat.completions.create(
            model=settings.groq_model,
            messages=messages_for_llm,
            stream=True,
            max_tokens=1024,
        )

        async for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                full_response += token
                await _send_json(ws, {"type": "token", "token": token})

        await _send_json(ws, {
            "type": "stream_end",
            "response": full_response,
            "session_id": session_id,
            "latency": round(time.time() - start, 3),
        })

        # Save original message to Redis + SQLite
        await push_message(session_id, "user", message)
        await push_message(session_id, "assistant", full_response)
        await save_message(db, session_id, "user", message)
        await save_message(db, session_id, "assistant", full_response)

    except Exception as exc:
        logger.error("WS text handler error: %s", exc)
        await _send_json(ws, {"type": "error", "message": str(exc)})

        
async def _handle_voice_message(
    ws: WebSocket,
    session_id: str,
    audio_bytes: bytes,
    voice_name: str,
    db: AsyncSession,
):
    """
    Handle voice audio bytes:
    1. Save to temp file
    2. STT via Groq Whisper
    3. LLM via LangGraph
    4. TTS via Edge TTS streaming
    """
    start = time.time()
    temp_path = VOICE_TEMP_DIR / f"ws_{uuid.uuid4().hex[:8]}.wav"

    try:
        # Save audio
        temp_path.write_bytes(audio_bytes)
        await _send_json(ws, {"type": "stt_start"})

        # STT
        stt_start = time.time()
        transcribed = await speech_to_text(str(temp_path))
        stt_latency = time.time() - stt_start

        if not transcribed:
            await _send_json(ws, {"type": "stt_empty", "message": "No speech detected."})
            return

        await _send_json(ws, {
            "type": "stt_result",
            "text": transcribed,
            "stt_latency": round(stt_latency, 3),
        })

        # LangGraph
        llm_start = time.time()
        current_count = await count_messages(db, session_id)
        agent_result = await run_agent(
            session_id=session_id,
            user_message=transcribed,
            message_count=current_count + 2,
            title_trigger=settings.title_trigger_count,
            summary_trigger=settings.summary_trigger_count,
        )
        ai_response = agent_result["response"]
        llm_latency = time.time() - llm_start

        await _send_json(ws, {
            "type": "llm_result",
            "response": ai_response,
            "llm_latency": round(llm_latency, 3),
        })

        # Save messages
        await save_message(db, session_id, "user", f"[Voice] {transcribed}")
        await save_message(db, session_id, "assistant", ai_response)

        # Stream TTS audio back
        tts_start = time.time()
        await _send_json(ws, {"type": "tts_start"})
        chunk_count = 0
        async for audio_chunk in stream_audio(ai_response, voice_name=voice_name):
            await _send_bytes(ws, audio_chunk)
            chunk_count += 1

        tts_latency = time.time() - tts_start
        await _send_json(ws, {
            "type": "tts_end",
            "tts_latency": round(tts_latency, 3),
            "total_latency": round(time.time() - start, 3),
        })

        logger.info(
            "WS voice complete: session=%s | stt=%.2fs | llm=%.2fs | tts=%.2fs",
            session_id, stt_latency, llm_latency, tts_latency,
        )

    except Exception as exc:
        logger.error("WS voice handler error: %s", exc)
        await _send_json(ws, {"type": "error", "message": str(exc)})
    finally:
        if temp_path.exists():
            temp_path.unlink()


@router.websocket("/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    conn_id = uuid.uuid4().hex[:8]
    active_connections[conn_id] = websocket
    logger.info("WS connected: conn_id=%s | total=%d", conn_id, len(active_connections))

    session_id = None
    voice_name = "aria"
    expecting_audio = False

    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive(), timeout=300)
            except asyncio.TimeoutError:
                await _send_json(websocket, {"type": "ping"})
                continue

            if data.get("bytes"):
                if expecting_audio and session_id:
                    expecting_audio = False
                    async with AsyncSessionLocal() as db:
                        await _handle_voice_message(
                            ws=websocket,
                            session_id=session_id,
                            audio_bytes=data["bytes"],
                            voice_name=voice_name,
                            db=db,
                        )
                continue

            raw = data.get("text", "")
            if not raw:
                continue

            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await _send_json(websocket, {"type": "error", "message": "Invalid JSON."})
                continue

            msg_type = payload.get("type", "")

            if msg_type == "text":
                session_id = payload.get("session_id")
                message = payload.get("message", "").strip()
                if not session_id or not message:
                    await _send_json(websocket, {"type": "error", "message": "session_id and message required."})
                    continue
                async with AsyncSessionLocal() as db:
                    session = await get_session_by_id(db, session_id)
                    if not session:
                        await _send_json(websocket, {"type": "error", "message": f"Session '{session_id}' not found."})
                        continue
                    await _handle_text_message(websocket, session_id, message, db)

            elif msg_type == "voice":
                session_id = payload.get("session_id")
                voice_name = payload.get("voice", "aria")
                if not session_id:
                    await _send_json(websocket, {"type": "error", "message": "session_id required."})
                    continue
                async with AsyncSessionLocal() as db:
                    session = await get_session_by_id(db, session_id)
                    if not session:
                        await _send_json(websocket, {"type": "error", "message": f"Session '{session_id}' not found."})
                        continue
                expecting_audio = True
                await _send_json(websocket, {"type": "ready_for_audio"})

            elif msg_type == "ping":
                await _send_json(websocket, {"type": "pong"})

            else:
                await _send_json(websocket, {"type": "error", "message": f"Unknown type: {msg_type}"})

    except WebSocketDisconnect:
        logger.info("WS disconnected: conn_id=%s", conn_id)
    except Exception as exc:
        logger.error("WS error: conn_id=%s | %s", conn_id, exc)
    finally:
        active_connections.pop(conn_id, None)


@router.get("/stats", tags=["WebSocket"])
async def ws_stats():
    """Return active WebSocket connection count."""
    return {"active_connections": len(active_connections)}