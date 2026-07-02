from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from agent.graph import run_agent
from services.session_service import (
    get_session_by_id,
    count_messages,
    update_session_title,
    update_session_summary,
)
from services.message_service import save_message
from database.models import Document
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


async def session_has_documents(db: AsyncSession, session_id: str) -> bool:
    """Check if the session has any uploaded documents."""
    result = await db.execute(
        select(func.count()).where(Document.session_id == session_id)
    )
    count = result.scalar_one()
    return count > 0


async def process_chat(
    db: AsyncSession,
    session_id: str,
    user_message: str,
) -> str:
    # 1. Validate session exists
    session = await get_session_by_id(db, session_id)
    if not session:
        raise ValueError(f"Session {session_id} not found")

    # 2. Check if session has documents — hint the agent
    has_docs = await session_has_documents(db, session_id)

    # 3. If session has documents, append a hint to help intent classification
    agent_message = user_message
    if has_docs:
        agent_message = f"{user_message} [SYSTEM: This session has uploaded documents. Use RAG if the question could relate to them.]"

    # 4. Get current message count
    current_count = await count_messages(db, session_id)
    new_count = current_count + 2

    # 5. Run LangGraph agent
    result = await run_agent(
        session_id=session_id,
        user_message=agent_message,
        message_count=new_count,
        title_trigger=settings.title_trigger_count,
        summary_trigger=settings.summary_trigger_count,
    )

    assistant_reply: str = result["response"]

    # 6. Save original user message (not the hinted one) to SQLite
    await save_message(db, session_id, "user", user_message)
    await save_message(db, session_id, "assistant", assistant_reply)

    # 7. Apply auto-generated title/summary
    if result.get("new_title") and not session.title:
        await update_session_title(db, session_id, result["new_title"])
    if result.get("new_summary"):
        await update_session_summary(db, session_id, result["new_summary"])

    return assistant_reply