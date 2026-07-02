import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database.models import Message as MessageModel
from utils.logger import get_logger

logger = get_logger(__name__)


async def save_message(
    db: AsyncSession,
    session_id: str,
    role: str,
    content: str,
) -> MessageModel:
    message = MessageModel(
        id=str(uuid.uuid4()),
        session_id=session_id,
        role=role,
        content=content,
    )
    db.add(message)
    await db.flush()
    logger.debug("Message saved: session=%s role=%s", session_id, role)
    return message


async def get_messages_by_session(
    db: AsyncSession, session_id: str
) -> list[MessageModel]:
    result = await db.execute(
        select(MessageModel)
        .where(MessageModel.session_id == session_id)
        .order_by(MessageModel.created_at.asc())
    )
    return list(result.scalars().all())