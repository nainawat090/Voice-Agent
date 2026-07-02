import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete
from sqlalchemy.orm import selectinload

from database.models import Session as SessionModel, Message as MessageModel
from schemas.chat import SessionCreate, SessionOut, SessionDetail
from utils.logger import get_logger

logger = get_logger(__name__)


async def create_session(db: AsyncSession, data: SessionCreate) -> SessionModel:
    session = SessionModel(
        id=str(uuid.uuid4()),
        title=data.title,
    )
    db.add(session)
    await db.flush()
    await db.refresh(session)
    logger.info("Session created: %s", session.id)
    return session


async def get_all_sessions(db: AsyncSession) -> list[SessionModel]:
    result = await db.execute(
        select(SessionModel).order_by(SessionModel.created_at.desc())
    )
    return list(result.scalars().all())


async def get_session_by_id(db: AsyncSession, session_id: str) -> SessionModel | None:
    result = await db.execute(
        select(SessionModel)
        .options(selectinload(SessionModel.messages))
        .where(SessionModel.id == session_id)
    )
    return result.scalar_one_or_none()


async def delete_session(db: AsyncSession, session_id: str) -> bool:
    result = await db.execute(
        delete(SessionModel).where(SessionModel.id == session_id)
    )
    logger.info("Session deleted: %s (rows=%d)", session_id, result.rowcount)
    return result.rowcount > 0


async def update_session_title(db: AsyncSession, session_id: str, title: str) -> None:
    session = await db.get(SessionModel, session_id)
    if session:
        session.title = title
        await db.flush()
        logger.info("Session title updated: %s → %s", session_id, title)


async def update_session_summary(db: AsyncSession, session_id: str, summary: str) -> None:
    session = await db.get(SessionModel, session_id)
    if session:
        session.summary = summary
        await db.flush()
        logger.info("Session summary updated: %s", session_id)


async def count_messages(db: AsyncSession, session_id: str) -> int:
    result = await db.execute(
        select(func.count()).where(MessageModel.session_id == session_id)
    )
    return result.scalar_one()