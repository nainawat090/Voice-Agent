from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.db import get_db
from memory.redis_memory import delete_session_memory
from schemas.chat import SessionCreate, SessionOut, SessionDetail
from services.session_service import (
    create_session,
    get_all_sessions,
    get_session_by_id,
    delete_session,
)
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
async def create_new_session(
    data: SessionCreate = SessionCreate(),
    db: AsyncSession = Depends(get_db),
):
    session = await create_session(db, data)
    return SessionOut.model_validate(session)


@router.get("", response_model=list[SessionOut])
async def list_sessions(db: AsyncSession = Depends(get_db)):
    sessions = await get_all_sessions(db)
    return [SessionOut.model_validate(s) for s in sessions]


@router.get("/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    session = await get_session_by_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionDetail.model_validate(session)


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_session(session_id: str, db: AsyncSession = Depends(get_db)):
    deleted = await delete_session(db, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    await delete_session_memory(session_id)
    logger.info("Session %s deleted", session_id)


from pydantic import BaseModel
from typing import Optional

class SessionUpdate(BaseModel):
    title: Optional[str] = None

@router.patch("/{session_id}", response_model=SessionOut)
async def rename_session(
    session_id: str,
    data: SessionUpdate,
    db: AsyncSession = Depends(get_db),
):
    from database.models import Session as SessionModel
    session = await db.get(SessionModel, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    session.title = data.title
    await db.flush()
    return SessionOut.model_validate(session)