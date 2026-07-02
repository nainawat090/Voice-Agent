from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ── Message schemas ──────────────────────────────────────────────────────────

class MessageBase(BaseModel):
    role: str
    content: str


class MessageCreate(MessageBase):
    session_id: str


class MessageOut(MessageBase):
    id: str
    session_id: str
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Session schemas ──────────────────────────────────────────────────────────

class SessionCreate(BaseModel):
    title: Optional[str] = None


class SessionOut(BaseModel):
    id: str
    title: Optional[str] = None
    summary: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class SessionDetail(SessionOut):
    messages: list[MessageOut] = []


# ── Chat schemas ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="UUID of an existing session")
    message: str = Field(..., min_length=1, description="User message text")


class ChatResponse(BaseModel):
    response: str
    session_id: str