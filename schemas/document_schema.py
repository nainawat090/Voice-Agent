from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    status: str


class DocumentRecord(BaseModel):
    id: int
    session_id: str
    filename: str
    filepath: str
    uploaded_at: datetime

    model_config = {"from_attributes": True}


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]


class RAGRequest(BaseModel):
    session_id: str
    question: str