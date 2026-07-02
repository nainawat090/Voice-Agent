import os
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database.db import get_db
from database.models import Document, Session as SessionModel
from rag.ingest import ingest_document
from services.rag_service import answer_with_rag
from schemas.document_schema import DocumentOut, RAGRequest, RAGResponse
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents / RAG"])

UPLOADS_DIR = Path("./uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    session_id: str = Form(..., description="Session UUID this document belongs to"),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    session = await db.get(SessionModel, session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: pdf, docx, txt",
        )

    document_id = str(uuid.uuid4())
    safe_filename = f"{document_id}_{filename}"
    filepath = UPLOADS_DIR / safe_filename

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        filepath.write_bytes(content)
        logger.info("File saved: %s", filepath)
    except Exception as exc:
        logger.error("File save failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"File save error: {exc}")

    doc_record = Document(
        session_id=session_id,
        filename=filename,
        filepath=str(filepath),
    )
    db.add(doc_record)
    await db.flush()

    try:
        result = await ingest_document(
            filepath=str(filepath),
            filename=filename,
            session_id=session_id,
            document_id=document_id,
        )
        logger.info("Upload complete: file=%s | chunks=%d", filename, result["number_of_chunks"])
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        if filepath.exists():
            filepath.unlink()
        raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}")

    return DocumentOut(document_id=document_id, filename=filename, status="processed")


@router.post("/query", response_model=RAGResponse)
async def query_documents(payload: RAGRequest, db: AsyncSession = Depends(get_db)):
    session = await db.get(SessionModel, payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{payload.session_id}' not found.")

    try:
        result = await answer_with_rag(session_id=payload.session_id, question=payload.question)
        return RAGResponse(answer=result["answer"], sources=result["sources"])
    except Exception as exc:
        logger.error("RAG query failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"RAG error: {exc}")


@router.get("/{session_id}")
async def list_documents(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.session_id == session_id))
    docs = result.scalars().all()
    return [{"id": d.id, "filename": d.filename, "uploaded_at": d.uploaded_at} for d in docs]