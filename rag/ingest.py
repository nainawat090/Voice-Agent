from rag.loader import load_document
from rag.chunker import chunk_text
from rag.embedding_model import embed_documents
from vectordb.chroma_client import add_documents
from utils.logger import get_logger

logger = get_logger(__name__)


async def ingest_document(
    filepath: str,
    filename: str,
    session_id: str,
    document_id: str,
) -> dict:
    """
    Full ingestion pipeline:
    Load → Chunk → Embed → Store in ChromaDB

    Returns: {number_of_chunks, document_name, session_id}
    """
    logger.info("Ingestion start: file=%s | session=%s", filename, session_id)

    # Step 1: Load
    raw_text = load_document(filepath)
    if not raw_text or not raw_text.strip():
        raise ValueError(f"Document '{filename}' produced no extractable text.")

    # Step 2: Chunk
    chunks = chunk_text(raw_text, session_id=session_id, filename=filename)
    if not chunks:
        raise ValueError(f"Document '{filename}' could not be chunked.")

    # Step 3: Embed
    embedded_chunks = embed_documents(chunks)

    # Step 4: Store in ChromaDB
    embeddings = [c["embedding"] for c in embedded_chunks]
    add_documents(
        chunks=chunks,
        embeddings=embeddings,
        document_id=document_id,
    )

    logger.info(
        "Ingestion complete: file=%s | chunks=%d | session=%s",
        filename, len(chunks), session_id,
    )

    return {
        "number_of_chunks": len(chunks),
        "document_name": filename,
        "session_id": session_id,
    }