from rag.embedding_model import get_embedding
from vectordb.chroma_client import similarity_search
from utils.logger import get_logger

logger = get_logger(__name__)


async def retrieve_chunks(
    session_id: str,
    question: str,
    n_results: int = 10,
) -> list[dict]:
    """
    Retrieve top-N relevant chunks for a question within a session.

    Workflow:
    Question → Embedding → ChromaDB similarity search (session-filtered) → Top N chunks
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    logger.info(
        "Retrieval start: session=%s | question=%.60s", session_id, question
    )

    # Embed the query
    query_embedding = get_embedding(question)

    # Search ChromaDB filtered by session
    results = similarity_search(
        query_embedding=query_embedding,
        session_id=session_id,
        n_results=n_results,
    )

    if not results:
        logger.warning(
            "No chunks found for session=%s | question=%.60s",
            session_id, question,
        )
        return []

    logger.info(
        "Retrieval complete: session=%s | chunks_found=%d",
        session_id, len(results),
    )
    return results