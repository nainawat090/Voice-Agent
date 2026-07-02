from sentence_transformers import CrossEncoder
from utils.logger import get_logger

logger = get_logger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 3

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info("Loading reranker model: %s", RERANKER_MODEL)
        _reranker = CrossEncoder(RERANKER_MODEL)
        logger.info("Reranker model loaded.")
    return _reranker


def rerank_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Rerank retrieved chunks using a cross-encoder.

    Workflow:
    Top 10 chunks → Cross-encoder scoring → Top 3 chunks

    Returns reranked list with 'rerank_score' added to each chunk.
    """
    if not chunks:
        return []

    reranker = get_reranker()

    # Build (question, chunk_text) pairs for scoring
    pairs = [(question, c["text"]) for c in chunks]

    logger.info("Reranking %d chunks for question=%.60s", len(chunks), question)
    scores = reranker.predict(pairs)

    # Attach scores to chunks
    scored = []
    for chunk, score in zip(chunks, scores):
        scored.append({**chunk, "rerank_score": float(score)})

    # Sort descending by score
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    top = scored[:top_k]
    logger.info(
        "Reranking complete: input=%d | output=%d | top_score=%.4f",
        len(chunks), len(top), top[0]["rerank_score"] if top else 0,
    )
    return top