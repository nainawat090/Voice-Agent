from sentence_transformers import SentenceTransformer
from utils.logger import get_logger

logger = get_logger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", MODEL_NAME)
        _model = SentenceTransformer(MODEL_NAME)
        logger.info("Embedding model loaded.")
    return _model


def get_embedding(text: str) -> list[float]:
    """
    Generate embedding for a single text string.
    BGE models work best with a query prefix for retrieval.
    """
    if not text or not text.strip():
        raise ValueError("Cannot embed empty text.")
    model = get_model()
    # BGE recommendation: prefix queries with "Represent this sentence:"
    prefixed = f"Represent this sentence: {text}"
    embedding = model.encode(prefixed, normalize_embeddings=True)
    return embedding.tolist()


def embed_documents(chunks: list[dict]) -> list[dict]:
    """
    Embed a list of chunk dicts (each has 'text' and 'metadata').
    Returns same list with 'embedding' added to each dict.
    """
    if not chunks:
        raise ValueError("No chunks to embed.")

    model = get_model()
    texts = [f"Represent this sentence: {c['text']}" for c in chunks]

    logger.info("Embedding %d chunks...", len(texts))
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    logger.info("Embeddings generated: count=%d", len(embeddings))

    result = []
    for chunk, emb in zip(chunks, embeddings):
        result.append({**chunk, "embedding": emb.tolist()})

    return result