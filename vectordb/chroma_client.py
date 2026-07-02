import chromadb
from chromadb.config import Settings
from utils.logger import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "session_documents"
CHROMA_PATH = "./vectordb/chroma_store"

_client = None
_collection = None


def get_chroma_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        logger.info("ChromaDB client initialized at %s", CHROMA_PATH)
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = get_chroma_client()
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB collection ready: %s", COLLECTION_NAME)
    return _collection


def add_documents(
    chunks: list[dict],
    embeddings: list[list[float]],
    document_id: str,
) -> None:
    """
    Add embedded chunks to ChromaDB.
    chunks: list of {text, metadata: {session_id, filename, chunk_number}}
    """
    collection = get_collection()

    ids = [f"{document_id}_chunk_{c['metadata']['chunk_number']}" for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "session_id": c["metadata"]["session_id"],
            "filename": c["metadata"]["filename"],
            "chunk_id": c["metadata"]["chunk_number"],
            "document_id": document_id,
        }
        for c in chunks
    ]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    logger.info(
        "ChromaDB insert: document_id=%s | chunks=%d", document_id, len(chunks)
    )


def similarity_search(
    query_embedding: list[float],
    session_id: str,
    n_results: int = 10,
) -> list[dict]:
    """
    Search ChromaDB for similar chunks, filtered by session_id.
    Returns list of {text, metadata, distance}.
    """
    collection = get_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={"session_id": session_id},
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        logger.warning("No results found for session=%s", session_id)
        return []

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({"text": doc, "metadata": meta, "distance": dist})

    logger.info(
        "ChromaDB search: session=%s | results=%d", session_id, len(output)
    )
    return output


def delete_documents(document_id: str) -> None:
    """Delete all chunks belonging to a document."""
    collection = get_collection()
    collection.delete(where={"document_id": document_id})
    logger.info("ChromaDB delete: document_id=%s", document_id)