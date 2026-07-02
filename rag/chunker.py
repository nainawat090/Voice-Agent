from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.logger import get_logger
logger = get_logger(__name__)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def chunk_text(
    text: str,
    session_id: str,
    filename: str,
) -> list[dict]:
    """
    Split text into chunks with metadata.
    Returns list of dicts: {text, session_id, filename, chunk_number}
    """
    if not text or not text.strip():
        raise ValueError("Cannot chunk empty text.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_text(text)

    if not raw_chunks:
        raise ValueError("Text splitting produced no chunks.")

    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        if chunk_text.strip():
            chunks.append({
                "text": chunk_text.strip(),
                "metadata": {
                    "session_id": session_id,
                    "filename": filename,
                    "chunk_number": i,
                },
            })

    logger.info(
        "Chunked: filename=%s | session=%s | chunks=%d",
        filename, session_id, len(chunks),
    )
    return chunks