RAG_SYSTEM_PROMPT = """You are a precise document assistant. You answer questions strictly based on the retrieved context provided below.

Rules:
- Answer ONLY from the retrieved context. Do not use outside knowledge.
- If the answer is not present in the context, say exactly: "I could not find this information in the uploaded documents."
- Do not hallucinate facts, names, dates, or numbers.
- Prefer direct quotes or paraphrases from the context over assumptions.
- Always cite which document and chunk your answer comes from.
- Be concise and factual.
"""


def build_rag_prompt(context: str, question: str) -> str:
    """
    Build the final RAG prompt string sent to the LLM.
    """
    return f"""Retrieved Context:
{context}

Question:
{question}

Answer:"""


def build_context_string(reranked_chunks: list[dict]) -> str:
    """
    Format top reranked chunks into a numbered context block.
    """
    if not reranked_chunks:
        return "No relevant context found."

    parts = []
    for i, chunk in enumerate(reranked_chunks, start=1):
        filename = chunk["metadata"].get("filename", "unknown")
        chunk_id = chunk["metadata"].get("chunk_id", i)
        parts.append(
            f"[{i}] Source: {filename} (chunk {chunk_id})\n{chunk['text']}"
        )

    return "\n\n---\n\n".join(parts)


def extract_sources(reranked_chunks: list[dict]) -> list[dict]:
    """
    Extract source citations from reranked chunks.
    """
    sources = []
    seen = set()
    for chunk in reranked_chunks:
        filename = chunk["metadata"].get("filename", "unknown")
        chunk_id = chunk["metadata"].get("chunk_id", 0)
        key = (filename, chunk_id)
        if key not in seen:
            seen.add(key)
            sources.append({"filename": filename, "chunk_id": chunk_id})
    return sources