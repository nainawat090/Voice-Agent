from groq import AsyncGroq
from rag.retriever import retrieve_chunks
from rag.reranker import rerank_chunks
from rag.prompts import (
    RAG_SYSTEM_PROMPT,
    build_rag_prompt,
    build_context_string,
    extract_sources,
)
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_groq_client: AsyncGroq | None = None


def get_groq_client() -> AsyncGroq:
    global _groq_client
    if _groq_client is None:
        _groq_client = AsyncGroq(api_key=settings.groq_api_key)
    return _groq_client


async def answer_with_rag(session_id: str, question: str) -> dict:
    """
    Full RAG pipeline:
    Question → Retriever → Reranker → Context → Groq LLM → Answer + Sources
    """
    logger.info("RAG start: session=%s | question=%.60s", session_id, question)

    # Step 1: Retrieve top 10 chunks
    chunks = await retrieve_chunks(session_id=session_id, question=question, n_results=10)

    if not chunks:
        return {
            "answer": "I could not find this information in the uploaded documents. Please upload relevant documents for this session first.",
            "sources": [],
        }

    # Step 2: Rerank → top 3
    top_chunks = rerank_chunks(question=question, chunks=chunks, top_k=3)

    # Step 3: Build context
    context = build_context_string(top_chunks)

    # Step 4: Build prompt
    user_prompt = build_rag_prompt(context=context, question=question)

    # Step 5: Call Groq
    client = get_groq_client()
    response = await client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    answer = response.choices[0].message.content or ""
    sources = extract_sources(top_chunks)

    logger.info(
        "RAG complete: session=%s | sources=%d | answer_len=%d",
        session_id, len(sources), len(answer),
    )
    return {"answer": answer, "sources": sources}