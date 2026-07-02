from groq import AsyncGroq
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_client: AsyncGroq | None = None


def get_groq_client() -> AsyncGroq:
    global _client
    if _client is None:
        _client = AsyncGroq(api_key=settings.groq_api_key)
    return _client


async def chat_completion(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> str:
    client = get_groq_client()
    selected_model = model or settings.groq_model
    logger.debug("LLM call model=%s messages=%d", selected_model, len(messages))

    response = await client.chat.completions.create(
        model=selected_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    reply = response.choices[0].message.content or ""
    logger.debug("LLM reply tokens=%d", response.usage.completion_tokens)
    return reply


async def generate_title(conversation_snippet: str) -> str:
    prompt = (
        "Based on the following conversation, generate a short, descriptive title "
        "(max 8 words). Return ONLY the title text, nothing else.\n\n"
        f"{conversation_snippet}"
    )
    return await chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=30,
    )


async def generate_summary(conversation_text: str) -> str:
    prompt = (
        "Summarize the following conversation in 2-3 sentences. "
        "Focus on key topics discussed and decisions made.\n\n"
        f"{conversation_text}"
    )
    return await chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=200,
    )