import json
import redis.asyncio as aioredis
from typing import Optional
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_redis_client: Optional[aioredis.Redis] = None


def get_redis_client() -> aioredis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            db=settings.redis_db,
            decode_responses=True,
        )
    return _redis_client


async def close_redis() -> None:
    global _redis_client
    if _redis_client:
        await _redis_client.aclose()
        _redis_client = None


def _session_key(session_id: str) -> str:
    return f"chat:session:{session_id}:messages"


async def push_message(session_id: str, role: str, content: str) -> None:
    """Append a message and keep only the last MAX_REDIS_MESSAGES."""
    client = get_redis_client()
    key = _session_key(session_id)
    payload = json.dumps({"role": role, "content": content})
    async with client.pipeline(transaction=True) as pipe:
        pipe.rpush(key, payload)
        pipe.ltrim(key, -settings.max_redis_messages, -1)
        await pipe.execute()
    logger.debug("Redis push [%s] role=%s", session_id, role)


async def get_messages(session_id: str) -> list[dict]:
    """Return up to MAX_REDIS_MESSAGES messages for the session."""
    client = get_redis_client()
    key = _session_key(session_id)
    raw = await client.lrange(key, 0, -1)
    messages = [json.loads(r) for r in raw]
    logger.debug("Redis get [%s] count=%d", session_id, len(messages))
    return messages


async def delete_session_memory(session_id: str) -> None:
    """Remove all cached messages for a session."""
    client = get_redis_client()
    await client.delete(_session_key(session_id))
    logger.info("Redis memory cleared for session %s", session_id)


async def ping_redis() -> bool:
    try:
        client = get_redis_client()
        return await client.ping()
    except Exception as exc:
        logger.warning("Redis ping failed: %s", exc)
        return False