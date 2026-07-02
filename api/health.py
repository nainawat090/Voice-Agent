from fastapi import APIRouter
from memory.redis_memory import ping_redis

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health():
    redis_ok = await ping_redis()
    return {
        "status": "ok",
        "redis": "connected" if redis_ok else "unavailable",
    }