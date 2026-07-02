from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Groq
    groq_api_key: str = "gsk_your_key_here"
    groq_model: str = "llama-3.3-70b-versatile"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""
    redis_db: int = 0

    # SQLite
    database_url: str = "sqlite+aiosqlite:///./chat.db"

    # App
    app_env: str = "development"
    log_level: str = "INFO"
    max_redis_messages: int = 20
    title_trigger_count: int = 5
    summary_trigger_count: int = 20

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()