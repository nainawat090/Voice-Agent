from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles        # ← ADD
from fastapi.responses import FileResponse         # ← ADD

from database.db import init_db
from memory.redis_memory import close_redis
from api.sessions import router as sessions_router
from api.chat import router as chat_router
from api.health import router as health_router
from api.documents import router as documents_router
from api.voice import router as voice_router
from api.websocket import router as websocket_router
from utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — initialising database …")
    await init_db()
    logger.info("Database ready. Application started.")
    yield
    logger.info("Shutting down — closing Redis connection …")
    await close_redis()
    logger.info("Goodbye.")


app = FastAPI(
    title="AI Chat + Voice Backend",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routers
app.include_router(health_router)
app.include_router(sessions_router,  prefix="/api/v1")
app.include_router(chat_router,      prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(voice_router,     prefix="/api/v1")
app.include_router(websocket_router)

# Frontend                                          ← ADD THESE
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/app")
async def serve_frontend():
    return FileResponse("static/index.html")

@app.get("/")
async def root():
    return FileResponse("static/index.html")      # ← root also serves frontend