<div align="center">

# 🧠 NeuralChat — AI Voice Agent

### Production-Ready AI Backend with Voice, RAG, and Real-Time Streaming

[![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent-purple?style=flat-square)](https://langchain-ai.github.io/langgraph)
[![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-orange?style=flat-square)](https://groq.com)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

## 📖 What is NeuralChat?

NeuralChat is a **production-ready AI backend** — a ChatGPT-like system that supports:

- 💬 **Real-time text chat** with streaming responses (token-by-token)
- 🎤 **Voice conversations** — speak and hear AI responses back
- 📄 **Document Q&A (RAG)** — upload PDFs, DOCX, TXT and ask questions
- 🧠 **Persistent memory** — Redis sliding window + SQLite history
- 🔀 **Intent routing** — auto-classifies CHAT / TOOL / RAG
- 📊 **Auto session management** — titles after 5 msgs, summaries every 20
- 🌐 **WebSocket streaming** — real-time text tokens + audio chunks
- 🖥️ **Built-in frontend** — dark-themed UI served by FastAPI itself

---

## 🏗️ Architecture

```
Client (Browser)
      │
      ├── REST API        → FastAPI Routers (api/)
      └── WebSocket       → /ws/chat
                │
                ▼
         Service Layer (services/)
                │
                ▼
      LangGraph Agent (agent/graph.py)
         │
         ├── input_node    → validate & log
         ├── memory_node   → load Redis history
         ├── intent_node   → classify: CHAT / TOOL / RAG
         │
         ├── gpt_node      → Groq LLaMA 3.3 70B
         ├── tool_node     → external APIs
         └── rag_node      → ChromaDB retrieval
         │
         ├── summary_node  → auto-title & summary
         └── output_node   → return response
                │
         ┌──────┴──────┐
         ▼             ▼
      SQLite         Redis
   (permanent)     (last 20 msgs)
```

### RAG Pipeline

```
Upload PDF/DOCX/TXT
       │
       ▼
  PyPDFLoader / Docx2txtLoader / TextLoader
       │
       ▼
  RecursiveCharacterTextSplitter
  (chunk_size=1000, overlap=200)
       │
       ▼
  BAAI/bge-small-en-v1.5 Embeddings
       │
       ▼
  ChromaDB (filtered by session_id)
       │
  On Query:
       │
       ▼
  Cosine Similarity → Top 10 chunks
       │
       ▼
  Cross-Encoder Reranker → Top 3 chunks
       │
       ▼
  Groq LLM with context → Answer + Sources
```

### Voice Pipeline

```
🎤 Microphone
       │
       ▼
  MediaRecorder (WebM audio)
       │
       ▼
  Groq Whisper STT (~0.9s)
       │
       ▼
  LangGraph Agent
       │
       ▼
  Groq LLaMA 3.3 70B
       │
       ▼
  Edge TTS (Microsoft Neural Voice)
       │
       ▼
  🔊 Audio streamed back to browser
```

---

## 📁 Folder Structure

```
backend/
│
├── main.py                     ← FastAPI app entry point
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
│
├── api/                        ← HTTP & WebSocket routers
│   ├── sessions.py             ← CRUD for chat sessions
│   ├── chat.py                 ← POST /chat
│   ├── documents.py            ← POST /documents (RAG upload)
│   ├── voice.py                ← POST /voice
│   ├── websocket.py            ← WS /ws/chat
│   └── health.py               ← GET /health
│
├── agent/
│   └── graph.py                ← LangGraph 8-node pipeline
│
├── services/                   ← Business logic layer
│   ├── chat_service.py
│   ├── session_service.py
│   ├── message_service.py
│   └── rag_service.py
│
├── rag/                        ← RAG pipeline
│   ├── loader.py               ← PDF/DOCX/TXT loading
│   ├── chunker.py              ← Text splitting
│   ├── embedding_model.py      ← BAAI/bge embeddings
│   ├── ingest.py               ← Full ingestion pipeline
│   ├── retriever.py            ← ChromaDB similarity search
│   ├── reranker.py             ← Cross-encoder reranking
│   └── prompts.py              ← RAG prompt templates
│
├── vectordb/
│   └── chroma_client.py        ← ChromaDB CRUD
│
├── stt/
│   ├── whisper.py              ← Groq Whisper STT
│   └── vad.py                  ← Voice Activity Detection
│
├── tts/
│   ├── edge_tts_service.py     ← Edge TTS synthesis
│   └── streaming_tts.py        ← Chunk streaming for WebSocket
│
├── voice/
│   └── voice_service.py        ← Voice pipeline orchestrator
│
├── memory/
│   └── redis_memory.py         ← Redis sliding window
│
├── database/
│   ├── models.py               ← SQLAlchemy ORM models
│   └── db.py                   ← Async engine + session factory
│
├── schemas/
│   ├── chat.py                 ← Pydantic request/response models
│   └── document_schema.py
│
├── config/
│   └── settings.py             ← Pydantic-settings (.env reader)
│
├── utils/
│   └── logger.py               ← Structured logging
│
├── static/
│   └── index.html              ← Frontend (served by FastAPI)
│
├── uploads/                    ← Uploaded documents (auto-created)
├── audio_outputs/              ← TTS audio files (auto-created)
└── vectordb/chroma_store/      ← ChromaDB persistent store
```

---

## ⚙️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **API** | FastAPI 0.111 | Async HTTP + WebSocket server |
| **Agent** | LangGraph | 8-node DAG workflow |
| **LLM** | Groq LLaMA 3.3 70B | Chat responses (200+ tok/s) |
| **STT** | Groq Whisper Large v3 | Speech to text (~0.9s) |
| **TTS** | Edge TTS | Microsoft neural voice synthesis |
| **Embeddings** | BAAI/bge-small-en-v1.5 | Local 384-dim document embeddings |
| **Vector DB** | ChromaDB | Session-isolated document search |
| **Reranker** | ms-marco-MiniLM-L-6-v2 | Cross-encoder result reranking |
| **Memory** | Redis | Sliding window of last 20 messages |
| **Database** | SQLite + aiosqlite | Persistent session/message storage |
| **Frontend** | Vanilla HTML/CSS/JS | Dark-themed chat UI |
| **Deploy** | Docker + Docker Compose | One-command deployment |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Docker Desktop (for Redis)
- Groq API key → [console.groq.com](https://console.groq.com)

### 1. Clone & Setup

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and set your Groq API key:

```env
GROQ_API_KEY=gsk_your_groq_key_here
GROQ_MODEL=llama-3.3-70b-versatile

REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=

DATABASE_URL=sqlite+aiosqlite:///./chat.db

MAX_REDIS_MESSAGES=20
TITLE_TRIGGER_COUNT=5
SUMMARY_TRIGGER_COUNT=20
LOG_LEVEL=INFO
```

### 3. Start Redis

```bash
docker run -d --name redis -p 6379:6379 redis
```

> Already ran this before? Just do `docker start redis`

### 4. Run the Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open the App

```
http://localhost:8000
```

API documentation available at:

```
http://localhost:8000/docs
```

---

## 🐳 Docker Deployment

Deploy everything (FastAPI + Redis) in one command:

```bash
# Copy and fill your .env
cp .env.example .env

# Build and start all services
docker-compose up --build

# Run in background
docker-compose up -d --build
```

Stop everything:

```bash
docker-compose down
```

---

## 📡 API Reference

### Sessions

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/sessions` | Create new session (body: `{"title": "optional"}`) |
| `GET` | `/api/v1/sessions` | List all sessions |
| `GET` | `/api/v1/sessions/{id}` | Get session with full message history |
| `PATCH` | `/api/v1/sessions/{id}` | Rename session |
| `DELETE` | `/api/v1/sessions/{id}` | Delete session + Redis memory |

### Chat

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/chat` | Send message, get AI response |
| `WS` | `/ws/chat` | Real-time streaming (text + voice) |

**POST /api/v1/chat**
```json
// Request
{ "session_id": "uuid", "message": "Hello!" }

// Response
{ "response": "Hi! How can I help?", "session_id": "uuid" }
```

### Documents (RAG)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/documents` | Upload PDF/DOCX/TXT (multipart form) |
| `POST` | `/api/v1/documents/query` | Ask question against uploaded docs |
| `GET` | `/api/v1/documents/{session_id}` | List session documents |

**POST /api/v1/documents** (form-data)
```
session_id = "your-session-uuid"
file       = your_document.pdf
```

**Response:**
```json
{ "document_id": "uuid", "filename": "doc.pdf", "status": "processed" }
```

### Voice

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/voice` | Upload audio → AI text + audio response |
| `GET` | `/api/v1/voice/audio/{file}` | Serve TTS audio file |
| `GET` | `/api/v1/voice/voices` | List available TTS voices |

**POST /api/v1/voice** (form-data)
```
session_id = "your-session-uuid"
file       = recording.webm
voice      = aria  (aria | jenny | guy | ana | tony)
```

**Response:**
```json
{
  "text": "transcribed user speech",
  "response": "AI response text",
  "audio_url": "/api/v1/voice/audio/tts_abc123.mp3",
  "session_id": "uuid",
  "latency": { "stt": 0.9, "llm": 2.3, "tts": 9.1, "total": 12.3 }
}
```

### WebSocket Protocol

Connect to `ws://localhost:8000/ws/chat`

**Send text message:**
```json
{ "type": "text", "session_id": "uuid", "message": "Hello!" }
```

**Send voice (2 steps):**
```json
// Step 1: announce
{ "type": "voice", "session_id": "uuid", "voice": "aria" }

// Step 2: after receiving {"type": "ready_for_audio"}, send binary audio bytes
```

**Receive events:**
```json
{ "type": "thinking" }
{ "type": "stream_start" }
{ "type": "token", "token": "Hello" }
{ "type": "stream_end", "response": "Hello! How can I help?" }
{ "type": "stt_result", "text": "transcribed text" }
{ "type": "tts_end" }
{ "type": "error", "message": "error description" }
// Binary frames = audio chunks (for voice mode)
```

### Health

```
GET /health
→ { "status": "ok", "redis": "connected" }
```

---

## 🗄️ Database Schema

```sql
-- Chat sessions
CREATE TABLE sessions (
    id         VARCHAR(36) PRIMARY KEY,
    title      VARCHAR(255),
    summary    TEXT,
    created_at DATETIME NOT NULL
);

-- All messages
CREATE TABLE messages (
    id         VARCHAR(36) PRIMARY KEY,
    session_id VARCHAR(36) REFERENCES sessions(id) ON DELETE CASCADE,
    role       VARCHAR(20) NOT NULL,  -- 'user' | 'assistant'
    content    TEXT NOT NULL,
    created_at DATETIME NOT NULL
);

-- Uploaded documents
CREATE TABLE documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  VARCHAR(36) REFERENCES sessions(id) ON DELETE CASCADE,
    filename    VARCHAR(255) NOT NULL,
    filepath    TEXT NOT NULL,
    uploaded_at DATETIME NOT NULL
);
```

---

## 🧩 LangGraph Agent Flow

```
START
  │
  ▼
input_node      → logs and validates message
  │
  ▼
memory_node     → loads last 20 msgs from Redis, builds LLM prompt
  │
  ▼
intent_node     → classifies: CHAT | TOOL | RAG
  │
  ├─── CHAT ──► gpt_node      → Groq LLaMA streaming response
  ├─── TOOL ──► tool_node     → external API calls
  └─── RAG  ──► rag_node      → ChromaDB retrieval + reranking + Groq
                    │
                    ▼
              summary_node    → auto-title (msg 5), auto-summary (every 20)
                    │
                    ▼
              output_node     → return final AgentState
                    │
                    ▼
                   END
```

**Intent classification examples:**

| Message | Intent |
|---------|--------|
| "What is Python?" | CHAT |
| "Weather in Jaipur" | TOOL |
| "explain this pdf" | RAG |
| "summarize the document" | RAG |
| "what does the report say?" | RAG |

---

## 🎤 Voice Capabilities

**Available TTS voices:**

| Key | Voice | Style |
|-----|-------|-------|
| `aria` | en-US-AriaNeural | Natural, conversational |
| `jenny` | en-US-JennyNeural | Friendly, warm |
| `guy` | en-US-GuyNeural | Professional, male |
| `ana` | en-US-AnaNeural | Bright, energetic |
| `tony` | en-US-TonyNeural | Confident, male |

**Supported audio input formats:** WAV, MP3, M4A, OGG, WebM, FLAC

**Typical latency:**
- STT (Groq Whisper): ~0.9s
- LLM (Groq LLaMA): ~2-3s
- TTS (Edge TTS): ~9s for long responses

---

## 🔧 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Get from console.groq.com |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq LLM model |
| `REDIS_HOST` | `localhost` | Redis hostname |
| `REDIS_PORT` | `6379` | Redis port |
| `REDIS_PASSWORD` | *(empty)* | Redis password (blank = no auth) |
| `DATABASE_URL` | `sqlite+aiosqlite:///./chat.db` | SQLite URL |
| `MAX_REDIS_MESSAGES` | `20` | Sliding window size |
| `TITLE_TRIGGER_COUNT` | `5` | Messages before auto-title |
| `SUMMARY_TRIGGER_COUNT` | `20` | Messages between auto-summaries |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 🔄 Every Time You Start

```bash
# 1. Start Redis
docker start redis

# 2. Navigate to project
cd path/to/backend

# 3. Activate venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 4. Start server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 5. Open browser
# http://localhost:8000
```

---

## 🐛 Common Issues & Fixes

**`database is locked`**
> SQLite write conflict. Fixed by using short-lived `AsyncSessionLocal()` sessions per request instead of one long-running session.

**`No module named 'sentence_transformers'`**
```bash
pip install sentence-transformers chromadb pypdf docx2txt langchain-community
```

**`ModuleNotFoundError: langchain.text_splitter`**
```bash
pip install langchain-text-splitters
```

**`Redis connection refused`**
```bash
docker start redis
# or
docker run -d --name redis -p 6379:6379 redis
```

**`insufficient_quota` (OpenAI error)**
> You're still using an OpenAI key. This project uses Groq. Get a free key at [console.groq.com](https://console.groq.com)

**`pydantic-core` build failure**
> You're using Python 3.14. Use Python 3.12 instead — it has pre-built wheels.

**RAG not working (LLM says "I can't see your PDF")**
> The intent classifier routed to CHAT. Fix: use phrases like "explain this pdf", "summarize the document", or "what does the uploaded file say?" to trigger RAG routing.

---

## 📈 Future Improvements

- [ ] PostgreSQL + asyncpg for production concurrency
- [ ] pgvector to unify SQL and vector storage
- [ ] JWT authentication with refresh tokens
- [ ] Sentence-level TTS streaming for lower voice latency
- [ ] Semantic chunking for better RAG quality
- [ ] LangSmith tracing for agent observability
- [ ] Rate limiting and API key management
- [ ] Multi-language voice support
- [ ] Tool integrations (weather, search, calculator)

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

<div align="center">

Built with ❤️ using FastAPI · LangGraph · Groq · ChromaDB · Redis

</div>
