"""
LangGraph workflow with intent classification and RAG node.

Nodes:
  input_node → memory_node → intent_node
                                ├── CHAT  → gpt_node
                                ├── TOOL  → tool_node
                                └── RAG   → rag_node
                                        ↓
                              summary_node → output_node
"""
from __future__ import annotations
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

from llm.groq_client import chat_completion, generate_title, generate_summary
from memory.redis_memory import get_messages, push_message
from utils.logger import get_logger

logger = get_logger(__name__)


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    session_id: str
    user_message: str
    history: list[dict]
    messages_for_llm: list[dict]
    intent: str                  # CHAT | TOOL | RAG
    response: str
    message_count: int
    new_title: str | None
    new_summary: str | None
    title_trigger: int
    summary_trigger: int
    rag_sources: list[dict]


# ── Node: input ───────────────────────────────────────────────────────────────

async def input_node(state: AgentState) -> AgentState:
    logger.info(
        "input_node | session=%s | msg=%.60s",
        state["session_id"], state["user_message"],
    )
    return state


# ── Node: memory ─────────────────────────────────────────────────────────────

async def memory_node(state: AgentState) -> AgentState:
    history = await get_messages(state["session_id"])
    messages_for_llm = [
        {"role": "system", "content": (
            "You are a helpful, concise AI assistant. "
            "Respond naturally and helpfully."
        )},
        *history,
        {"role": "user", "content": state["user_message"]},
    ]
    logger.debug("memory_node | history=%d msgs", len(history))
    return {**state, "history": history, "messages_for_llm": messages_for_llm}


# ── Node: intent ─────────────────────────────────────────────────────────────

async def intent_node(state: AgentState) -> AgentState:
    classify_prompt = [
        {
            "role": "system",
            "content": (
                "You are an intent classifier. Classify the user message into exactly one of: CHAT, TOOL, RAG.\n\n"
                "Rules:\n"
                "- RAG: ALWAYS choose RAG if the session has uploaded documents AND the user asks about:\n"
                "  * the document, pdf, file, resume, report, policy, contract\n"
                "  * 'explain this', 'summarize this', 'what does it say', 'tell me about'\n"
                "  * any question that could be answered from an uploaded document\n"
                "  * words like: explain, summarize, describe, what is in, read, analyze, review\n"
                "- TOOL: message asks for real-time data like weather, time, news, stock prices.\n"
                "- CHAT: general knowledge questions with NO reference to any file or document.\n\n"
                "IMPORTANT: When in doubt between CHAT and RAG, always choose RAG.\n\n"
                "Examples:\n"
                "  'What is Python?' → CHAT\n"
                "  'Weather in Jaipur' → TOOL\n"
                "  'explain this pdf' → RAG\n"
                "  'explain this' → RAG\n"
                "  'summarize this' → RAG\n"
                "  'what does it say' → RAG\n"
                "  'tell me about the document' → RAG\n"
                "  'what is in the file' → RAG\n"
                "  'read this for me' → RAG\n"
                "  'What does the uploaded policy say?' → RAG\n"
                "  'Summarize section 4 from my PDF' → RAG\n"
                "  'What did the report say about revenue?' → RAG\n\n"
                "Respond with ONLY one word: CHAT, TOOL, or RAG."
            ),
        },
        {"role": "user", "content": state["user_message"]},
    ]

    raw = await chat_completion(messages=classify_prompt, temperature=0.0, max_tokens=10)
    intent = raw.strip().upper()

    # Extract just the word if LLM adds extra text
    for word in ["RAG", "TOOL", "CHAT"]:
        if word in intent:
            intent = word
            break
    else:
        intent = "CHAT"

    logger.info("intent_node | session=%s | intent=%s", state["session_id"], intent)
    return {**state, "intent": intent}


# ── Node: GPT (general chat) ──────────────────────────────────────────────────

async def gpt_node(state: AgentState) -> AgentState:
    response = await chat_completion(messages=state["messages_for_llm"])
    await push_message(state["session_id"], "user", state["user_message"])
    await push_message(state["session_id"], "assistant", response)
    logger.info("gpt_node | session=%s | reply=%.60s", state["session_id"], response)
    return {**state, "response": response, "rag_sources": []}


# ── Node: tool (placeholder — extend with real tools) ─────────────────────────

async def tool_node(state: AgentState) -> AgentState:
    # Placeholder: add real tool calls here (weather API, search, etc.)
    response = (
        f"Tool execution for: '{state['user_message']}' — "
        "connect real APIs here (weather, search, etc.)"
    )
    await push_message(state["session_id"], "user", state["user_message"])
    await push_message(state["session_id"], "assistant", response)
    logger.info("tool_node | session=%s", state["session_id"])
    return {**state, "response": response, "rag_sources": []}


# ── Node: RAG ─────────────────────────────────────────────────────────────────

async def rag_node(state: AgentState) -> AgentState:
    from services.rag_service import answer_with_rag

    result = await answer_with_rag(
        session_id=state["session_id"],
        question=state["user_message"],
    )
    response = result["answer"]
    sources = result.get("sources", [])

    await push_message(state["session_id"], "user", state["user_message"])
    await push_message(state["session_id"], "assistant", response)
    logger.info(
        "rag_node | session=%s | sources=%d | reply=%.60s",
        state["session_id"], len(sources), response,
    )
    return {**state, "response": response, "rag_sources": sources}


# ── Node: summary ─────────────────────────────────────────────────────────────

async def summary_node(state: AgentState) -> AgentState:
    new_title: str | None = None
    new_summary: str | None = None
    count = state["message_count"]

    if count == state["title_trigger"]:
        snippet = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in state["messages_for_llm"][1:]
        )
        new_title = await generate_title(snippet)
        logger.info("summary_node | title: %s", new_title)

    if count > 0 and count % state["summary_trigger"] == 0:
        conversation_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in state["messages_for_llm"][1:]
        )
        new_summary = await generate_summary(conversation_text)
        logger.info("summary_node | summary generated")

    return {**state, "new_title": new_title, "new_summary": new_summary}


# ── Node: output ──────────────────────────────────────────────────────────────

async def output_node(state: AgentState) -> AgentState:
    logger.info("output_node | session=%s | done", state["session_id"])
    return state


# ── Intent router ─────────────────────────────────────────────────────────────

def route_by_intent(state: AgentState) -> Literal["gpt_node", "tool_node", "rag_node"]:
    intent = state.get("intent", "CHAT")
    if intent == "RAG":
        return "rag_node"
    if intent == "TOOL":
        return "tool_node"
    return "gpt_node"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("input_node",   input_node)
    builder.add_node("memory_node",  memory_node)
    builder.add_node("intent_node",  intent_node)
    builder.add_node("gpt_node",     gpt_node)
    builder.add_node("tool_node",    tool_node)
    builder.add_node("rag_node",     rag_node)
    builder.add_node("summary_node", summary_node)
    builder.add_node("output_node",  output_node)

    builder.set_entry_point("input_node")
    builder.add_edge("input_node",  "memory_node")
    builder.add_edge("memory_node", "intent_node")

    # Conditional branching based on intent
    builder.add_conditional_edges(
        "intent_node",
        route_by_intent,
        {
            "gpt_node":  "gpt_node",
            "tool_node": "tool_node",
            "rag_node":  "rag_node",
        },
    )

    builder.add_edge("gpt_node",     "summary_node")
    builder.add_edge("tool_node",    "summary_node")
    builder.add_edge("rag_node",     "summary_node")
    builder.add_edge("summary_node", "output_node")
    builder.add_edge("output_node",  END)

    return builder.compile()


_graph = build_graph()


async def run_agent(
    session_id: str,
    user_message: str,
    message_count: int,
    title_trigger: int,
    summary_trigger: int,
) -> AgentState:
    initial_state: AgentState = {
        "session_id": session_id,
        "user_message": user_message,
        "history": [],
        "messages_for_llm": [],
        "intent": "CHAT",
        "response": "",
        "message_count": message_count,
        "new_title": None,
        "new_summary": None,
        "title_trigger": title_trigger,
        "summary_trigger": summary_trigger,
        "rag_sources": [],
    }
    return await _graph.ainvoke(initial_state)