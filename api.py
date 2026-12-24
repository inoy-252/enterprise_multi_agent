import re
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, field_validator

from intent import classify_fast
from multi_agent_supervisor import (
    WORKERS,
    EnterpriseState,
    HumanMessage,
    get_clean_text,
    graph,
    is_new_thread,
)
from qdrant_manager import QdrantSemanticCache
from tracer import get_langfuse_callback


def sanitize_for_cache(text: str) -> str:
    """Strips conversational greetings and 'To:' header lines so cached briefings are neutral."""
    cleaned = re.sub(
        r"^\s*(Hello|Hi|Hey|Dear)\b[^\n]*\n+", "", text, flags=re.IGNORECASE
    )
    cleaned = re.sub(
        r"^\s*\**To:\**[^\n]*\n?", "", cleaned, flags=re.IGNORECASE | re.MULTILINE
    )
    return cleaned.strip()


def extract_policy_metadata(query: str) -> dict | None:
    """Extracts normalized corporate policy codes (e.g. sec-401) for Qdrant metadata filtering."""
    codes = re.findall(r"\b([a-z]{2,5}-\d{2,5})\b", query.lower())
    if not codes:
        return None
    return {"policy_code": ",".join(sorted(set(codes)))}


app = FastAPI(
    title="Enterprise Multi-Agent Collaboration API",
    description="Production-grade Supervisor-Worker orchestration with Semantic Caching and State Persistence",
    version="1.0.0",
)

cache = QdrantSemanticCache(collection_name="enterprise_cache", threshold=0.90)


class ChatRequest(BaseModel):
    message: str = Field(
        ..., description="The user query or prompt for the multi-agent system"
    )
    thread_id: str = Field(
        default="default-thread",
        description="Unique session thread ID for conversation memory",
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or blank whitespace.")
        return cleaned


class ChatResponse(BaseModel):
    response: str
    cached: bool
    similarity: float | None = None
    matched_query: str | None = None
    latency_seconds: float
    thread_id: str


BASE_DIR = Path(__file__).resolve().parent


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serves the single-file chat UI at the root URL."""
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health_check():
    """Healthcheck endpoint for container orchestration and monitoring."""
    return {"status": "healthy", "service": "enterprise-multi-agent"}


@app.get("/cache/stats")
def get_cache_stats():
    """Returns analytics on semantic cache entries, hits, and configuration."""
    return cache.get_stats()


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """
    Primary multi-agent conversation endpoint:
    1. Checks semantic cache for first-turn intent match (instant return).
    2. Rehydrates conversation state into SQLite on cache hit.
    3. If cache miss, executes LangGraph multi-agent orchestration.
    4. Caches factual responses for future requests.
    """

    start_time = time.time()
    session_config: RunnableConfig = {
        "configurable": {"thread_id": request.thread_id},
        "callbacks": get_langfuse_callback(),
    }
    first_turn = is_new_thread(session_config)
    route = classify_fast(request.message)
    policy_metadata = extract_policy_metadata(request.message)
    
    should_check_cache = first_turn and route.intent in (None, "in_scope")
    hit = (
        cache.lookup(request.message, filter_metadata=policy_metadata)
        if should_check_cache
        else None
    )

    if hit and first_turn:
        latency = round(time.time() - start_time, 4)
        score = hit.get("score", hit.get("similarity", 0))

        graph.update_state(
            session_config,
            {
                "messages": [
                    HumanMessage(content=request.message),
                    AIMessage(content=hit["response"], name="executive_briefing"),
                ]
            },
            as_node="synthesizer",
        )
        return ChatResponse(
            response=hit["response"],
            cached=True,
            similarity=score,
            matched_query=hit.get("query"),
            latency_seconds=latency,
            thread_id=request.thread_id,
        )

    turn_state: EnterpriseState = {
        "messages": [HumanMessage(content=request.message)],
        "next": "",
        "trip_profile": {},
        "pending_workers": [],
        "intent": "",
    }
    final_briefing = ""
    workers_ran = set()
    state_intent = route.intent or ""
    try:
        for step_chunk in graph.stream(
            turn_state, config=session_config, stream_mode="updates"
        ):
            for node_name in step_chunk.keys():
                if node_name in WORKERS:
                    workers_ran.add(node_name)
            if "supervisor" in step_chunk:
                sup_update = step_chunk["supervisor"]
                if sup_update.get("intent"):
                    state_intent = sup_update["intent"]
                if sup_update.get("messages"):
                    last_msg = sup_update["messages"][-1]
                    final_briefing = get_clean_text(last_msg.content)
            if "synthesizer" in step_chunk:
                last_msg = step_chunk["synthesizer"]["messages"][-1]
                final_briefing = get_clean_text(last_msg.content)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Multi-Agent execution failed: {e}"
        )
    if not final_briefing:
        raise HTTPException(
            status_code=500,
            detail="Agent failed to generate a response.",
        )

    # Only cache Turn-1 pure corporate policy lookups (universal facts); sanitize personal headers
    if first_turn and workers_ran == {"policy_worker"} and state_intent == "in_scope":
        cache.store(
            request.message,
            sanitize_for_cache(final_briefing),
            metadata=policy_metadata,
        )

    latency = round(time.time() - start_time, 4)
    return ChatResponse(
        response=final_briefing,
        cached=False,
        similarity=None,
        matched_query=None,
        latency_seconds=latency,
        thread_id=request.thread_id,
    )


if __name__ == "__main__":
    import uvicorn

    print("\nStarting Enterprise Multi-Agent API server on http://0.0.0.0:8000...")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
