# Enterprise Multi-Agent Collaboration Engine

[![CI Pipeline](https://github.com/inoy-252/enterprise_multi_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/inoy-252/enterprise_multi_agent/actions/workflows/ci.yml)

A multi-agent orchestration system built with LangGraph, implementing the Supervisor-Worker pattern, deterministic intent pre-routing, Qdrant dual-vector hybrid policy RAG, Qdrant semantic caching with metadata filtering, AWS S3 policy loading, a zero-build FastAPI web chat UI, Langfuse distributed tracing, and durable multi-turn state persistence with SQLite (`SqliteSaver`).

---

## 1. Architectural Overview

Monolithic single-agent systems degrade as tool definitions and domain responsibilities scale. Large toolsets cause prompt dilution, tool selection collisions, and persona inconsistency.

This repository replaces monolithic execution with a decoupled **Supervisor-Worker Pattern** hardened for real failure modes:
- **Deterministic Pre-Router (`intent.py`):** Pure stdlib regex classifier runs before any LLM call to catch greetings, feedback/complaints, obvious off-topic requests, and `"mixed"` work + off-topic prompts without hitting the synthesizer or polluting the cache.
- **Supervisor (`multi_agent_supervisor.py`):** Plans required workers in a single structured-output call (`RoutePlan`), steps through `pending_workers` in pure Python, upgrades `"in_scope"` to `"mixed"` when the router LLM detects off-topic additions, and skips the synthesizer for non-work or mixed turns.
- **Specialist Workers (PoLP):**
  - `travel_worker`: `get_current_weather`
  - `policy_worker`: direct `search_company_policy.invoke(...)` call into `QdrantHybridEngine` (avoids 2 extra ReAct LLM calls per lookup)
  - `finance_worker`: `calculate_trip_budget` with strict missing-input validation (`has_number()` ignores policy codes like `SEC-401`)
- **Synthesizer (Fan-In Aggregator):** Consolidates pure `in_scope` worker outputs into a grounded executive briefing with booking-boundary and strict-scope rules.
- **State Checkpointing:** Backed by `SqliteSaver` (`multi_agent_memory.db`), partitioned by `thread_id` for persistent multi-turn conversations.

---

## 2. System Topology

```
                        [User Query]
                             |
                             v
                  +----------------------+
                  |   classify_fast()    |  (intent.py — 0 LLM calls)
                  +----------+-----------+
                             |
         +-------------------+-------------------+
         |                   |                   |
         v                   v                   v
  [Fixed Reply]      [Cache Lookup]      [Unsure / Mixed]
 (greeting, feedback, (Turn 1, pure     (skip cache read/write)
  off-topic -> END)    in_scope, 0.90)           |
                             |                   |
                      (miss) +-------------------+
                                       |
                                       v
                            +--------------------+
                            |     SUPERVISOR     |<-------------+
                            | (RoutePlan + Guard)|              |
                            +---------+----------+              |
                                      |                         |
                     +----------------+----------------+        |
                     |                |                |        |
                     v                v                v        |
            +----------------+ +----------------+ +----------------+
            |  travel_worker | |  policy_worker | | finance_worker |
            | (Weather/Dest) | | (Direct Qdrant)| | (Guarded Math) |
            +--------+-------+ +--------+-------+ +--------+-------+
                     |                  |                  |
                     +------------------+------------------+
                                        |
                               [Back to Supervisor]
                                  |            |
                        (mixed)   v            v   (in_scope)
                      [Worker + Refusal]  [SYNTHESIZER]
                                  |            |
                                  +-----+------+
                                        |
                                        v
                                      [END]
```

---

## 3. Core Engineering Features

### Deterministic Pre-Routing & Scope Hardening (`intent.py`, `multi_agent_supervisor.py`)
- Separates strong policy signals (`SEC-401`, `FIN-501`, `allowance`, `per-diem`, `hotel cap`) from the bare word `policy`, preventing conversational complaints from falsely triggering policy retrieval.
- `has_number()` strips policy codes before checking digits so `SEC-401` is never mistaken for a budget input.
- `RoutePlan.intent` includes `"mixed"` so queries combining work + off-topic phrasing (e.g., weather plus cooking instructions) return worker output plus a fixed refusal without entering the synthesizer.
- `calculate_trip_budget` refuses `None` or non-positive parameters with `MISSING_INPUTS` instead of inventing trip duration or flight costs.

### Qdrant Semantic Cache & Exact Policy RAG (`qdrant_manager.py`, `policy_knowledge_base.py`, `hybrid_search_engine.py`)
- **Semantic Cache (`enterprise_cache`, threshold `0.90`):** Uses 768-D Gemini embeddings (`gemini-embedding-001`) with `policy_code` metadata filtering (`extract_policy_metadata`) to prevent cross-policy collisions (e.g., `SEC-403` matching `SEC-401`).
- **Cache Privacy & Hygiene:** Only Turn-1 pure `in_scope` policy lookups (`workers_ran == {"policy_worker"}`) are cached; `sanitize_for_cache()` strips conversational greetings and `To:` header lines before storage.
- **Hybrid Policy Retrieval (`enterprise_policy_kb`):** Stored separately from the cache collection to avoid Qdrant local lock collisions. Combines dense HNSW vectors and sparse BM25 vectors via Reciprocal Rank Fusion (RRF), and applies exact `policy_code` filtering (`limit=1` per code) when specific codes are requested.

### Cloud Policy Storage (`s3_storage.py`)
- Loads corporate policies from AWS S3 (`S3_POLICY_BUCKET`, `S3_POLICY_KEY`) via `boto3` when credentials are configured, with automatic fallback to local policy defaults for offline development and CI.

### FastAPI Microservice & Web Chat UI (`api.py`, `static/index.html`)
- `GET /`: Serves a zero-build single-file chat UI featuring Obsidian/Violet-Cyan styling, XSS-safe Markdown rendering (`marked` + `DOMPurify`), live `/health` and `/cache/stats` telemetry, custom user-chosen Session IDs, browser `localStorage` session history, and responsive mobile drawer navigation.
- `POST /chat`: Runs `classify_fast`, checks semantic cache on eligible Turn-1 queries, hydrates SQLite state on cache hits, executes LangGraph on misses, and captures direct supervisor or synthesizer responses.
- `GET /cache/stats`: Returns Qdrant collection status, total points, vector size, and similarity threshold.
- `GET /health`: Healthcheck endpoint for container orchestration.

### Distributed Observability (`tracer.py`)
- Integrates Langfuse `CallbackHandler` tracing across supervisor routing, worker calls, latency, tokens, and cost, automatically degrading to a no-op when credentials are absent so offline tests and CI never fail.

---

## 4. Repository Structure

```
enterprise_multi_agent/
├── api.py                      # FastAPI microservice serving API routes and static/index.html
├── intent.py                   # Pure-stdlib deterministic pre-router and number guard
├── multi_agent_supervisor.py   # LangGraph supervisor, workers, guards, synthesizer, SqliteSaver
├── policy_knowledge_base.py    # Policy corpus loader (S3/local) and exact-code hybrid RAG lookup
├── hybrid_search_engine.py     # Dual-vector Qdrant engine (768-D Gemini dense + BM25 sparse + RRF)
├── qdrant_manager.py           # Qdrant semantic cache with metadata filtering
├── s3_storage.py               # AWS S3 client and JSON upload/read/list helpers (boto3)
├── tracer.py                   # Langfuse callback integration with offline fallback
├── semantic_cache.py           # Legacy SQLite semantic cache module
├── ui.py                       # Alternative Streamlit dashboard
├── static/
│   └── index.html              # Single-file web chat UI (custom sessions + live telemetry)
├── tests/
│   ├── test_intent.py          # 16 parametrized offline tests for intent.py
│   ├── test_multi_agent.py     # 18 tests for API, cache sanitization, policy filtering, budget guard
│   ├── test_s3_storage.py      # 4 mocked unit tests for AWS S3 helpers
│   └── test_tracer.py          # 3 mocked unit tests for Langfuse fallback behavior
├── .github/workflows/ci.yml    # GitHub Actions CI matrix (Python 3.10 & 3.11)
├── Dockerfile                  # Production container image
├── docker-compose.yml          # Container orchestration with persistent volume mounts
├── .env.example                # Environment variable template
└── requirements.txt            # Pinned Python dependencies
```

---

## 5. Quickstart

### Prerequisites
- Python 3.10+ or Docker
- Google Gemini API Key (`GEMINI_API_KEY`)
- Optional: `LANGFUSE_*` and `AWS_*` / `S3_POLICY_BUCKET` variables (see `.env.example`)

### Option A: Running with Docker (Recommended)

```bash
git clone https://github.com/inoy-252/enterprise_multi_agent.git
cd enterprise_multi_agent
cp .env.example .env
# Add GEMINI_API_KEY to .env
docker compose up -d --build
```

The web UI is available at `http://localhost:8000` and interactive API docs at `http://localhost:8000/docs`.

### Option B: Running Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

Run the automated offline test suite (stop `uvicorn` first if using local Qdrant storage):

```bash
pytest tests -v
```

*(41 hermetic offline tests across routing, API validation, cache sanitization, exact policy-code RAG filtering, budget guards, S3 helpers, and Langfuse fallback.)*

---

## 6. Verified Benchmarks

- **AWS EC2 (`t3.micro`, Docker Compose) Live Test:** `SEC-401` cache hit in `0.55s` (`100.0%` match) vs. `3.29s` live run.
- **Local Web UI Live Tests:** `SEC-401` cache hits in `0.56s–0.73s` (`98.2%` match, `~39–42x` faster than live multi-agent runs); single-shot `RoutePlan` reduced Tokyo weather latency from `34.25s` to `14.09s`.
- **Langfuse Telemetry:** `58` traced observations (`p50: 4.30s` generation / `8.41s` root trace, `21.45K` tokens, `$0.00851` cost).
- **Automated Tests:** `41` passing `pytest` checks offline with zero external API calls.
