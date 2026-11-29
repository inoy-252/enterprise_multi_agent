# Enterprise Multi-Agent Collaboration Engine

[![CI Pipeline](https://github.com/inoy-252/enterprise_multi_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/inoy-252/enterprise_multi_agent/actions/workflows/ci.yml)

A production-grade multi-agent orchestration architecture built with LangGraph, implementing the Supervisor-Worker design pattern, domain-isolated tool execution, inter-agent causal dependency routing, fan-in executive synthesis, and durable multi-turn state persistence with SQLite.

---

## 1. Architectural Overview

Monolithic single-agent systems degrade as tool definitions and domain responsibilities scale. Large toolsets cause prompt dilution, tool selection collisions, and persona inconsistency. 

This repository replaces monolithic execution with a decoupled **Supervisor-Worker Pattern**:
- **Supervisor (Cognitive Orchestrator):** A pure router with zero direct tool access. It evaluates conversation state and delegates tasks using structured schema outputs.
- **Specialist Workers:** Domain-bounded agents operating under the Principle of Least Privilege (PoLP). Each worker possesses only the tools and persona required for its domain.
- **Synthesizer (Fan-In Aggregator):** Consolidates findings from all departments into a structured, fully grounded executive briefing once all requirements are satisfied.
- **State Checkpointing:** Backed by `SqliteSaver`, allowing conversational turns to persist across processes and enabling delta-processing on subsequent requests.

---

## 2. System Topology

```
                       [START]
                          |
                          v
                +--------------------+
                |     SUPERVISOR     |<-------------+
                | (Cognitive Router) |              |
                +---------+----------+              |
                          |                         |
               (Structured Routing)                 |
                          |                         |
         +----------------+----------------+        |
         |                |                |        |
         v                v                v        |
+----------------+ +----------------+ +----------------+
|  travel_worker | |  policy_worker | | finance_worker |
| (Weather/Dest) | | (Rules/Limits) | |  (Budget Math) |
+--------+-------+ +--------+-------+ +--------+-------+
         |                  |                  |
         +------------------+------------------+
                            |
                   (Tagged HumanMessage)
                            |
                            v
                   [Back to Supervisor]
                            |
                     (next == FINISH)
                            |
                            v
                 +--------------------+
                 |    SYNTHESIZER     |
                 | (Executive Report) |
                 +---------+----------+
                            |
                            v
                          [END]
```

---

## 3. Core Engineering Principles

### Domain-Isolated Toolsets (PoLP)
Tools are partitioned strictly across departments to prevent tool collisions and eliminate unauthorized execution:
- `travel_worker`: `get_current_weather`
- `policy_worker`: `search_company_policy` (with stop-word filtering and keyword scoring)
- `finance_worker`: `calculate_trip_budget`

### Scope Boundary Guardrails
Workers are configured with negative persona constraints forbidding them from answering questions outside their operational domain. This prevents unconstrained workers from hallucinating answers and prematurely terminating the supervisor loop.

### Inter-Agent Causal Dependencies
When a request contains cross-departmental dependencies (e.g., calculating a trip budget based on internal per-diem limits rather than user-provided figures):
1. The Supervisor identifies the dependency and routes to `policy_worker` first.
2. `policy_worker` queries company runbooks and establishes the allowance rate.
3. `finance_worker` inspects the conversation state, extracts the policy figure, and parameterizes its calculation tool.

### Fan-In Executive Synthesis
Rather than terminating immediately when workers finish, the graph routes `FINISH` to `synthesizer_node`. This node aggregates all specialist outputs into a cohesive executive report with standardized sections:
- Executive Summary
- Destination Logistics
- Compliance and Policy Verification
- Audited Financial Breakdown
- Actionable Next Steps

### Multi-Turn Delta Processing (`SqliteSaver`)
State transitions are checkpointer-backed in SQLite and partitioned by `thread_id`. On subsequent turns (e.g., modifying trip length from 4 to 7 days), the Supervisor checks state memory, skips already-verified logistics and policy lookups, and delegates exclusively to `finance_worker` for delta recalculation.

### Semantic Caching Layer (`semantic_cache.py`)
To eliminate redundant multi-agent pipeline executions on semantically equivalent queries, the system integrates an embedding-based semantic cache:
- Computes dense vector embeddings using Google Gemini (`gemini-embedding-001`).
- Stores historical queries, serialized vector embeddings, and executive briefings in SQLite.
- Evaluates Cosine Similarity across historical vectors against a strict confidence threshold (default: 0.90).
- Semantically rephrased requests bypass the multi-agent graph entirely, serving sub-10ms responses at zero marginal LLM token cost.

### Production HTTP Microservice (`api.py`)
The system exposes a production-ready asynchronous web service via FastAPI:
- `POST /chat`: Evaluates semantic cache; if miss, invokes multi-agent graph and caches final executive synthesis.
- `GET /cache/stats`: Returns real-time cache analytics (total entries, hits, and similarity threshold).
- `GET /health`: Healthcheck endpoint for container orchestrators and load balancers.

### Distributed Observability & Tracing (`tracer.py`)
Every multi-agent execution turn, supervisor routing decision, worker tool call, and token payload is recorded via Langfuse:
- **Waterfall Execution Timeline:** Visual inspection of latency bottlenecks across supervisor, workers, and tool executions.
- **Token & Cost Accounting:** Automatic per-turn cost calculations and prompt token usage.
- **Hermetic Fallback:** Decoupled `tracer.py` module automatically degrades to a no-op when credentials are absent, ensuring offline tests and CI/CD pipelines never crash.

---

## 4. Repository Structure

```
enterprise_multi_agent/
├── multi_agent_supervisor.py   # Multi-agent state machine, supervisor router, and synthesizer
├── semantic_cache.py           # Embedding-based semantic caching layer with SQLite persistence
├── api.py                      # FastAPI microservice serving the multi-agent pipeline
├── ui.py                       # Interactive Streamlit dashboard with live telemetry & chat
├── Dockerfile                  # Production container definition
├── docker-compose.yml          # Container orchestration with persistent volume mounts
├── .dockerignore               # Docker build hygiene
├── requirements.txt            # Pinned dependencies
├── .gitignore                  # Git hygiene and secret protection
└── README.md                   # System documentation
```

---

## 5. Quickstart

### Prerequisites
- Python 3.10+ or Docker
- Google Gemini API Key

### Option A: Running with Docker (Recommended)

1. Clone the repository:
```bash
git clone https://github.com/inoy-252/enterprise_multi_agent.git
cd enterprise_multi_agent
```

2. Configure environment variables:
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

3. Build and run the container:
```bash
docker compose up --build
```

The service will be live at `http://localhost:8000`. Interactive documentation is available at `http://localhost:8000/docs`.

### Option B: Running Locally

1. Create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the API microservice:
```bash
python api.py
```

4. Execute the automated test suite:
```bash
pytest -v
```
*(Runs 9 unit and integration tests verifying FastAPI schemas, sanitization, healthchecks, and knowledge base structures offline with zero external API calls).*

5. Or launch the interactive Streamlit dashboard:
```bash
streamlit run ui.py
```

Or execute the CLI multi-turn persistence test:
```bash
python multi_agent_supervisor.py
```

---

## 6. Execution Verification

The orchestration test validates two consecutive turns under `thread_id="exec-trip-tokyo-101"`:

- **Turn 1 (Initial Multi-Department Planning):**
  - Input: Plan 4-day Tokyo trip ($1,200 flights, company per-diem rate).
  - Sequence: `travel_worker` (16°C clear) -> `policy_worker` (SEC-401: $100/day) -> `finance_worker` ($1,600.00 total) -> `synthesizer` (Executive Briefing).
- **Turn 2 (Incremental Modification):**
  - Input: Extend stay from 4 days to 7 days.
  - Sequence: Supervisor recognizes unchanged weather/policy context, skips redundant workers, routes directly to `finance_worker` (7 days @ $100 = $1,900.00 total) -> `synthesizer` (Updated Briefing).
