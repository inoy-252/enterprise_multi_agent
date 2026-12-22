# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Hiring engineers and recruiters** evaluating Yasir Ahmad Lone's AI engineering portfolio through a live AWS-hosted URL: their job is to test multi-agent policy/travel queries, observe semantic cache speedups, and inspect clean API-backed output.
- **Internal corporate employees (simulated persona)** checking travel rules (`SEC-401`, `SEC-402`, `SEC-403`, `FIN-501`), destination weather, and trip budget calculations.

## Product Purpose

Enterprise Multi-Agent Concierge provides a fast, clear web interface over the FastAPI `enterprise_multi_agent` backend so users can interact with a LangGraph Supervisor-Worker system without using Swagger (`/docs`) or `curl`, while surfacing real-time Qdrant semantic cache telemetry.

## Positioning

Combines a calm, focused conversational interface with transparent AI-systems telemetry: live semantic cache hit/miss badges, cosine similarity scores, matched source queries, and per-session speedup comparisons computed directly against live agent runs.

## Operating Context

- Served directly by FastAPI at `GET /` on port `8000` inside a single Docker container on an AWS EC2 `t3.micro` (1 GiB RAM + 2 GiB swap).
- Used on both desktop browsers and mobile phones when recruiters open shared portfolio links.
- API endpoints consumed on the same origin: `GET /health`, `GET /cache/stats`, and `POST /chat`.

## Capabilities and Constraints

- Single self-contained `static/index.html` (vanilla HTML/CSS/JS, zero build tools, minimal runtime footprint).
- Must work cleanly over plain `http://` (no reliance on `crypto.randomUUID()` without fallback).
- Safe Markdown rendering via pinned CDN `marked` and `DOMPurify` with plain-text fallback.
- Must preserve the title string `"Enterprise Multi-Agent Concierge"` (verified by `tests/test_multi_agent.py`).
- No live flight-booking tool exists; budget math requires explicit `daily_allowance`, `days`, and `flight_cost`.
- Cache reads and writes apply to Turn-1 queries only, with `policy_code` metadata filtering at threshold `0.90`.

## Evidence on Hand

- Corporate policy documents in `policy_knowledge_base.py` (synced to AWS S3 bucket `yasir-enterprise-policies-252`): `SEC-401` (Meals & Per-Diem), `SEC-402` (Flight Class), `SEC-403` (Lodging Caps), `FIN-501` (Expenditure Approval Thresholds).
- Verified live cache performance: `0.56s` cache hit (`98.2% match`) vs `24s–35s` local live runs (`9.67s` on EC2).
- Offline test suite: `23 passed` via `pytest tests -v`.

## Product Principles

1. Conversation first: keep the chat workspace calm, spacious, and unobstructed; tuck engineering telemetry into a persistent sidebar instead of competing hero cards.
2. Transparent AI systems proof: show cache hits vs live runs, exact latency, similarity, and matched query quietly beneath each answer.
3. Instant feedback on slow multi-agent runs: live elapsed timer and clear status progression so 10–30s runs feel responsive and intentional.
4. Honest boundaries: never fabricate flight bookings or missing trip numbers; surface errors clearly with one-click retry.

## Accessibility & Inclusion

- High-contrast text (`>= 4.5:1`), visible keyboard focus outlines, semantic landmarks, `aria-live="polite"` transcript updates, keyboard shortcuts (`Enter` send / `Shift+Enter` newline), and responsive mobile sidebar drawer.
