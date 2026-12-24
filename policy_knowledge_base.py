"""
Enterprise Policy Knowledge Base
Bridges QdrantHybridEngine into the Multi-Agent Swarm for Dual-Vector Policy Retrieval.
"""
import os
import re

from hybrid_search_engine import QdrantHybridEngine
from s3_storage import read_json_from_s3

CORPORATE_POLICY_DOCUMENTS = [
    {
        "id": 1,
        "title": "Policy Rule SEC-401: Meals and Daily Per-Diem Allowances",
        "content": (
            "Tokyo business travel maximum per-diem allowance is capped at $100 USD/day. "
            "London and New York destinations cap at $120 USD/day. All other global destinations "
            "cap at $75 USD/day for meals and incidental expenses."
        ),
        "metadata": {"department": "compliance", "policy_code": "sec-401"},
    },
    {
        "id": 2,
        "title": "Policy Rule SEC-402: Flight Class and Booking Governance",
        "content": (
            "Flights with total duration under 6 hours must be booked in standard Economy class. "
            "Flights exceeding 6 hours are eligible for Premium Economy. Business class tickets "
            "strictly require explicit Vice President (VP) written approval prior to booking."
        ),
        "metadata": {"department": "travel", "policy_code": "sec-402"},
    },
    {
        "id": 3,
        "title": "Policy Rule SEC-403: Lodging and Hotel Caps",
        "content": (
            "The corporate standard maximum hotel lodging allowance is $250 USD per night, "
            "inclusive of all local lodging taxes and booking fees. Luxury suites are prohibited."
        ),
        "metadata": {"department": "compliance", "policy_code": "sec-403"},
    },
    {
        "id": 4,
        "title": "Policy Rule FIN-501: Mandatory Expenditure Approval Thresholds",
        "content": (
            "Corporate General Financial Governance Rule: Any business trip itinerary whose "
            "projected grand total expenditure exceeds $2,500 USD strictly requires written "
            "financial approval and audit sign-off from the Department Finance Lead."
        ),
        "metadata": {"department": "finance", "policy_code": "fin-501"},
    },
]

_policy_engine: QdrantHybridEngine | None = None

def load_policy_documents() -> list[dict]:
    """Loads policies from AWS S3 when configured, falling back to local defaults."""
    bucket = os.getenv("S3_POLICY_BUCKET")
    key = os.getenv("S3_POLICY_KEY", "policies/corporate_policies.json")
    if bucket:
        s3_docs = read_json_from_s3(bucket, key)
        if isinstance(s3_docs, list) and s3_docs:
            return s3_docs
    return CORPORATE_POLICY_DOCUMENTS


def get_policy_engine() -> QdrantHybridEngine:
    """Singleton getter that initializes and auto-populates the policy collection."""
    global _policy_engine
    if _policy_engine is None:
        _policy_engine = QdrantHybridEngine(
            collection_name="enterprise_policy_kb",
            db_path="./qdrant_policy_storage",
            vector_size=768,
        )
        stats = _policy_engine.get_telemetry()
        if stats.get("total_points", 0) == 0:
            _policy_engine.index_batch(load_policy_documents())
    return _policy_engine


def search_policy_knowledge_base(query: str, limit: int = 2) -> str:
    """Executes native hybrid search over corporate policies and formats text for LLM workers."""
    engine = get_policy_engine()
    codes = list(dict.fromkeys(re.findall(r"\b[a-z]{2,5}-\d{2,5}\b", query.lower())))
    if codes:
        hits = []
        seen = set()
        for code in codes:
            code_hits = engine.hybrid_search(
                query=query,
                limit=1,
                filter_metadata={"policy_code": code},
            )
            for hit in code_hits:
                key = hit.get("id", hit.get("title"))
                if key not in seen:
                    seen.add(key)
                    hits.append(hit)
    else:
        hits = engine.hybrid_search(query=query, limit=limit)
    if not hits:
        return "No matching corporate policy found for this query."

    formatted_sections = []
    for hit in hits:
        title = hit.get("title", "")
        content = hit.get("content", "")
        formatted_sections.append(f"[{title}]\n{content}")

    return "\n\n".join(formatted_sections)
