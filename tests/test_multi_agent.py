"""
Automated Test Suite for Enterprise Multi-Agent System
Tests API schema validation, greeting sanitization, health endpoints,
and Corporate Policy Knowledge Base structure.
Hermetic & Offline: Uses mocked dependencies so no live LLM or API keys are required.
"""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.responses import FileResponse
from pydantic import ValidationError

# Set mock API key before loading application modules
os.environ["GEMINI_API_KEY"] = "mock-key-for-hermetic-testing"

# Mock Google GenAI client during import time so QdrantSemanticCache doesn't make external network calls
with patch("google.genai.Client"):
    import policy_knowledge_base as pkb
    from api import (
        ChatRequest,
        ChatResponse,
        extract_policy_metadata,
        health_check,
        sanitize_for_cache,
        serve_frontend,
    )
    from multi_agent_supervisor import calculate_trip_budget


class TestAPISanitizationAndSchemas(unittest.TestCase):
    """Unit tests for FastAPI schemas, healthcheck, and semantic cache sanitization."""

    def test_serve_frontend_returns_html_file(self):
        """Verify root route returns a valid FileResponse pointing to static/index.html."""
        response = serve_frontend()
        self.assertIsInstance(response, FileResponse)
        html_path = Path(response.path)
        self.assertTrue(html_path.is_file())
        self.assertIn(
            "Enterprise Multi-Agent Concierge", html_path.read_text(encoding="utf-8")
        )

    def test_extract_policy_metadata(self):
        """Verify corporate policy code extraction and normalization for cache filtering."""
        self.assertEqual(
            extract_policy_metadata("What is policy SEC-401?"),
            {"policy_code": "sec-401"},
        )
        self.assertEqual(
            extract_policy_metadata("Compare SEC-403 with FIN-501 and SEC-403"),
            {"policy_code": "fin-501,sec-403"},
        )
        self.assertIsNone(
            extract_policy_metadata("What is the 3-day per-diem meal cap?")
        )

    def test_health_check_endpoint(self):
        """Verify health check returns 200-style healthy status and service name."""
        response = health_check()
        self.assertEqual(response["status"], "healthy")
        self.assertEqual(response["service"], "enterprise-multi-agent")

    def test_sanitize_for_cache_strips_various_greetings(self):
        """Verify conversational greetings are stripped so cached briefings are neutral."""
        test_cases = [
            (
                "Hello Yasir,\nHere is your flight policy.",
                "Here is your flight policy.",
            ),
            ("Hi team,\nTokyo allowance is $100.", "Tokyo allowance is $100."),
            ("Hey there,\nLodging is capped at $250.", "Lodging is capped at $250."),
            ("Dear Finance Team,\nExpenditure approved.", "Expenditure approved."),
        ]
        for raw, expected in test_cases:
            self.assertEqual(sanitize_for_cache(raw), expected)

    def test_sanitize_for_cache_preserves_clean_text(self):
        """Verify neutral briefing text without greetings remains completely intact."""
        clean_text = (
            "Executive Briefing:\n1. Flight: Economy Class\n2. Hotel: $250/night."
        )
        self.assertEqual(sanitize_for_cache(clean_text), clean_text)

    def test_sanitize_for_cache_empty_and_whitespace(self):
        """Verify edge case where input text is empty or contains only whitespace."""
        self.assertEqual(sanitize_for_cache(""), "")
        self.assertEqual(sanitize_for_cache("   \n\n  "), "")

    def test_sanitize_for_cache_strips_to_header_line(self):
        """Verify 'To:' header lines (plain or bold) are stripped from cached briefings."""
        raw = "EXECUTIVE BRIEFING\nTo: Yasir\n**To:** Team\nTokyo meal cap is $100/day."
        expected = "EXECUTIVE BRIEFING\nTokyo meal cap is $100/day."
        self.assertEqual(sanitize_for_cache(raw), expected)

    def test_chat_request_valid_payload(self):
        """Verify ChatRequest accepts valid query and defaults thread_id."""
        req = ChatRequest(message="What is the travel policy for Tokyo?")
        self.assertEqual(req.message, "What is the travel policy for Tokyo?")
        self.assertEqual(req.thread_id, "default-thread")

        req_custom = ChatRequest(message="Review budget", thread_id="session-42")
        self.assertEqual(req_custom.thread_id, "session-42")

    def test_chat_request_validation_error_on_missing_message(self):
        """Verify ChatRequest raises validation error when message is omitted."""
        with self.assertRaises(ValidationError):
            ChatRequest()  # type: ignore

    def test_chat_request_validation_error_on_blank_whitespace(self):
        """Verify ChatRequest rejects strings that contain only whitespace."""
        with self.assertRaises(ValidationError):
            ChatRequest(message="   \n\t   ")

    def test_chat_response_schema(self):
        """Verify ChatResponse model properly validates and serializes response data."""
        resp = ChatResponse(
            response="Executive Travel Plan approved.",
            cached=False,
            similarity=None,
            matched_query=None,
            latency_seconds=1.25,
            thread_id="test-thread-101",
        )
        self.assertFalse(resp.cached)
        self.assertEqual(resp.latency_seconds, 1.25)
        self.assertEqual(resp.thread_id, "test-thread-101")


class TestCorporatePolicyKnowledgeBase(unittest.TestCase):
    """Unit tests for the enterprise policy catalog and retrieval formatter."""

    def test_corporate_policy_document_schemas(self):
        """Verify all policy documents follow strictly typed schema."""
        self.assertGreater(len(pkb.CORPORATE_POLICY_DOCUMENTS), 0)
        for doc in pkb.CORPORATE_POLICY_DOCUMENTS:
            self.assertIn("id", doc)
            self.assertIn("title", doc)
            self.assertIn("content", doc)
            self.assertIn("metadata", doc)
            self.assertIn("department", doc["metadata"])
            self.assertIn("policy_code", doc["metadata"])

    def test_search_policy_knowledge_base_formatting(self):
        """Verify search_policy_knowledge_base returns structured string when hits exist."""
        mock_hits = [
            {
                "title": "Rule SEC-401: Meals",
                "content": "Tokyo per-diem allowance is capped at $100.",
            },
            {
                "title": "Rule SEC-402: Flights",
                "content": "Flights under 6 hours must be Economy class.",
            },
        ]
        mock_engine = MagicMock()
        mock_engine.hybrid_search.return_value = mock_hits

        with patch("policy_knowledge_base.get_policy_engine", return_value=mock_engine):
            result = pkb.search_policy_knowledge_base("Tokyo travel meals")
            self.assertIn("[Rule SEC-401: Meals]", result)
            self.assertIn("Tokyo per-diem allowance is capped at $100.", result)
            self.assertIn("[Rule SEC-402: Flights]", result)

    def test_search_policy_knowledge_base_empty_results(self):
        """Verify graceful fallback message when no policies match the query."""
        mock_engine = MagicMock()
        mock_engine.hybrid_search.return_value = []

        with patch("policy_knowledge_base.get_policy_engine", return_value=mock_engine):
            result = pkb.search_policy_knowledge_base("nonexistent policy query")
            self.assertEqual(
                result, "No matching corporate policy found for this query."
            )

    def test_search_policy_knowledge_base_filters_exact_policy_code(self):
        """Verify single policy code queries filter strictly to that policy_code with limit=1."""
        mock_engine = MagicMock()
        mock_engine.hybrid_search.return_value = [
            {
                "id": 1,
                "title": "Policy Rule SEC-401: Meals",
                "content": "Tokyo cap is $100 USD/day.",
            }
        ]

        with patch("policy_knowledge_base.get_policy_engine", return_value=mock_engine):
            result = pkb.search_policy_knowledge_base(
                "can you tell me about our company policy sec-401"
            )
            mock_engine.hybrid_search.assert_called_once_with(
                query="can you tell me about our company policy sec-401",
                limit=1,
                filter_metadata={"policy_code": "sec-401"},
            )
            self.assertIn("SEC-401", result)
            self.assertNotIn("FIN-501", result)

    def test_search_policy_knowledge_base_multiple_policy_codes(self):
        """Verify multi-code queries fetch each requested policy code exactly once."""
        mock_engine = MagicMock()
        mock_engine.hybrid_search.side_effect = [
            [{"id": 1, "title": "Rule SEC-401", "content": "Meals."}],
            [{"id": 3, "title": "Rule SEC-403", "content": "Hotels."}],
        ]

        with patch("policy_knowledge_base.get_policy_engine", return_value=mock_engine):
            result = pkb.search_policy_knowledge_base("compare SEC-401 and SEC-403")
            self.assertEqual(mock_engine.hybrid_search.call_count, 2)
            self.assertIn("Rule SEC-401", result)
            self.assertIn("Rule SEC-403", result)


class TestBudgetCalculationGuard(unittest.TestCase):
    """Unit tests verifying calculate_trip_budget refuses missing or dummy inputs."""

    def test_missing_or_non_positive_inputs_return_missing_inputs(self):
        """Verify None or zero/negative values return MISSING_INPUTS instead of math."""
        result_none = calculate_trip_budget.invoke({"daily_allowance": 100.0})
        self.assertIn("MISSING_INPUTS", result_none)
        self.assertIn("days", result_none)
        self.assertIn("flight_cost", result_none)

        result_zero = calculate_trip_budget.invoke(
            {"daily_allowance": 100.0, "days": 0, "flight_cost": -50.0}
        )
        self.assertIn("MISSING_INPUTS", result_zero)
        self.assertIn("days", result_zero)
        self.assertIn("flight_cost", result_zero)

    def test_valid_inputs_calculate_exact_total(self):
        """Verify valid positive numbers compute exact per-diem and grand total."""
        result = calculate_trip_budget.invoke(
            {"daily_allowance": 100.0, "days": 4, "flight_cost": 1200.0}
        )
        self.assertIn("Flights: 1,200.00 USD", result)
        self.assertIn("Per Diem (4 days @ 100.00/day): 400.00 USD", result)
        self.assertIn("Total Projected Expense: 1,600.00 USD", result)


if __name__ == "__main__":
    unittest.main()
