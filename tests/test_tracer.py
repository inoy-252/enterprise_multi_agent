"""
Unit tests for distributed tracing & telemetry module (tracer.py).
Verifies graceful degradation when Langfuse credentials are missing,
successful callback provisioning when credentials are provided,
and error handling resilience.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from tracer import get_langfuse_callback


class TestTracerModule(unittest.TestCase):
    """Test suite for Langfuse callback telemetry provisioning."""

    def test_fallback_when_keys_missing(self):
        """Verify get_langfuse_callback returns empty list when credentials are not set."""
        with patch.dict(os.environ, {}, clear=True):
            callbacks = get_langfuse_callback()
            self.assertEqual(callbacks, [])

    def test_callback_returned_when_keys_configured(self):
        """Verify get_langfuse_callback returns CallbackHandler when keys exist."""
        mock_handler = MagicMock()
        mock_env = {
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test-public",
            "LANGFUSE_SECRET_KEY": "sk-lf-test-secret",
        }
        with patch.dict(os.environ, mock_env, clear=True):
            with patch("langfuse.langchain.CallbackHandler", return_value=mock_handler):
                callbacks = get_langfuse_callback()
                self.assertEqual(len(callbacks), 1)
                self.assertEqual(callbacks[0], mock_handler)

    def test_initialization_exception_handled_gracefully(self):
        """Verify get_langfuse_callback catches init exceptions and safely returns empty list."""
        mock_env = {
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test-public",
            "LANGFUSE_SECRET_KEY": "sk-lf-test-secret",
        }
        with patch.dict(os.environ, mock_env, clear=True):
            with patch(
                "langfuse.langchain.CallbackHandler",
                side_effect=Exception("Connection refused"),
            ):
                callbacks = get_langfuse_callback()
                self.assertEqual(callbacks, [])


if __name__ == "__main__":
    unittest.main()
