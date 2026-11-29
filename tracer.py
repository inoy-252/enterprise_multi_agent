import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def get_langfuse_callback() -> list:
    """
    Returns a list containing the Langfuse CallbackHandler if credentials are configured.
    Falls back gracefully to an empty list ([]) if keys are missing, ensuring the
    multi-agent system runs cleanly in CI/CD, offline test environments, and local dev.
    """
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")

    if not public_key or not secret_key:
        logger.info("Langfuse credentials not detected. Distributed tracing disabled.")
        return []

    try:
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        return [handler]
    except Exception as e:
        logger.warning(f"Failed to initialize Langfuse CallbackHandler: {e}")
        return []
