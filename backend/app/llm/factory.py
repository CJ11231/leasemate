"""Pick the LLM provider from config (LLM_PROVIDER)."""

from app.config import Settings
from app.llm.anthropic_client import AnthropicLLM
from app.llm.base import LLMClient


def make_llm(settings: Settings) -> LLMClient:
    # A second provider (e.g. an OpenAI-compatible endpoint such as Ollama) is one more branch
    # here plus one adapter class; the agent loop does not change.
    match settings.llm_provider:
        case "anthropic":
            return AnthropicLLM.from_settings(settings)
