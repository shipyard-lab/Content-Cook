"""LLM provider wiring: hosted OpenAI models or a local Ollama daemon."""
import os
from functools import lru_cache
import httpx
from agents import Model, OpenAIChatCompletionsModel
from openai import AsyncOpenAI

# local imports
from config import AppConfig, Provider


class ProviderError(RuntimeError):
    """Raised when the selected LLM provider is misconfigured or unreachable."""


@lru_cache(maxsize=4)
def _ollama_client(host: str, timeout: float) -> AsyncOpenAI:
    """Return a cached OpenAI-compatible client pointed at Ollama's /v1 endpoint."""
    return AsyncOpenAI(base_url=f"{host}/v1", api_key="ollama", timeout=timeout, max_retries=1)


def build_model(config: AppConfig, name: str) -> str | Model:
    """Resolve a model name into something Agent(model=...) accepts.

    Args:
        config: Application configuration carrying the provider selection.
        name: Model identifier (for example "gpt-4o" or "llama3.1:8b").

    Returns:
        The bare name for OpenAI, or a Chat Completions model bound to Ollama.
    """
    if config.provider is Provider.OPENAI:
        return name
    return OpenAIChatCompletionsModel(model=name, openai_client=_ollama_client(config.ollama_host, config.llm_timeout_seconds))


async def preflight(config: AppConfig) -> None:
    """Fail fast with actionable guidance when the provider cannot serve the run.

    Args:
        config: Application configuration to validate.

    Raises:
        ProviderError: On a missing API key, an unreachable daemon, or unpulled models.
    """
    if config.provider is Provider.OPENAI:
        if not os.environ.get("OPENAI_API_KEY"):
            raise ProviderError("OPENAI_API_KEY is not set.")
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{config.ollama_host}/api/tags")
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ProviderError(f"Ollama is unreachable at {config.ollama_host} ({exc!r}); start it with `ollama serve`.") from exc
    installed = {m["name"] for m in resp.json().get("models", [])}
    wanted = {config.planner_model, config.analyst_model, config.writer_model}
    missing = sorted(m for m in wanted if m not in installed and f"{m}:latest" not in installed)
    if missing:
        raise ProviderError("Missing Ollama models; run: " + " && ".join(f"ollama pull {m}" for m in missing))