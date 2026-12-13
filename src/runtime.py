"""Shared agent execution: limits, hooks, graceful fallbacks, and error types."""
from typing import Any
from agents import Runner
from agents.exceptions import AgentsException
from agents.run_error_handlers import RunErrorHandlerInput, RunErrorHandlerResult, RunErrorHandlers
from openai import OpenAIError
from config import AppConfig, build_run_config
from guardrails import LoggingHooks
from schemas import AppContext

LLM_ERRORS = (AgentsException, OpenAIError)
"""Exceptions raised by SDK limits, guardrail tripwires, and provider transport."""

RAISE = object()
"""Sentinel fallback meaning: let SDK errors propagate so the caller can retry."""


class PipelineError(RuntimeError):
    """Raised when a non-recoverable pipeline stage fails."""


def fallback_handlers(output: Any) -> RunErrorHandlers[AppContext]:
    """Build error handlers returning a fixed fallback instead of raising.

    Args:
        output: Value returned as final output on max-turns, refusal, or invalid output.

    Returns:
        Handler mapping accepted by Runner.run(error_handlers=...).
    """

    def _handle(_: RunErrorHandlerInput[AppContext]) -> RunErrorHandlerResult:
        return RunErrorHandlerResult(final_output=output, include_in_history=False)

    return {"max_turns": _handle, "model_refusal": _handle, "invalid_final_output": _handle}


class AgentRunner:
    """Executes agents with one shared RunConfig, hooks, and turn ceiling."""

    def __init__(self, config: AppConfig) -> None:
        """Build the shared run configuration and logging hooks."""
        self.config = config
        self.run_config = build_run_config(config)
        self.hooks = LoggingHooks()

    async def run(self, agent: Any, prompt: str, context: AppContext, fallback: Any = RAISE) -> Any:
        """Execute one agent run and return its final output (or the fallback on soft failure).

        Args:
            agent: Agent to execute.
            prompt: Single-turn input text.
            context: Per-request dependency container.
            fallback: Output returned on recoverable failures; RAISE (default) propagates them instead.

        Returns:
            The agent's final_output.
        """
        result = await Runner.run(
            agent,
            prompt,
            context=context,
            max_turns=self.config.max_turns,
            run_config=self.run_config,
            hooks=self.hooks,
            error_handlers=None if fallback is RAISE else fallback_handlers(fallback),
        )
        return result.final_output