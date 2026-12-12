"""Async multi-agent orchestration, error fallbacks, and exception containment."""
import asyncio
from typing import Any
from agents import RunConfig, Runner, trace
from agents.exceptions import AgentsException
from agents.run_error_handlers import RunErrorHandlerInput, RunErrorHandlerResult, RunErrorHandlers
from agents_factory import create_planner_agent, create_search_agent, create_writer_agent
from config import AppConfig, build_run_config
from guardrails import LoggingHooks
from schemas import AppContext, ResearchReport, WebSearchItem, WebSearchPlan


class PipelineError(RuntimeError):
    """Raised when a non-recoverable pipeline stage fails."""


def fallback_handlers(output: Any) -> RunErrorHandlers[AppContext]:
    """Build error handlers returning a fixed fallback instead of raising.

    Args:
        output: Value returned as the run's final output on max-turns, refusal, or invalid output.

    Returns:
        Handler mapping accepted by Runner.run(error_handlers=...).
    """

    def _handle(_: RunErrorHandlerInput[AppContext]) -> RunErrorHandlerResult:
        return RunErrorHandlerResult(final_output=output, include_in_history=False)

    return {"max_turns": _handle, "model_refusal": _handle, "invalid_final_output": _handle}


class ResearchPipeline:
    """Modular orchestrator executing Plan -> Parallel Search -> Synthesize."""

    def __init__(self, config: AppConfig | None = None) -> None:
        """Wire agents, run configuration, and hooks from a single AppConfig."""
        self.config = config or AppConfig()
        self.run_config: RunConfig = build_run_config(self.config)
        self.hooks = LoggingHooks()
        self.planner = create_planner_agent(self.config)
        self.searcher = create_search_agent(self.config)
        self.writer = create_writer_agent(self.config, self.config.enable_media_verification)

    async def _run(self, agent: Any, prompt: str, context: AppContext, fallback: Any) -> Any:
        """Execute one agent run with shared limits, hooks, and graceful fallbacks."""
        return await Runner.run(
            agent,
            prompt,
            context=context,
            max_turns=self.config.max_turns,
            run_config=self.run_config,
            hooks=self.hooks,
            error_handlers=fallback_handlers(fallback),
        )

    async def _plan(self, query: str, context: AppContext) -> WebSearchPlan:
        """Decompose the query; fall back to a single direct search on failure."""
        fallback = WebSearchPlan(searches=[WebSearchItem(reason="Planner fallback: direct query.", query=query)])
        try:
            result = await self._run(self.planner, query, context, fallback)
        except AgentsException as exc:
            raise PipelineError(f"Planner stage failed: {exc}") from exc
        return result.final_output_as(WebSearchPlan, raise_if_incorrect_type=True)

    async def _search(self, item: WebSearchItem, context: AppContext, gate: asyncio.Semaphore) -> str:
        """Execute one bounded search run, containing any SDK failure as a note."""
        prompt = f"Search term: {item.query}\nReason for searching: {item.reason}"
        skipped = f"Search skipped: no usable result for '{item.query}'."
        async with gate:
            try:
                result = await self._run(self.searcher, prompt, context, skipped)
            except AgentsException as exc:
                return f"### Query: {item.query}\nSearch skipped due to SDK error: {exc}"
        return f"### Query: {item.query}\n{result.final_output}"

    async def _write(self, query: str, notes: list[str], context: AppContext) -> ResearchReport:
        """Synthesize notes into a report; degrade to raw notes on refusal or turn exhaustion."""
        body = "\n\n".join(notes)
        fallback = ResearchReport(
            short_summary="Synthesis failed; raw research notes are returned instead.",
            markdown_report=body,
            citations=[],
            follow_up_questions=[],
        )
        try:
            result = await self._run(self.writer, f"Original query: {query}\n\nCollected search notes:\n{body}", context, fallback)
        except AgentsException as exc:
            raise PipelineError(f"Writer stage failed: {exc}") from exc
        return result.final_output_as(ResearchReport, raise_if_incorrect_type=True)

    async def run(self, query: str, context: AppContext) -> ResearchReport:
        """Execute the full multi-agent workflow under one grouped trace.

        Args:
            query: Natural-language research request.
            context: Per-request dependency container.

        Returns:
            Validated ResearchReport.

        Raises:
            PipelineError: When the planner or writer stage fails irrecoverably.
        """
        with trace(self.config.workflow_name, group_id=context.request_id, metadata=self.config.trace_metadata):
            plan = await self._plan(query, context)
            gate = asyncio.Semaphore(self.config.max_concurrency)
            notes = await asyncio.gather(*(self._search(item, context, gate) for item in plan.searches))
            return await self._write(query, list(notes), context)
