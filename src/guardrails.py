"""Output guardrails, tool guardrails, and lifecycle logging hooks."""
import json
import logging
from typing import Any
from urllib.parse import urlparse
from agents import (
    Agent,
    GuardrailFunctionOutput,
    RunContextWrapper,
    RunHooks,
    ToolGuardrailFunctionOutput,
    output_guardrail,
    tool_input_guardrail,
)
from agents.tool_guardrails import ToolInputGuardrailData
from schemas import AppContext, ResearchReport

logger = logging.getLogger("agents_app")
YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})


def is_youtube_url(url: str) -> bool:
    """Return whether a URL points at a recognized YouTube host.

    Args:
        url: Candidate URL string.

    Returns:
        True when the parsed hostname is an allow-listed YouTube domain.
    """
    return (urlparse(url).hostname or "").lower() in YOUTUBE_HOSTS


@tool_input_guardrail
def youtube_host_only(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
    """Reject verification calls whose URL is not an allow-listed YouTube host.

    Restricting outbound targets keeps model-supplied URLs from steering the tool
    at arbitrary hosts; the rejection message is returned to the model as content.
    """
    try:
        url = str(json.loads(data.context.tool_arguments or "{}").get("video_url", ""))
    except (ValueError, AttributeError):
        url = ""
    if is_youtube_url(url):
        return ToolGuardrailFunctionOutput.allow()
    return ToolGuardrailFunctionOutput.reject_content("Only YouTube URLs can be verified with this tool.", output_info={"url": url})


@output_guardrail
async def report_integrity_guardrail(
    ctx: RunContextWrapper[AppContext], agent: Agent[Any], output: ResearchReport
) -> GuardrailFunctionOutput:
    """Trip when the report is empty, uncited, or cites unverified YouTube links.

    Args:
        ctx: Run context carrying the AppContext verification policy.
        agent: Agent that produced the output.
        output: Structured report under validation.

    Returns:
        GuardrailFunctionOutput whose tripwire fires when any issue is found.
    """
    issues = [] if output.markdown_report.strip() else ["markdown_report is empty"]
    if not output.citations:
        issues.append("report has no citations")
    if ctx.context.strict_verification:
        issues += [f"unverified YouTube citation: {c.url}" for c in output.citations if is_youtube_url(c.url) and not c.verified]
    return GuardrailFunctionOutput(output_info={"issues": issues}, tripwire_triggered=bool(issues))


class LoggingHooks(RunHooks[AppContext]):
    """Structured lifecycle logging keyed by the request correlation ID."""

    async def on_agent_start(self, context: Any, agent: Agent[AppContext]) -> None:
        """Log the start of an agent turn sequence."""
        logger.info("[%s] agent start: %s", context.context.request_id, agent.name)

    async def on_tool_start(self, context: RunContextWrapper[AppContext], agent: Agent[AppContext], tool: Any) -> None:
        """Log each tool invocation with the agent that issued it."""
        logger.info("[%s] %s -> tool %s", context.context.request_id, agent.name, getattr(tool, "name", type(tool).__name__))

    async def on_agent_end(self, context: Any, agent: Agent[AppContext], output: Any) -> None:
        """Log agent completion."""
        logger.info("[%s] agent end: %s", context.context.request_id, agent.name)
