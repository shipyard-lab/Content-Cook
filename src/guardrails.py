"""Output guardrails and lifecycle logging hooks."""
import logging
from typing import Any
from agents import Agent, GuardrailFunctionOutput, RunContextWrapper, RunHooks, output_guardrail
from course_schemas import CourseMeta, LessonDraft, lesson_issues, meta_issues
from schemas import AppContext, SynthesisDraft

logger = logging.getLogger("agents_app")


@output_guardrail
async def synthesis_integrity_guardrail(ctx: RunContextWrapper[AppContext], agent: Agent[Any], output: SynthesisDraft) -> GuardrailFunctionOutput:
    """Trip when the writer returns a blank title or overview.

    Args:
        ctx: Run context carrying the AppContext.
        agent: Agent that produced the output.
        output: Structured synthesis draft under validation.

    Returns:
        GuardrailFunctionOutput whose tripwire fires when a required field is blank.
    """
    blank = [name for name in ("title", "overview") if not getattr(output, name).strip()]
    return GuardrailFunctionOutput(output_info={"blank_fields": blank}, tripwire_triggered=bool(blank))


@output_guardrail
async def course_meta_guardrail(ctx: RunContextWrapper[AppContext], agent: Agent[Any], output: CourseMeta) -> GuardrailFunctionOutput:
    """Trip when course metadata is blank, too thin, or lacks outcomes and skills.

    The issue list is carried in output_info so the formatter can feed it back for a retry.
    """
    issues = meta_issues(output)
    return GuardrailFunctionOutput(output_info={"issues": issues}, tripwire_triggered=bool(issues))


@output_guardrail
async def lesson_guardrail(ctx: RunContextWrapper[AppContext], agent: Agent[Any], output: LessonDraft) -> GuardrailFunctionOutput:
    """Trip when a lesson lacks body text or the required number of well-formed quiz questions."""
    issues = lesson_issues(output)
    return GuardrailFunctionOutput(output_info={"issues": issues}, tripwire_triggered=bool(issues))


class LoggingHooks(RunHooks[AppContext]):
    """Structured lifecycle logging keyed by the request correlation ID."""

    async def on_agent_start(self, context: Any, agent: Agent[AppContext]) -> None:
        """Log the start of an agent run."""
        logger.info("[%s] agent start: %s", context.context.request_id, agent.name)

    async def on_agent_end(self, context: Any, agent: Agent[AppContext], output: Any) -> None:
        """Log agent completion."""
        logger.info("[%s] agent end: %s", context.context.request_id, agent.name)