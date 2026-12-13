"""Course formatter: molds a ResearchDocument into the strict course payload with validate-and-retry."""
import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from agents import Agent
from agents.exceptions import ModelBehaviorError, OutputGuardrailTripwireTriggered
from pydantic import ValidationError
from config import AppConfig, CourseOptions
from course_schemas import CourseMeta, CoursePayload, LessonDraft, clean_lines, clean_quiz, clean_tasks
from retrieval import is_youtube_url
from runtime import LLM_ERRORS, AgentRunner, PipelineError
from schemas import AppContext, ResearchDocument, SectionResult

logger = logging.getLogger("agents_app")
MAX_SOURCE_CHARS = 8000
MIN_MINUTES, MAX_MINUTES = 5, 180


def estimate_minutes(content: str, quiz_count: int, task_count: int) -> int:
    """Estimate study time: 200 words per minute, one minute per question, ten per task."""
    return max(MIN_MINUTES, round(len(content.split()) / 200) + quiz_count + 10 * task_count)


def format_duration(minutes: int) -> str:
    """Render minutes as a human-readable duration such as "2 hours 5 minutes"."""
    hours, mins = divmod(minutes, 60)
    parts = [f"{hours} hour{'s' * (hours != 1)}"] if hours else []
    return " ".join(parts + ([f"{mins} minute{'s' * (mins != 1)}"] if mins or not hours else []))


def fallback_meta(doc: ResearchDocument, sections: Sequence[SectionResult], options: CourseOptions) -> CourseMeta:
    """Derive acceptable metadata mechanically from the research when the agent fails."""
    return CourseMeta(
        title=doc.title or doc.topic,
        description=doc.overview,
        level=options.level or "Beginner",
        outcomes=[f"Understand {s.title}" for s in sections],
        requirements=[],
        skills=[s.title for s in sections],
    )


def build_payload(doc: ResearchDocument, sections: Sequence[SectionResult], meta: CourseMeta, drafts: Sequence[LessonDraft | None], options: CourseOptions) -> CoursePayload:
    """Assemble and validate the final payload deterministically from agent drafts.

    Only cleaned agent output is used (valid quiz questions and tasks); lessons whose draft
    failed fall back to the researched section text without invented quiz content. Videos
    come exclusively from verified YouTube sources, never from model output.

    Args:
        doc: Research document supplying provenance and statistics.
        sections: Sections with sources, in lesson order.
        meta: Course metadata (agent-written or mechanical).
        drafts: One lesson draft (or None) per section.
        options: Caller-supplied deterministic metadata.

    Returns:
        Validated CoursePayload.

    Raises:
        PipelineError: When the assembled payload violates the course schema.
    """
    lessons, quiz, tasks, total, unquizzed = [], [], [], 0, 0
    for order, (sec, draft) in enumerate(zip(sections, drafts), 1):
        questions = clean_quiz(draft.quiz) if draft else []
        practice = clean_tasks(draft.tasks) if draft else []
        content = (draft.content_markdown.strip() if draft else "") or sec.markdown
        minutes = draft.duration_minutes if draft and MIN_MINUTES <= draft.duration_minutes <= MAX_MINUTES else estimate_minutes(content, len(questions), len(practice))
        total, unquizzed = total + minutes, unquizzed + (not questions)
        lessons.append({
            "order": order,
            "title": sec.title,
            "summary": sec.summary,
            "content": content,
            "duration_minutes": minutes,
            "mandatory": draft.mandatory if draft else True,
            "videos": [{"title": c.title, "url": c.url} for c in sec.sources if is_youtube_url(c.url) and c.verified],
            "sources": [{"title": c.title, "url": c.url, "verified": c.verified} for c in sec.sources],
        })
        ref = {"lesson_order": order, "lesson_title": sec.title}
        quiz += [{**ref, "question": q.question, "options": q.options, "answer_index": q.answer_index, "answer": q.options[q.answer_index], "explanation": q.explanation} for q in questions]
        tasks += [{**ref, "title": t.title, "instructions": t.instructions, "steps": t.steps, "flag": t.flag or None} for t in practice]
    note = f"Auto-generated on {datetime.now(UTC):%Y-%m-%d} from {sum(len(s.sources) for s in sections)} web sources ({doc.length} research profile)."
    note += (f" {unquizzed} lesson(s) have no quiz questions." if unquizzed else "") + " Review before publishing."
    try:
        return CoursePayload.model_validate({
            "title": meta.title.strip() or doc.title or doc.topic,
            "author": options.author,
            "description": meta.description.strip(),
            "lessons": lessons,
            "outcomes": clean_lines(meta.outcomes),
            "requirements": clean_lines(meta.requirements),
            "level": options.level or meta.level,
            "duration": format_duration(total),
            "logo": options.logo,
            "assessment": {"quiz_questions": len(quiz), "tasks": len(tasks), "mandatory_lessons": sum(l["mandatory"] for l in lessons), "passing_score_percent": options.passing_score},
            "tasks": tasks,
            "skills": clean_lines(meta.skills),
            "display_order": options.display_order,
            "course_content_note": note,
            "quiz": quiz,
            "points": options.points,
        })
    except ValidationError as exc:
        raise PipelineError(f"Course payload failed schema validation: {exc}") from exc


class CourseFormatter:
    """Runs the metadata and lesson agents with guardrail-driven retries, then assembles the payload."""

    def __init__(self, config: AppConfig, runner: AgentRunner, meta_agent: Agent[AppContext], lesson_agent: Agent[AppContext]) -> None:
        """Bind both formatter agents and the shared runner."""
        self.config, self.runner, self.meta_agent, self.lesson_agent = config, runner, meta_agent, lesson_agent

    async def _ask(self, agent: Agent[AppContext], prompt: str, context: AppContext) -> Any | None:
        """Run an agent, feeding guardrail rejections back for up to format_retries retries.

        Args:
            agent: Formatter agent to execute.
            prompt: Base prompt.
            context: Per-request dependency container.

        Returns:
            The accepted output, or None when every attempt was rejected or failed.
        """
        feedback = ""
        for attempt in range(self.config.format_retries + 1):
            try:
                return await self.runner.run(agent, prompt + feedback, context)
            except OutputGuardrailTripwireTriggered as exc:
                issues = exc.guardrail_result.output.output_info.get("issues", [])
                logger.info("[%s] %s rejected (attempt %d): %s", context.request_id, agent.name, attempt + 1, issues)
                feedback = "\n\nYour previous answer was rejected. Fix these problems and answer again: " + "; ".join(issues)
                continue
            except ModelBehaviorError as exc:
                logger.info("[%s] %s returned invalid output (attempt %d): %r", context.request_id, agent.name, attempt + 1, exc)
                feedback = "\n\nYour previous answer did not match the required schema. Return every required field."
            except LLM_ERRORS as exc:
                logger.warning("[%s] %s failed: %r", context.request_id, agent.name, exc)
                return None
        return None

    async def _meta(self, doc: ResearchDocument, sections: Sequence[SectionResult], context: AppContext) -> CourseMeta:
        """Obtain course metadata, falling back to a mechanical derivation."""
        digests = "\n\n".join(f"{i}. {s.title}: {s.summary}\n" + "\n".join(f"- {p}" for p in s.key_points) for i, s in enumerate(sections, 1))
        level = f"Required level: {self.config.course.level}." if self.config.course.level else "Choose the most suitable level."
        prompt = f"Topic: {doc.topic}\nResearch title: {doc.title}\nOverview: {doc.overview}\n{level}\n\nLessons:\n{digests}"
        return await self._ask(self.meta_agent, prompt, context) or fallback_meta(doc, sections, self.config.course)

    async def _lesson(self, order: int, section: SectionResult, meta: CourseMeta, context: AppContext) -> LessonDraft | None:
        """Mold one section into a lesson draft (None when the agent never produced an acceptable one)."""
        points = "\n".join(f"- {p}" for p in section.key_points)
        prompt = (
            f"Course: {meta.title}\nLevel: {self.config.course.level or meta.level}\nLesson {order}: {section.title}\nSummary: {section.summary}\n"
            f"Key points:\n{points}\n\nResearch notes (Markdown):\n{section.markdown[:MAX_SOURCE_CHARS]}"
        )
        return await self._ask(self.lesson_agent, prompt, context)

    async def format(self, doc: ResearchDocument, context: AppContext) -> CoursePayload:
        """Mold the research document into the strict course payload.

        Args:
            doc: Combined research document.
            context: Per-request dependency container.

        Returns:
            Validated CoursePayload.

        Raises:
            PipelineError: When no section has sources or the payload fails validation.
        """
        sections = [s for s in doc.sections if s.sources]
        if not sections:
            raise PipelineError("No researched sections available to format into a course.")
        meta = await self._meta(doc, sections, context)
        gate = asyncio.Semaphore(self.config.max_concurrency)

        async def _bounded(order: int, sec: SectionResult) -> LessonDraft | None:
            async with gate:
                return await self._lesson(order, sec, meta, context)

        drafts = await asyncio.gather(*(_bounded(i, s) for i, s in enumerate(sections, 1)))
        return build_payload(doc, sections, meta, drafts, self.config.course)