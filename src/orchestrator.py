"""Async orchestration: outline -> bounded parallel subtopic research -> synthesis -> document."""
import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from agents import trace
from agents_factory import create_analyst_agent, create_course_meta_agent, create_explorer_agent, create_lesson_agent, create_writer_agent
from config import AppConfig
from course_formatter import CourseFormatter
from course_schemas import CoursePayload
from researcher import PLACEHOLDER, SubtopicResearcher
from retrieval import Retriever, WebRetriever
from runtime import LLM_ERRORS, AgentRunner, PipelineError
from schemas import AppContext, ResearchDocument, RunStats, SectionResult, Subtopic, SynthesisDraft, TopicOutline

logger = logging.getLogger("agents_app")


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Bundle of pipeline deliverables.

    Attributes:
        document: Generalised research document.
        course: Course-schema payload, or None when course formatting is disabled.
    """

    document: ResearchDocument
    course: CoursePayload | None


class ResearchPipeline:
    """Topic -> subtopics -> budgeted research loops -> combined JSON document."""

    def __init__(self, config: AppConfig | None = None, retriever: Retriever | None = None) -> None:
        """Wire agents, runner, and retrieval from a single AppConfig."""
        self.config = config or AppConfig.create()
        self.runner = AgentRunner(self.config)
        self.explorer = create_explorer_agent(self.config)
        self.writer = create_writer_agent(self.config)
        self.formatter = CourseFormatter(self.config, self.runner, create_course_meta_agent(self.config), create_lesson_agent(self.config))
        self.researcher = SubtopicResearcher(self.config, self.runner, create_analyst_agent(self.config), retriever or WebRetriever(self.config.http_timeout_seconds))

    async def _outline(self, topic: str, context: AppContext) -> TopicOutline:
        """Explore the topic into the number of subtopics implied by the length profile."""
        profile = self.config.length.profile
        prompt = f"Topic: {topic}\nLocale: {context.user_locale}\nProduce exactly {profile.subtopics} subtopics, each with {profile.queries_per_round} search queries."
        fallback = TopicOutline(subtopics=[Subtopic(title=topic, rationale="Planner fallback: whole topic.", queries=[topic])])
        try:
            outline: TopicOutline = await self.runner.run(self.explorer, prompt, context, fallback)
        except LLM_ERRORS as exc:
            raise PipelineError(f"Topic exploration failed: {exc}") from exc
        return TopicOutline(subtopics=outline.subtopics[: profile.subtopics])

    async def _research_all(self, topic: str, outline: TopicOutline, context: AppContext) -> list[SectionResult]:
        """Research every subtopic under the concurrency cap, containing per-subtopic failures."""
        gate = asyncio.Semaphore(self.config.max_concurrency)

        async def _bounded(sub: Subtopic) -> SectionResult:
            async with gate:
                try:
                    return await self.researcher.research(topic, sub, context)
                except LLM_ERRORS as exc:
                    logger.warning("[%s] subtopic '%s' failed: %r", context.request_id, sub.title, exc)
                    return SectionResult(title=sub.title, summary="Research failed.", key_points=[], markdown=PLACEHOLDER, sources=[], research_rounds=0)

        sections = list(await asyncio.gather(*(_bounded(s) for s in outline.subtopics)))
        if not any(s.sources for s in sections):
            raise PipelineError("No sources were retrieved for any subtopic; check network access and the search backend.")
        return sections

    async def _synthesize(self, topic: str, sections: list[SectionResult], context: AppContext) -> SynthesisDraft:
        """Combine section digests into the document frame; degrade to a mechanical frame on failure."""
        words = self.config.length.profile.overview_words
        digests = "\n\n".join(f"## {s.title}\n{s.summary}\n" + "\n".join(f"- {p}" for p in s.key_points) for s in sections)
        prompt = f"Topic: {topic}\nOverview: about {words} words. Conclusion: about {words // 2} words.\n\nSubtopic digests:\n{digests}"
        fallback = SynthesisDraft(title=topic, overview=" ".join(s.summary for s in sections), conclusion="", follow_up_questions=[])
        try:
            return await self.runner.run(self.writer, prompt, context, fallback)
        except LLM_ERRORS as exc:
            logger.warning("[%s] synthesis failed, using mechanical frame: %r", context.request_id, exc)
            return fallback

    def _assemble(self, topic: str, draft: SynthesisDraft, sections: list[SectionResult], started: float) -> ResearchDocument:
        """Merge the draft frame and sections into the generalised JSON document."""
        text = " ".join([draft.overview, draft.conclusion, *(s.markdown for s in sections)])
        stats = RunStats(
            subtopic_count=len(sections),
            source_count=sum(len(s.sources) for s in sections),
            research_rounds=sum(s.research_rounds for s in sections),
            word_count=len(text.split()),
            elapsed_seconds=round(time.perf_counter() - started, 1),
        )
        return ResearchDocument(
            topic=topic,
            title=draft.title,
            length=self.config.length.value,
            provider=self.config.provider.value,
            planner_model=self.config.planner_model,
            analyst_model=self.config.analyst_model,
            writer_model=self.config.writer_model,
            generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            overview=draft.overview,
            sections=sections,
            conclusion=draft.conclusion,
            follow_up_questions=draft.follow_up_questions,
            stats=stats,
        )

    async def run(self, topic: str, context: AppContext) -> PipelineResult:
        """Execute the full workflow under one grouped trace.

        Stages: explore -> research loops -> synthesize -> (optional) mold into the course schema.

        Args:
            topic: Subject to research.
            context: Per-request dependency container.

        Returns:
            PipelineResult holding the research document and, when enabled, the course payload.

        Raises:
            PipelineError: When exploration fails, no subtopic yields sources, or the course payload is invalid.
        """
        started = time.perf_counter()
        with trace(self.config.workflow_name, group_id=context.request_id, metadata=self.config.trace_metadata, disabled=self.runner.run_config.tracing_disabled):
            outline = await self._outline(topic, context)
            sections = await self._research_all(topic, outline, context)
            draft = await self._synthesize(topic, sections, context)
            doc = self._assemble(topic, draft, sections, started)
            course = await self.formatter.format(doc, context) if self.config.enable_course else None
        return PipelineResult(doc, course)