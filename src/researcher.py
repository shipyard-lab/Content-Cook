"""Per-subtopic agentic research loop: gather -> analyse -> detect gaps -> repeat."""
import logging
from agents import Agent
from config import AppConfig
from retrieval import Retriever
from runtime import LLM_ERRORS, AgentRunner
from schemas import AppContext, SectionResult, SourceCitation, SourceDoc, Subtopic, SubtopicFinding

logger = logging.getLogger("researcher")
PLACEHOLDER = "_No sources could be retrieved for this subtopic._"


class SubtopicResearcher:
    """Researches one subtopic within the content budget defined by the length profile."""

    def __init__(self, config: AppConfig, runner: AgentRunner, analyst: Agent[AppContext], retriever: Retriever) -> None:
        """Bind the analyst agent, shared runner, and retrieval backend."""
        self.config, self.runner, self.analyst, self.retriever = config, runner, analyst, retriever

    async def _analyse(self, topic: str, subtopic: Subtopic, fresh: list[SourceDoc], first_id: int, prior: SubtopicFinding | None, context: AppContext) -> SubtopicFinding | None:
        """Digest new sources (numbered continuously) into a revised finding; None on hard failure."""
        sources = "\n\n".join(f"[{first_id + i}] {d.title} ({d.url})\n{d.content}" for i, d in enumerate(fresh))
        draft = f"Previous draft (revise and extend it):\n{prior.section_markdown}\n\n" if prior else ""
        prompt = (
            f"Topic: {topic}\nSubtopic: {subtopic.title} - {subtopic.rationale}\n"
            f"Target length: about {self.config.length.profile.words_per_subtopic} words.\n\n{draft}New sources:\n{sources}"
        )
        fallback = prior or SubtopicFinding(summary="Analysis unavailable.", key_points=[], section_markdown="_Analysis unavailable for this subtopic._", sufficient=True, follow_up_queries=[])
        try:
            return await self.runner.run(self.analyst, prompt, context, fallback)
        except LLM_ERRORS as exc:
            logger.warning("[%s] analysis failed for '%s': %r", context.request_id, subtopic.title, exc)
            return None

    async def research(self, topic: str, subtopic: Subtopic, context: AppContext) -> SectionResult:
        """Run the bounded research loop and return the finished section.

        Each round fetches fresh sources within the round budget, folds them into the
        running draft, and continues only while the analyst reports gaps and rounds remain.

        Args:
            topic: Overall research topic.
            subtopic: Subtopic to research.
            context: Per-request dependency container.

        Returns:
            SectionResult with the final draft, takeaways, and every source consulted.
        """
        profile = self.config.length.profile
        queries = subtopic.queries[: profile.queries_per_round] or [f"{topic} {subtopic.title}"]
        docs: list[SourceDoc] = []
        finding, seen, used = None, set(), 0
        for _ in range(profile.max_rounds):
            fresh = await self.retriever.gather(queries, limit=profile.sources_per_round, chars_per_source=profile.chars_per_source, chars_budget=profile.chars_per_round, exclude=seen)
            if not fresh:
                break
            logger.info("[%s] '%s' round %d: %d new sources", context.request_id, subtopic.title, used + 1, len(fresh))
            first_id = len(docs) + 1
            docs += fresh
            if (latest := await self._analyse(topic, subtopic, fresh, first_id, finding, context)) is None:
                break
            finding, used = latest, used + 1
            if finding.sufficient or not finding.follow_up_queries:
                break
            queries = finding.follow_up_queries[: profile.queries_per_round]
        citations = [SourceCitation(title=d.title, url=d.url, verified=d.verified) for d in docs]
        if finding is None:
            return SectionResult(title=subtopic.title, summary="No sources could be retrieved.", key_points=[], markdown=PLACEHOLDER, sources=citations, research_rounds=used)
        return SectionResult(title=subtopic.title, summary=finding.summary, key_points=finding.key_points, markdown=finding.section_markdown, sources=citations, research_rounds=used)