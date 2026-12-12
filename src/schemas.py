"""Strict-mode LLM output schemas, retrieval records, and the generalised JSON document."""
from dataclasses import dataclass
from pydantic import BaseModel, Field, field_validator


@dataclass
class AppContext:
    """Dependency-injection context passed to every agent, guardrail, and hook.

    Attributes:
        request_id: Correlation ID for logging and trace filtering.
        user_locale: Language or region hint for search customization.
    """

    request_id: str
    user_locale: str = "en-US"


class Subtopic(BaseModel):
    """One researchable facet of the topic."""

    title: str = Field(description="Short, specific subtopic title.")
    rationale: str = Field(description="One sentence on why this subtopic matters to the topic.")
    queries: list[str] = Field(description="Concrete web search queries, each under twelve words.")


class TopicOutline(BaseModel):
    """Structured output returned by the topic explorer agent."""

    subtopics: list[Subtopic] = Field(description="Distinct subtopics ordered from foundational to advanced.")

    @field_validator("subtopics")
    @classmethod
    def validate_non_empty_outline(cls, value: list[Subtopic]) -> list[Subtopic]:
        """Enforce a non-empty outline app-side rather than via schema length bounds."""
        if not value:
            raise ValueError("subtopics must contain at least one item.")
        return value


class SubtopicFinding(BaseModel):
    """Structured output returned by the analyst agent for one research round."""

    summary: str = Field(description="One to two sentence summary of the section.")
    key_points: list[str] = Field(description="Three to five concise takeaways.")
    section_markdown: str = Field(description="Section body in Markdown paragraphs and bullets without headings, citing sources inline as [n].")
    sufficient: bool = Field(description="True when the provided sources adequately support the section.")
    follow_up_queries: list[str] = Field(description="Up to three search queries closing remaining gaps; empty when sufficient.")


class SynthesisDraft(BaseModel):
    """Structured output returned by the writer agent."""

    title: str = Field(description="Descriptive document title.")
    overview: str = Field(description="Overview framing the topic and previewing the subtopics.")
    conclusion: str = Field(description="Conclusion connecting the subtopics.")
    follow_up_questions: list[str] = Field(description="Exactly three recommended next questions.")


class SourceDoc(BaseModel):
    """Retrieved source content, truncated to the active budget."""

    title: str
    url: str
    content: str
    verified: bool = False


class SourceCitation(BaseModel):
    """Reference entry attached to a document section."""

    title: str = Field(description="Title of the referenced source.")
    url: str = Field(description="URL of the source.")
    verified: bool = Field(description="True when the page was fetched or the video confirmed via oEmbed.")


class SectionResult(BaseModel):
    """One finished subtopic section of the final document."""

    title: str
    summary: str
    key_points: list[str]
    markdown: str
    sources: list[SourceCitation]
    research_rounds: int


class RunStats(BaseModel):
    """Aggregate run metrics."""

    subtopic_count: int
    source_count: int
    research_rounds: int
    word_count: int
    elapsed_seconds: float


class ResearchDocument(BaseModel):
    """Generalised JSON deliverable combining every researched subtopic."""

    topic: str
    title: str
    length: str
    provider: str
    planner_model: str
    analyst_model: str
    writer_model: str
    generated_at: str
    overview: str
    sections: list[SectionResult]
    conclusion: str
    follow_up_questions: list[str]
    stats: RunStats