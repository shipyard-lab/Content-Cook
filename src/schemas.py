"""Strict-mode Pydantic schemas and run context dependency container."""
from dataclasses import dataclass
from pydantic import BaseModel, Field, field_validator


@dataclass
class AppContext:
    """Dependency-injection context passed to every agent, tool, guardrail, and hook.

    Attributes:
        request_id: Correlation ID for logging and trace filtering.
        user_locale: Language or region hint for search customization.
        strict_verification: When True, YouTube citations must pass verification.
        http_timeout_seconds: Timeout applied by outbound HTTP verification tools.
    """

    request_id: str
    user_locale: str = "en-US"
    strict_verification: bool = True
    http_timeout_seconds: float = 10.0


class WebSearchItem(BaseModel):
    """Single planned web search task with explicit rationale."""

    reason: str = Field(description="Why this search is necessary to answer the user query.")
    query: str = Field(description="Concise search engine query string.")


class WebSearchPlan(BaseModel):
    """Structured output returned by the Planner agent."""

    searches: list[WebSearchItem] = Field(description="Ordered, non-empty list of targeted web searches to execute.")

    @field_validator("searches")
    @classmethod
    def validate_non_empty_plan(cls, value: list[WebSearchItem]) -> list[WebSearchItem]:
        """Enforce a non-empty plan app-side rather than via schema length bounds."""
        if not value:
            raise ValueError("searches must contain at least one item.")
        return value


class SourceCitation(BaseModel):
    """Structured reference entry that avoids untyped dict fields for strict mode."""

    title: str = Field(description="Title of the referenced source.")
    url: str = Field(description="Canonical HTTPS URL of the source.")
    verified: bool = Field(description="True only if the URL passed programmatic verification.")


class ResearchReport(BaseModel):
    """Final synthesized deliverable returned by the Writer agent."""

    short_summary: str = Field(description="Two to three sentence executive summary.")
    markdown_report: str = Field(description="Full, well-structured Markdown deliverable.")
    citations: list[SourceCitation] = Field(description="Sources cited in the report.")
    follow_up_questions: list[str] = Field(description="Exactly three recommended next questions for deeper exploration.")

    @field_validator("short_summary")
    @classmethod
    def validate_non_empty_summary(cls, value: str) -> str:
        """Enforce non-empty summaries app-side rather than via schema bounds."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("short_summary must contain non-whitespace text.")
        return cleaned


class MediaVerificationResult(BaseModel):
    """Structured outcome returned by the YouTube oEmbed verification tool."""

    video_url: str = Field(description="Original YouTube URL checked.")
    exists: bool = Field(description="True if oEmbed metadata was returned with HTTP 200.")
    status_code: int = Field(description="HTTP status code, or 0 on network error.")
    title: str | None = Field(description="Video title when available, otherwise null.")
    author_name: str | None = Field(description="Channel name when available, otherwise null.")
    note: str = Field(description="Human-readable diagnostic outcome.")
