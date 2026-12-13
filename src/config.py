"""Runtime configuration, content-length profiles, and RunConfig builders."""
import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self
from agents import RunConfig

Level = Literal["Beginner", "Intermediate", "Advanced"]


class Provider(StrEnum):
    """Supported LLM backends: hosted OpenAI or a local Ollama daemon."""

    OPENAI = "openai"
    OLLAMA = "ollama"


@dataclass(frozen=True, slots=True)
class LengthProfile:
    """Research depth and output size implied by a content-length keyword.

    Attributes:
        subtopics: Number of subtopics generated for the topic.
        words_per_subtopic: Target word count of each subtopic section.
        overview_words: Target word count of the overview (conclusion is half).
        sources_per_round: Maximum sources fetched per research round.
        chars_per_source: Character cap applied to each fetched source.
        chars_per_round: Character budget of new content analysed per round.
        max_rounds: Maximum research rounds (initial pass plus gap-filling loops).
        queries_per_round: Search queries issued per round.
    """

    subtopics: int
    words_per_subtopic: int
    overview_words: int
    sources_per_round: int
    chars_per_source: int
    chars_per_round: int
    max_rounds: int
    queries_per_round: int

    @property
    def chars_per_subtopic(self) -> int:
        """Upper bound of source characters processed for one subtopic."""
        return self.chars_per_round * self.max_rounds


class ContentLength(StrEnum):
    """Generic content-length keywords mapped onto LengthProfile presets."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"
    EXTRA_LONG = "extra_long"

    @classmethod
    def parse(cls, value: str) -> Self:
        """Parse a keyword such as "extra long", "extra-long", or "xl".

        Args:
            value: Free-form length keyword.

        Returns:
            Matching ContentLength member.

        Raises:
            ValueError: When the keyword is unknown.
        """
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        try:
            return cls(LENGTH_ALIASES.get(key, key))
        except ValueError:
            raise ValueError(f"unknown length '{value}'; choose from {', '.join(m.value for m in cls)}") from None

    @property
    def profile(self) -> LengthProfile:
        """Return the research and output budget for this length."""
        return LENGTH_PROFILES[self]


LENGTH_ALIASES = {"xl": "extra_long", "extralong": "extra_long", "extra": "extra_long", "very_long": "extra_long", "brief": "short", "normal": "medium", "standard": "medium", "default": "medium"}
"""Aliases accepted by ContentLength.parse."""

LENGTH_PROFILES = {
    ContentLength.SHORT: LengthProfile(3, 120, 80, 2, 2500, 4000, 1, 2),
    ContentLength.MEDIUM: LengthProfile(5, 250, 150, 3, 3500, 8000, 2, 2),
    ContentLength.LONG: LengthProfile(7, 450, 250, 4, 4500, 12000, 2, 3),
    ContentLength.EXTRA_LONG: LengthProfile(10, 800, 400, 5, 5000, 16000, 3, 3),
}
"""Presets: per-round budgets stay small so each LLM prompt fits modest local context windows."""

DEFAULT_MODELS = {Provider.OPENAI: ("gpt-4o-mini", "gpt-4o-mini", "gpt-4o"), Provider.OLLAMA: ("llama3.1:8b",) * 3}
"""(planner, analyst, writer) model defaults per provider."""


@dataclass(frozen=True, slots=True)
class CourseOptions:
    """Deterministic course metadata supplied by the caller rather than generated.

    Attributes:
        author: Course author, or None to leave the field null.
        level: Forced course level, or None to let the agent choose.
        logo: Logo URL or path, or None.
        display_order: Sort position (None leaves it unset).
        points: Points awarded for completing the course.
        passing_score: Quiz passing percentage recorded in the assessment block.
    """

    author: str | None = None
    level: Level | None = None
    logo: str | None = None
    display_order: int | None = None
    points: int = 0
    passing_score: int = 70


def default_ollama_host() -> str:
    """Resolve the Ollama base URL from OLLAMA_HOST, defaulting to localhost."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    return host if host.startswith(("http://", "https://")) else f"http://{host}"


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Centralized pipeline settings designed for single-point tuning.

    Rationale for defaults: six turns bound structured-output retries; a ten second
    HTTP timeout absorbs cold DNS/TLS handshakes; a ten minute LLM timeout tolerates
    slow local inference; temperature 0.3 keeps structured output stable. Local models
    default to sequential subtopics because one GPU rarely parallelizes well. Ollama
    ignores per-request context sizes on its OpenAI-compatible endpoint, so start the
    daemon with OLLAMA_CONTEXT_LENGTH=16384 (or higher) for long profiles.

    Attributes:
        provider: LLM backend selector.
        ollama_host: Base URL of the Ollama daemon.
        planner_model: Model used to explore the topic into subtopics.
        analyst_model: Model used to digest sources per subtopic.
        writer_model: Model used to synthesize the final document.
        length: Content-length keyword controlling depth and output size.
        max_concurrency: Maximum simultaneous subtopic research runs.
        max_turns: Turn ceiling per Runner.run call.
        temperature: Sampling temperature for every agent.
        http_timeout_seconds: Timeout for web retrieval requests.
        llm_timeout_seconds: Timeout for Ollama completions.
        output_dir: Directory receiving the JSON, Markdown, and course files.
        enable_course: Mold the research into the strict course schema.
        format_retries: Retries per formatter call after a guardrail rejection.
        course: Deterministic course metadata (author, level, logo, order, points).
        workflow_name: Trace identifier shown in the OpenAI Traces dashboard.
        trace_metadata: Key-value metadata attached to generated traces.
    """

    provider: Provider = Provider.OPENAI
    ollama_host: str = field(default_factory=default_ollama_host)
    planner_model: str = "gpt-4o-mini"
    analyst_model: str = "gpt-4o-mini"
    writer_model: str = "gpt-4o"
    length: ContentLength = ContentLength.MEDIUM
    max_concurrency: int = 3
    max_turns: int = 6
    temperature: float = 0.3
    http_timeout_seconds: float = 10.0
    llm_timeout_seconds: float = 600.0
    output_dir: Path = Path("output")
    enable_course: bool = True
    format_retries: int = 2
    course: CourseOptions = CourseOptions()
    workflow_name: str = "topic_research_pipeline"
    trace_metadata: dict[str, str] = field(default_factory=lambda: {"env": "dev"})

    @classmethod
    def create(cls, provider: Provider = Provider.OPENAI, model: str | None = None, **overrides: Any) -> Self:
        """Build a config with provider-appropriate model and concurrency defaults.

        Args:
            provider: LLM backend to use.
            model: Single model name applied to all three roles when given.
            **overrides: Any AppConfig field overriding the derived defaults.

        Returns:
            Immutable AppConfig instance.
        """
        names = dict(zip(("planner_model", "analyst_model", "writer_model"), (model,) * 3 if model else DEFAULT_MODELS[provider]))
        return cls(**{"provider": provider, "max_concurrency": 1 if provider is Provider.OLLAMA else 3, **names, **overrides})


def build_run_config(config: AppConfig) -> RunConfig:
    """Construct a RunConfig enforcing collision safety, tracing policy, and metadata.

    Tracing uploads to OpenAI, so it is disabled for local Ollama runs.

    Args:
        config: Immutable application configuration instance.

    Returns:
        Configured RunConfig ready for Runner.run().
    """
    return RunConfig(
        tool_name_collision_policy="error",
        nest_handoff_history=True,
        tracing_disabled=config.provider is Provider.OLLAMA,
        workflow_name=config.workflow_name,
        trace_metadata=config.trace_metadata,
    )