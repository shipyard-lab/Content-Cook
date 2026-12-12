"""Runtime configuration, operational constants, and RunConfig builders."""
from dataclasses import dataclass, field
from typing import Literal
from agents import RunConfig

ContextSize = Literal["low", "medium", "high"]


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Centralized pipeline settings designed for single-point tuning.

    Rationale for defaults: five queries balance topical breadth against fan-out
    latency; ten turns allow tool retries while halting runaway loops; a ten second
    HTTP timeout absorbs cold DNS/TLS handshakes without stalling async fan-out;
    a concurrency cap of five keeps parallel searches under typical rate limits;
    low search context keeps per-search token cost predictable.

    Attributes:
        planner_model: Model identifier used for query decomposition.
        search_model: Fast model identifier used for tool-forced web search.
        writer_model: High-capability model identifier for final synthesis.
        num_searches: Target number of search queries generated per request.
        max_concurrency: Maximum simultaneous search runs.
        max_turns: Turn ceiling per Runner.run call to bound cost and loops.
        http_timeout_seconds: Timeout for external HTTP verification tools.
        search_context_size: WebSearchTool context depth.
        enable_media_verification: Attach the YouTube oEmbed verifier to the Writer.
        workflow_name: Trace identifier shown in the OpenAI Traces dashboard.
        trace_metadata: Key-value metadata attached to generated traces.
    """

    planner_model: str = "gpt-4o-mini"
    search_model: str = "gpt-4o-mini"
    writer_model: str = "gpt-4o"
    num_searches: int = 5
    max_concurrency: int = 5
    max_turns: int = 10
    http_timeout_seconds: float = 10.0
    search_context_size: ContextSize = "low"
    enable_media_verification: bool = True
    workflow_name: str = "modular_research_pipeline"
    trace_metadata: dict[str, str] = field(default_factory=lambda: {"env": "dev"})


def build_run_config(config: AppConfig) -> RunConfig:
    """Construct a RunConfig enforcing collision safety and trace metadata.

    Args:
        config: Immutable application configuration instance.

    Returns:
        Configured RunConfig ready for Runner.run().
    """
    return RunConfig(
        tool_name_collision_policy="error",
        nest_handoff_history=True,
        workflow_name=config.workflow_name,
        trace_metadata=config.trace_metadata,
    )
