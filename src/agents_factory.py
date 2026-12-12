"""Modular specialist Agent constructors."""
from collections.abc import Callable
from agents import Agent, ModelSettings, RunContextWrapper
from config import AppConfig
from guardrails import report_integrity_guardrail
from schemas import AppContext, ResearchReport, WebSearchPlan
from tools import build_web_search_tool, verify_youtube_video


def _planner_instructions(num_searches: int) -> Callable[[RunContextWrapper[AppContext], Agent[AppContext]], str]:
    """Build dynamic planner instructions that inject the request locale at run time."""

    def _render(ctx: RunContextWrapper[AppContext], agent: Agent[AppContext]) -> str:
        return (
            f"You are a research planner. Given a user query, produce exactly {num_searches} distinct, "
            f"targeted web search items covering complementary facets of the topic. "
            f"Prefer sources relevant to the locale {ctx.context.user_locale}."
        )

    return _render


def create_planner_agent(config: AppConfig) -> Agent[AppContext]:
    """Build the strategic query-planning agent with strict structured output."""
    return Agent[AppContext](
        name="PlannerAgent",
        instructions=_planner_instructions(config.num_searches),
        model=config.planner_model,
        output_type=WebSearchPlan,
    )


def create_search_agent(config: AppConfig) -> Agent[AppContext]:
    """Build the web-searching agent forced to invoke WebSearchTool."""
    return Agent[AppContext](
        name="SearchAgent",
        instructions=(
            "You are a concise research assistant. Search the web for the given query and summarize the "
            "core factual findings in 2 to 3 tight paragraphs under 300 words. Include source URLs where "
            "available and omit conversational filler."
        ),
        model=config.search_model,
        tools=[build_web_search_tool(config.search_context_size)],
        model_settings=ModelSettings(tool_choice="required"),
    )


def create_writer_agent(config: AppConfig, enable_media_verification: bool = False) -> Agent[AppContext]:
    """Build the report-synthesis agent with optional URL verification and output guardrails."""
    return Agent[AppContext](
        name="WriterAgent",
        instructions=(
            "You are a senior technical analyst. Synthesize the provided research notes into a cohesive, "
            "evidence-grounded Markdown report. Populate all fields of the ResearchReport schema accurately. "
            "Set verified=true on a citation only when verify_youtube_video confirmed it. Call "
            "verify_youtube_video only when a YouTube URL appears in the notes and requires confirmation."
        ),
        model=config.writer_model,
        tools=[verify_youtube_video] if enable_media_verification else [],
        output_type=ResearchReport,
        output_guardrails=[report_integrity_guardrail],
        model_settings=ModelSettings(tool_choice="auto"),
    )
