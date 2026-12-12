"""Modular specialist Agent constructors (provider-agnostic, tool-free, strict structured output)."""
from agents import Agent, ModelSettings
from config import AppConfig
from guardrails import synthesis_integrity_guardrail
from providers import build_model
from schemas import AppContext, SubtopicFinding, SynthesisDraft, TopicOutline


def create_explorer_agent(config: AppConfig) -> Agent[AppContext]:
    """Build the agent that splits a topic into researchable subtopics."""
    return Agent[AppContext](
        name="TopicExplorer",
        instructions=(
            "You are a research topic explorer. Break the given topic into distinct, non-overlapping subtopics "
            "that together cover it comprehensively, ordered from foundational to advanced. For each subtopic give "
            "a one-sentence rationale and concrete web search queries of under twelve words each."
        ),
        model=build_model(config, config.planner_model),
        model_settings=ModelSettings(temperature=config.temperature),
        output_type=TopicOutline,
    )


def create_analyst_agent(config: AppConfig) -> Agent[AppContext]:
    """Build the agent that digests numbered sources into a cited subtopic section."""
    return Agent[AppContext](
        name="SubtopicAnalyst",
        instructions=(
            "You are a research analyst. Using ONLY the numbered sources provided, write the subtopic section as "
            "factual, specific, neutral Markdown paragraphs and bullets without headings. Cite supporting sources "
            "inline as [n] using the given numbers; never invent sources or facts. When a previous draft is supplied, "
            "revise and extend it with the new evidence and keep its citations. Stay close to the requested word "
            "count. Set sufficient=true when the section is well supported; otherwise set it false and list up to "
            "three specific search queries that would close the remaining gaps."
        ),
        model=build_model(config, config.analyst_model),
        model_settings=ModelSettings(temperature=config.temperature),
        output_type=SubtopicFinding,
    )


def create_writer_agent(config: AppConfig) -> Agent[AppContext]:
    """Build the agent that combines subtopic digests into the document frame."""
    return Agent[AppContext](
        name="SynthesisWriter",
        instructions=(
            "You are a senior editor. From the digests of every researched subtopic, write a descriptive title, an "
            "overview that frames the topic and previews the subtopics, a conclusion that connects them, and exactly "
            "three follow-up questions. Use only the material provided."
        ),
        model=build_model(config, config.writer_model),
        model_settings=ModelSettings(temperature=config.temperature),
        output_type=SynthesisDraft,
        output_guardrails=[synthesis_integrity_guardrail],
    )