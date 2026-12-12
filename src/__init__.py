"""Public package surface for the modular research pipeline."""
from config import AppConfig, build_run_config
from orchestrator import PipelineError, ResearchPipeline
from schemas import AppContext, ResearchReport, WebSearchPlan

__version__ = "0.1.0"
__all__ = ["AppConfig", "AppContext", "PipelineError", "ResearchPipeline", "ResearchReport", "WebSearchPlan", "build_run_config"]
