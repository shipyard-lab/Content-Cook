"""Public package surface for the modular research pipeline."""
from config import AppConfig, ContentLength, Provider
from orchestrator import ResearchPipeline
from outputs import write_outputs
from providers import ProviderError, preflight
from runtime import PipelineError
from schemas import AppContext, ResearchDocument

__version__ = "0.2.0"
__all__ = ["AppConfig", "AppContext", "ContentLength", "PipelineError", "Provider", "ProviderError", "ResearchDocument", "ResearchPipeline", "preflight", "write_outputs"]