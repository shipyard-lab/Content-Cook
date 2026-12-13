"""Public package surface for the modular research pipeline."""
from config import AppConfig, ContentLength, CourseOptions, Provider
from course_schemas import CoursePayload
from orchestrator import PipelineResult, ResearchPipeline
from outputs import OutputPaths, write_outputs
from providers import ProviderError, preflight
from runtime import PipelineError
from schemas import AppContext, ResearchDocument

__version__ = "0.3.0"
__all__ = ["AppConfig", "AppContext", "ContentLength", "CourseOptions", "CoursePayload", "OutputPaths", "PipelineError", "PipelineResult", "Provider", "ProviderError", "ResearchDocument", "ResearchPipeline", "preflight", "write_outputs"]