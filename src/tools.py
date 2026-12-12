"""Hosted search tools and async-safe custom function tools."""
import httpx
from agents import RunContextWrapper, WebSearchTool, function_tool
from config import ContextSize
from guardrails import youtube_host_only
from schemas import AppContext, MediaVerificationResult

OEMBED_ENDPOINT = "https://www.youtube.com/oembed"


def build_web_search_tool(context_size: ContextSize = "low") -> WebSearchTool:
    """Create a configured hosted WebSearchTool instance.

    Args:
        context_size: Context size passed to WebSearchTool ("low", "medium", "high").

    Returns:
        Configured WebSearchTool ready for attachment to an Agent.
    """
    return WebSearchTool(search_context_size=context_size)


@function_tool(timeout=12.0, timeout_behavior="error_as_result", tool_input_guardrails=[youtube_host_only])
async def verify_youtube_video(ctx: RunContextWrapper[AppContext], video_url: str) -> str:
    """Verify whether a public YouTube video exists and is embeddable via oEmbed.

    Call this tool only when a YouTube URL appears in research notes and requires
    existence confirmation before citation. Do not retry HTTP 401, 403, or 404.
    The outer 12 second tool timeout deliberately exceeds the HTTP timeout so
    transport errors surface as structured results instead of tool timeouts.

    Args:
        video_url: Full YouTube watch or share URL to check.

    Returns:
        JSON-encoded MediaVerificationResult with existence, status, and metadata.
    """
    base = {"video_url": video_url, "title": None, "author_name": None}
    try:
        async with httpx.AsyncClient(timeout=ctx.context.http_timeout_seconds) as client:
            resp = await client.get(OEMBED_ENDPOINT, params={"url": video_url, "format": "json"}, headers={"User-Agent": "agents-app-verifier/1.0"})
    except httpx.HTTPError as exc:
        return MediaVerificationResult(**base, exists=False, status_code=0, note=f"Verification failed: {exc!r}").model_dump_json()
    if resp.status_code == 200:
        payload = resp.json()
        return MediaVerificationResult(
            video_url=video_url,
            exists=True,
            status_code=200,
            title=payload.get("title"),
            author_name=payload.get("author_name"),
            note="Verified via YouTube oEmbed HTTP 200.",
        ).model_dump_json()
    note = "Video unavailable or private (404)." if resp.status_code == 404 else f"Video restricted or non-embeddable (HTTP {resp.status_code})."
    return MediaVerificationResult(**base, exists=False, status_code=resp.status_code, note=note).model_dump_json()
