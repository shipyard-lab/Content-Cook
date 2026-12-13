"""Markdown rendering and local JSON/Markdown file output."""
import re
from datetime import datetime
from pathlib import Path
from typing import NamedTuple
from course_schemas import CoursePayload
from schemas import ResearchDocument


class OutputPaths(NamedTuple):
    """Locations of the written files (course is None when not generated)."""

    json: Path
    markdown: Path
    course: Path | None


def slugify(text: str) -> str:
    """Convert free text into a filesystem-safe slug of at most 60 characters."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60].strip("-") or "research"


def render_markdown(doc: ResearchDocument) -> str:
    """Render the combined document as readable Markdown.

    Args:
        doc: Generalised research document.

    Returns:
        Markdown text with overview, numbered sections, sources, and follow-ups.
    """
    s = doc.stats
    parts = [
        f"# {doc.title}\n\n> Topic: {doc.topic} | Length: {doc.length} | Sections: {s.subtopic_count} | Sources: {s.source_count} | Words: {s.word_count} | Generated: {doc.generated_at}",
        f"## Overview\n\n{doc.overview}",
    ]
    for i, sec in enumerate(doc.sections, 1):
        block = f"## {i}. {sec.title}\n\n" + (f"_{sec.summary}_\n\n" if sec.summary else "") + sec.markdown
        if sec.key_points:
            block += "\n\n**Key points**\n\n" + "\n".join(f"- {p}" for p in sec.key_points)
        if sec.sources:
            block += "\n\n**Sources**\n\n" + "\n".join(f"{n}. [{c.title}]({c.url})" + ("" if c.verified else " (unverified)") for n, c in enumerate(sec.sources, 1))
        parts.append(block)
    if doc.conclusion:
        parts.append(f"## Conclusion\n\n{doc.conclusion}")
    if doc.follow_up_questions:
        parts.append("## Follow-up questions\n\n" + "\n".join(f"- {q}" for q in doc.follow_up_questions))
    return "\n\n".join(parts) + "\n"


def write_outputs(doc: ResearchDocument, out_dir: Path, course: CoursePayload | None = None) -> OutputPaths:
    """Write the JSON and Markdown renderings, plus the course payload when present.

    Args:
        doc: Generalised research document.
        out_dir: Target directory, created when missing.
        course: Optional course-schema payload written as <stem>.course.json.

    Returns:
        OutputPaths of the written files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{slugify(doc.topic)}-{doc.length}-{datetime.now():%Y%m%d-%H%M%S}"
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    json_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(doc), encoding="utf-8")
    course_path = out_dir / f"{stem}.course.json" if course else None
    if course_path:
        course_path.write_text(course.model_dump_json(indent=2), encoding="utf-8")
    return OutputPaths(json_path, md_path, course_path)