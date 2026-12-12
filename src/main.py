"""CLI entry point: python -m agents_app.main "your research question"."""
import argparse
import asyncio
import logging
import os
import sys
from uuid import uuid4
from config import AppConfig
from orchestrator import PipelineError, ResearchPipeline
from schemas import AppContext, ResearchReport


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional argument vector; defaults to sys.argv[1:].

    Returns:
        Populated argparse namespace.
    """
    parser = argparse.ArgumentParser(prog="agents_app", description="Run the modular research pipeline.")
    parser.add_argument("query", help="Research question to investigate.")
    parser.add_argument("--locale", default="en-US", help="Locale hint for search customization.")
    parser.add_argument("--lenient", action="store_true", help="Do not require verified YouTube citations.")
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable lifecycle logging.")
    return parser.parse_args(argv)


def render(report: ResearchReport) -> str:
    """Format a report as human-readable Markdown text."""
    refs = "\n".join(f"- [{'verified' if c.verified else 'unverified'}] {c.title}: {c.url}" for c in report.citations)
    follow_ups = "\n".join(f"- {q}" for q in report.follow_up_questions)
    return f"{report.short_summary}\n\n{report.markdown_report}\n\n## Citations\n{refs}\n\n## Follow-up questions\n{follow_ups}"


async def run_cli(args: argparse.Namespace) -> ResearchReport:
    """Build the pipeline from CLI arguments and execute it once."""
    config = AppConfig()
    context = AppContext(
        request_id=uuid4().hex[:8],
        user_locale=args.locale,
        strict_verification=not args.lenient,
        http_timeout_seconds=config.http_timeout_seconds,
    )
    return await ResearchPipeline(config).run(args.query, context)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(run_cli(args))
    except PipelineError as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1
    print(report.model_dump_json(indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
