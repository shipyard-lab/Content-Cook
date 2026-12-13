"""CLI entry point: python -m main "topic" --length long --provider ollama."""
import argparse
import asyncio
import logging
import sys
from pathlib import Path
from uuid import uuid4
from config import AppConfig, ContentLength, CourseOptions, Provider
from orchestrator import ResearchPipeline
from outputs import OutputPaths, write_outputs
from providers import ProviderError, preflight
from runtime import PipelineError
from schemas import AppContext


def _length(value: str) -> ContentLength:
    """argparse adapter turning ContentLength.parse errors into usage errors."""
    try:
        return ContentLength.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional argument vector; defaults to sys.argv[1:].

    Returns:
        Populated argparse namespace.
    """
    parser = argparse.ArgumentParser(prog="agents_app", description="Research a topic and its subtopics into JSON and Markdown files.")
    parser.add_argument("topic", help="Topic to research.")
    parser.add_argument("-l", "--length", type=_length, default=ContentLength.MEDIUM, help="short | medium | long | extra_long (also 'extra long', 'xl').")
    parser.add_argument("--provider", choices=[p.value for p in Provider], default=Provider.OPENAI.value, help="LLM backend.")
    parser.add_argument("--model", help="Model name applied to every role (default depends on provider).")
    parser.add_argument("--ollama-url", help="Ollama base URL (default: OLLAMA_HOST or http://localhost:11434).")
    parser.add_argument("--out-dir", default="output", help="Directory for the JSON and Markdown files.")
    parser.add_argument("--concurrency", type=int, help="Parallel subtopic runs (default: 3 OpenAI, 1 Ollama).")
    parser.add_argument("--no-course", action="store_true", help="Skip molding the output into the course schema.")
    parser.add_argument("--level", type=str.title, choices=["Beginner", "Intermediate", "Advanced"], help="Force the course level (default: agent decides).")
    parser.add_argument("--author", help="Course author.")
    parser.add_argument("--logo", help="Course logo URL or path.")
    parser.add_argument("--display-order", type=int, help="Course display_order.")
    parser.add_argument("--points", type=int, default=0, help="Course points (default 0).")
    parser.add_argument("--locale", default="en-US", help="Locale hint for search customization.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable lifecycle logging.")
    return parser.parse_args(argv)


async def run_cli(args: argparse.Namespace) -> OutputPaths:
    """Build the config, validate the provider, run the pipeline, and write all outputs."""
    optional = {"ollama_host": args.ollama_url, "max_concurrency": args.concurrency}
    course = CourseOptions(author=args.author, level=args.level, logo=args.logo, display_order=args.display_order, points=args.points)
    config = AppConfig.create(Provider(args.provider), args.model, length=args.length, output_dir=Path(args.out_dir), course=course, enable_course=not args.no_course, **{k: v for k, v in optional.items() if v is not None})
    await preflight(config)
    result = await ResearchPipeline(config).run(args.topic, AppContext(request_id=uuid4().hex[:8], user_locale=args.locale))
    stats = result.document.stats
    print(f"{stats.subtopic_count} sections, {stats.source_count} sources, {stats.word_count} words in {stats.elapsed_seconds}s")
    return write_outputs(result.document, config.output_dir, result.course)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    try:
        paths = asyncio.run(run_cli(args))
    except (PipelineError, ProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(f"JSON:     {paths.json}\nMarkdown: {paths.markdown}" + (f"\nCourse:   {paths.course}" if paths.course else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())