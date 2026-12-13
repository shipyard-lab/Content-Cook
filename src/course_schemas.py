"""Course payload (Zod courseSchema mirror), strict LLM drafts, and deterministic cleaning helpers."""
import re
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator
from config import Level

MIN_QUIZ, MAX_QUIZ, QUIZ_OPTIONS = 3, 6, 4
MIN_LESSON_WORDS, MIN_DESCRIPTION_WORDS, MIN_LIST_ITEMS = 20, 15, 3


def parse_int(value: Any, default: int | None) -> int | None:
    """Replicate the Zod transform: null, undefined, or "" yield the default; otherwise JavaScript
    parseInt semantics apply (leading integer wins) and NaN yields the default.

    Args:
        value: Raw number, string, or None.
        default: Value used when nothing parses.

    Returns:
        Parsed integer or the default.
    """
    if value is None or value == "":
        return default
    match = re.match(r"\s*[+-]?\d+", str(value))
    return int(match.group()) if match else default


class CoursePayload(BaseModel):
    """Exact Pydantic mirror of the Zod courseSchema; unknown keys are rejected.

    Field order, optionality, and union types follow the Zod definition. The two
    transformed fields are normalized here the same way Zod does it: display_order
    becomes an int or None, points becomes an int defaulting to 0.
    """

    model_config = ConfigDict(extra="forbid")

    title: str
    author: str | None = None
    description: str | None = None
    lessons: list[Any] | str | None = None
    outcomes: list[Any] | str | None = None
    requirements: list[Any] | str | None = None
    level: str | None = None
    duration: str | None = None
    logo: str | None = None
    assessment: list[Any] | dict[str, Any] | str | None = None
    tasks: list[Any] | str | None = None
    skills: list[Any] | str | None = None
    display_order: int | None = None
    course_content_note: str | None = None
    quiz: list[Any] | dict[str, Any] | str | None = None
    points: int = 0

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        """Mirror .min(1): the title must be non-empty after trimming."""
        if not value.strip():
            raise ValueError("Title cannot be empty")
        return value.strip()

    @field_validator("display_order", mode="before")
    @classmethod
    def transform_display_order(cls, value: Any) -> int | None:
        """Mirror the Zod display_order transform."""
        return parse_int(value, None)

    @field_validator("points", mode="before")
    @classmethod
    def transform_points(cls, value: Any) -> int:
        """Mirror the Zod points transform."""
        return parse_int(value, 0) or 0


class QuizQuestion(BaseModel):
    """One multiple-choice question authored by the lesson agent."""

    question: str = Field(description="Question text.")
    options: list[str] = Field(description="Exactly four distinct answer options.")
    answer_index: int = Field(description="Zero-based index of the correct option.")
    explanation: str = Field(description="One sentence explaining the correct answer.")


class LessonTask(BaseModel):
    """One hands-on task with a verifiable answer."""

    title: str = Field(description="Short task title.")
    instructions: str = Field(description="What the learner must do.")
    steps: list[str] = Field(description="Ordered steps to complete the task.")
    flag: str = Field(description="Exact answer or flag proving completion; empty string when none.")


class LessonDraft(BaseModel):
    """Structured output returned by the lesson agent for one section."""

    content_markdown: str = Field(description="Polished lesson body in Markdown, faithful to the notes, preserving [n] citations.")
    duration_minutes: int = Field(description="Realistic study time in minutes.")
    mandatory: bool = Field(description="True for core lessons, false for optional deep dives.")
    quiz: list[QuizQuestion] = Field(description="Three to six multiple-choice questions.")
    tasks: list[LessonTask] = Field(description="One or two hands-on tasks for practical lessons; otherwise empty.")


class CourseMeta(BaseModel):
    """Structured output returned by the course metadata agent."""

    title: str = Field(description="Learner-facing course title.")
    description: str = Field(description="Two to four sentence course description.")
    level: Level = Field(description="Beginner, Intermediate, or Advanced.")
    outcomes: list[str] = Field(description="Measurable learning outcomes starting with an action verb.")
    requirements: list[str] = Field(description="Prerequisites; empty when none.")
    skills: list[str] = Field(description="Concrete skills the learner gains.")


def clean_lines(items: list[str]) -> list[str]:
    """Strip, drop blanks, and de-duplicate while preserving order."""
    return list(dict.fromkeys(i.strip() for i in items if i.strip()))


def clean_quiz(questions: list[QuizQuestion]) -> list[QuizQuestion]:
    """Keep only well-formed questions: four distinct options and an in-range answer index.

    Args:
        questions: Raw questions from the lesson agent.

    Returns:
        At most MAX_QUIZ valid, whitespace-normalized questions.
    """
    kept = []
    for q in questions:
        options = clean_lines(q.options)
        if q.question.strip() and len(q.options) == len(options) == QUIZ_OPTIONS and 0 <= q.answer_index < QUIZ_OPTIONS:
            kept.append(QuizQuestion(question=q.question.strip(), options=options, answer_index=q.answer_index, explanation=q.explanation.strip()))
    return kept[:MAX_QUIZ]


def clean_tasks(tasks: list[LessonTask]) -> list[LessonTask]:
    """Drop tasks lacking a title or instructions and normalize their steps."""
    return [LessonTask(title=t.title.strip(), instructions=t.instructions.strip(), steps=clean_lines(t.steps), flag=t.flag.strip()) for t in tasks if t.title.strip() and t.instructions.strip()]


def meta_issues(meta: CourseMeta) -> list[str]:
    """List problems that make course metadata unacceptable (empty means valid)."""
    issues = [] if meta.title.strip() else ["title is blank"]
    if len(meta.description.split()) < MIN_DESCRIPTION_WORDS:
        issues.append(f"description needs at least {MIN_DESCRIPTION_WORDS} words")
    issues += [f"{name} needs at least {MIN_LIST_ITEMS} distinct items" for name in ("outcomes", "skills") if len(clean_lines(getattr(meta, name))) < MIN_LIST_ITEMS]
    return issues


def lesson_issues(draft: LessonDraft) -> list[str]:
    """List problems that make a lesson draft unacceptable (empty means valid)."""
    issues = [] if len(draft.content_markdown.split()) >= MIN_LESSON_WORDS else [f"content_markdown needs at least {MIN_LESSON_WORDS} words"]
    if len(clean_quiz(draft.quiz)) < MIN_QUIZ:
        issues.append(f"provide {MIN_QUIZ} to {MAX_QUIZ} quiz questions, each with exactly {QUIZ_OPTIONS} distinct non-empty options and an in-range zero-based answer_index")
    return issues