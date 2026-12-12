# Content-Cook (`agents-app`)

A modular, multi-agent topic-to-subtopic research pipeline built on the **OpenAI Agents SDK**. Given a broad topic, the pipeline decomposes it into distinct subtopics, executes budgeted web-retrieval and gap-filling research loops using DuckDuckGo and Trafilatura, and synthesizes the findings into structured **JSON** and **Markdown** deliverables.

It supports both hosted **OpenAI** models and local **Ollama** daemons out of the box.

---

## Architecture & Pipeline Overview

The workflow is orchestrated asynchronously by `ResearchPipeline` (`src/agents_app/orchestrator.py`) across three specialized, tool-free agents (`src/agents_app/agents_factory.py`):

1. **Topic Exploration (`TopicExplorer`)**: Breaks the user's input topic into a structured `TopicOutline` containing non-overlapping subtopics ordered from foundational to advanced, complete with search queries.
2. **Budgeted Subtopic Research (`SubtopicResearcher` + `SubtopicAnalyst`)**:
   - Executes concurrent DuckDuckGo searches (`WebRetriever`) and extracts clean article text via `trafilatura` (with YouTube oEmbed verification).
   - Enforces strict per-source and per-round character budgets so prompts fit comfortably within local LLM context windows.
   - Runs an iterative gap-filling loop: if `SubtopicAnalyst` marks `sufficient=False`, it executes follow-up queries up to `max_rounds`.
3. **Document Synthesis (`SynthesisWriter`)**: Merges all subtopic digests into a cohesive `SynthesisDraft` (title, overview, conclusion, and 3 follow-up questions) protected by an output integrity guardrail (`synthesis_integrity_guardrail`).
4. **Export (`outputs.py`)**: Writes side-by-side `.json` (`ResearchDocument`) and `.md` files into the target output directory.

### Project Structure

```text
├── pyproject.toml                  # Poetry build & dependency configuration
└── src/
    └── agents_app/
        ├── __init__.py             # Public package exports
        ├── agents_factory.py       # Explorer, Analyst, and Writer agent constructors
        ├── config.py               # AppConfig, Provider enum, and LengthProfile presets
        ├── guardrails.py           # Output validation guardrails & lifecycle hooks
        ├── main.py                 # CLI entry point & argparse definitions
        ├── orchestrator.py         # End-to-end async pipeline execution
        ├── outputs.py              # Markdown renderer & JSON/MD file writer
        ├── providers.py            # OpenAI vs. Ollama client wiring & preflight checks
        ├── researcher.py           # Per-subtopic iterative gather -> analyse loop
        ├── retrieval.py            # DuckDuckGo search, Trafilatura extraction, YouTube oEmbed
        ├── runtime.py              # Shared AgentRunner, turn limits, & fallback error handlers
        └── schemas.py              # Pydantic models for structured outputs & final JSON
```

---

## Installation & Setup

### Prerequisites
- **Python**: `>=3.11, <4.0`
- **Poetry**: `>=2.0.0`

### 1. Install Dependencies
```bash
poetry install
```

### 2. Configure an LLM Provider

#### Option A: OpenAI (Default)
Set your OpenAI API key in your environment:
```bash
export OPENAI_API_KEY="sk-..."
```
- **Default Models**: `gpt-4o-mini` (Explorer & Analyst), `gpt-4o` (Writer).
- **Tracing**: Enabled automatically for OpenAI runs.

#### Option B: Local Ollama
1. Pull your desired model (defaults to `llama3.1:8b` for all roles):
   ```bash
   ollama pull llama3.1:8b
   ```
2. Start the Ollama server. For `long` or `extra_long` profiles, increase the context length since Ollama ignores per-request context sizes on its OpenAI-compatible endpoint:
   ```bash
   OLLAMA_CONTEXT_LENGTH=16384 ollama serve
   ```
- **Tracing**: Automatically disabled for local Ollama runs.

---

## CLI Usage Instructions

You can invoke the CLI either via the Poetry script entry point (`agents-app`) or as a Python module (`python -m agents_app.main`).

### Synopsis
```bash
poetry run agents-app [OPTIONS] TOPIC
# or
poetry run python -m agents_app.main [OPTIONS] TOPIC
```

### Arguments & Flags

| Argument / Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `topic` | `str` (Positional) | *Required* | The main subject or question to research. |
| `-l`, `--length` | `str` | `medium` | Controls research depth, source budgets, and target word counts. Accepts `short`, `medium`, `long`, `extra_long` (plus aliases like `brief`, `standard`, `xl`, `extra long`, `extra-long`). |
| `--provider` | `{openai,ollama}` | `openai` | Selects the LLM backend provider. |
| `--model` | `str` | *Provider default* | Overrides the model name for **all three roles** (Explorer, Analyst, Writer). Defaults to `gpt-4o-mini`/`gpt-4o` for OpenAI, or `llama3.1:8b` for Ollama. |
| `--ollama-url` | `str` | `http://localhost:11434` | Base URL of the Ollama daemon. Falls back to the `OLLAMA_HOST` environment variable if unset. |
| `--out-dir` | `str` | `output` | Directory where the timestamped `.json` and `.md` output files are saved. |
| `--concurrency` | `int` | `3` (OpenAI)<br>`1` (Ollama) | Maximum number of subtopics researched in parallel. Defaults to `1` on Ollama to avoid saturating a single local GPU. |
| `--locale` | `str` | `en-US` | Locale hint (e.g., `en-US`, `en-GB`) used to localize DuckDuckGo search regions. |
| `-v`, `--verbose` | Flag | `False` | Enables `INFO`-level lifecycle logging (agent start/end events, research rounds, and warnings). |
| `-h`, `--help` | Flag | — | Show the CLI help message and exit. |

---

## Content Length Profiles

The `--length` flag maps to predefined `LengthProfile` budgets in `src/agents_app/config.py`:

| Profile | Accepted Aliases | Subtopics | Words / Subtopic | Overview Words | Max Rounds | Queries / Round | Sources / Round | Chars / Source | Chars / Round |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`short`** | `brief` | 3 | 120 | 80 | 1 | 2 | 2 | 2,500 | 4,000 |
| **`medium`** | `normal`, `standard`, `default` | 5 | 250 | 150 | 2 | 2 | 3 | 3,500 | 8,000 |
| **`long`** | — | 7 | 450 | 250 | 2 | 3 | 4 | 4,500 | 12,000 |
| **`extra_long`** | `xl`, `extralong`, `extra`, `very_long`, `extra long` | 10 | 800 | 400 | 3 | 3 | 5 | 5,000 | 16,000 |

*(Note: Conclusion target word count is automatically set to half of `Overview Words`.)*

---

## Usage Examples

### 1. Quick Research with OpenAI (Short Profile)
```bash
export OPENAI_API_KEY="sk-..."
poetry run agents-app "Solid-state batteries" --length short --out-dir ./output
```

### 2. Deep-Dive Research with Local Ollama (Extra Long Profile + Verbose Logs)
```bash
poetry run agents-app "Solid-state batteries" \
  --provider ollama \
  --model llama3.1:8b \
  --length extra_long \
  --verbose
```

### 3. Custom Remote Ollama Host & Concurrency
```bash
poetry run agents-app "Distributed consensus algorithms" \
  --provider ollama \
  --ollama-url http://192.168.1.50:11434 \
  --model qwen2.5:14b \
  --concurrency 2 \
  --locale en-GB
```

### 4. Single Model Override on OpenAI
```bash
poetry run agents-app "Quantum error correction" \
  --provider openai \
  --model gpt-4o \
  --length long
```

---

## Outputs & Exit Codes

### Generated Files
Upon completion, two files are written to `--out-dir` using the naming pattern `<slugified-topic>-<length>-<YYYYMMDD-HHMMSS>.{json,md}`:
- **`.json`**: Complete serialized `ResearchDocument` containing metadata, model configurations, run statistics (`RunStats`), section summaries, key points, Markdown bodies, and source verification flags.
- **`.md`**: Human-readable report featuring a metadata header block, overview, numbered subtopic sections with inline `[n]` citations, bulleted key takeaways, source links, conclusion, and follow-up questions.

### Process Exit Codes
- `0`: Pipeline completed successfully and both files were written.
- `1`: Preflight check failed (`ProviderError`, such as a missing `OPENAI_API_KEY`, unreachable Ollama server, or unpulled model) or a fatal pipeline error occurred (`PipelineError`, such as zero sources retrieved across all subtopics).
- `130`: Execution interrupted by user (`KeyboardInterrupt` / `Ctrl+C`).