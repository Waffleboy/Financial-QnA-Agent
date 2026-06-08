# Financial QnA Agent

<!-- TODO: replace OWNER/REPO and the gist URL below once the public repo is created -->
![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)
![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/OWNER/GIST_ID/raw/coverage_badge.json)

A conversational agent that answers multi-turn numerical questions over real financial documents (earnings reports, 10-Ks) from the [ConvFinQA](https://github.com/czyssrs/ConvFinQA) benchmark. Built with [Pydantic AI](https://ai.pydantic.dev/) and served through a [Chainlit](https://chainlit.io/) chat UI.

> **The core idea: the LLM writes the math, a tool does the math.**
> Language models are unreliable at arithmetic but excellent at *reasoning about what to compute*. So the agent reads the document, works out which numbers to combine and how, and emits a plain Python expression like `(206588 - 181001) / 181001`. A sandboxed calculator tool (AST-based, no `eval()`) computes the exact result. The reasoning is fully LLM-driven and model-agnostic; only the final arithmetic is made deterministic - which is exactly where you want determinism in finance.
>
> See **[DESIGN.md](DESIGN.md)** for the full rationale, trade-offs, and a candid error analysis (spoiler: most "wrong" answers turned out to be wrong *reference labels*).

<table>
  <tr>
    <td align="center"><em>General QnA over documents</em></td>
    <td align="center"><em>Tool use: a calculator for math, and loading documents by name</em></td>
  </tr>
  <tr>
    <td width="55%" valign="middle"><img src="figures/general_qna.png" alt="General QnA" width="100%"></td>
    <td width="45%"><img src="figures/tool_use.png" alt="Tool Use" width="100%">
    <img src="figures/load_via_text.png" alt="Load docs via text" width="100%">
    </td>
  </tr>
</table>

Start a chat by clicking the gear icon to select a document, or just tell the agent which one to load.

## Highlights

- **LLM-first, tool-grounded reasoning** - the agent reasons in natural language and offloads every calculation to a calculator tool, so numbers are always precise and the agent stays decoupled from any dataset-specific format.
- **A real evaluation suite, not a single accuracy number** - gold-replay accuracy *plus* multi-turn conversational metrics: error-cascade rate, conversation survival (Kaplan-Meier style), per-turn accuracy, and an LLM-as-judge mode with simulated users and pass^k reliability scoring.
- **Secure by construction** - arithmetic is evaluated through a whitelisted AST walker, never `eval()`/`exec()`. Plus a rate-limiter and response guardrail as pre/post hooks.
- **Provider-agnostic & async** - hot-swap models (OpenAI, Anthropic, Azure, local) via one env var; the eval harness runs records concurrently.

## The dataset

[ConvFinQA](https://github.com/czyssrs/ConvFinQA) - ~3,900 conversations / ~14,000 questions of conversational numerical reasoning over real financial filings. It's deliberately messy, imperfect data (OCR noise, ambiguous units, some wrong reference answers) - much like the real world. See **[dataset.md](dataset.md)** for the structure, baselines, and known data-quality issues, and why they shaped the design.

## Results

On a representative sample across all question categories, the agent reaches **~78% execution accuracy** - for context, the published baselines on this benchmark are 68.9% (a retrieval + DSL-program model) and 89.4% (human experts). The more useful finding came from reading the failures by hand: a large share of "errors" are actually **wrong reference labels in the dataset**, and others are the agent deliberately asking a clarifying question rather than guessing. The [error analysis in DESIGN.md](DESIGN.md#eval--error-analysis) walks through concrete examples - and is arguably the most interesting part of the project.

## Folder Explanation

```
src/                            # Application source
├── app.py                      # Chainlit entry point
├── core/
│   ├── config.py               # Settings + model factory
│   └── logger.py               # Logging
├── agent/
│   ├── agent.py                # ConvFinQAAgent class
│   ├── prompts.py              # System prompts
│   ├── tools.py                # calculator(), safe_eval()
│   └── pre_post_hooks.py       # Pre/post hooks (guardrails, rate limiting)
└── data/
    └── loader.py               # DataLoader class

eval/                           # Evaluation suite
├── __main__.py                 # CLI entry point (python -m eval)
├── config.py                   # EvalConfig dataclass
├── extractors.py               # Numeric answer extraction + comparison
├── gold_runner.py              # Mode A: gold replay runner
├── metrics.py                  # Execution/conversation accuracy metrics
├── report.py                   # Console tables, JSON export, charts
├── scenario_runner.py          # Mode B: scenario simulation with pass^k
└── scenarios.py                # Conversation scenarios, user simulator, LLM judge

tests/                          # Unit & integration tests
├── conftest.py                 # Shared fixtures
├── test_agent.py
├── test_data_loader.py
├── test_loader.py
├── test_pre_post_hooks.py
├── test_prompts.py
├── test_tools.py
└── test_eval/                  # Eval-specific tests
    ├── test_extractors.py
    ├── test_gold_runner.py
    ├── test_metrics.py
    ├── test_report.py
    ├── test_scenario_runner.py
    └── test_scenarios.py

scripts/                        # Developer utilities
├── augment_data.py             # Pre-compute question categories to CSV
└── debug_interactive.py        # Interactive REPL for easy agent debugging

data/                           # Dataset files
├── convfinqa_dataset.json      # ConvFinQA dataset
└── question_categories.csv     # Pre-computed question categories - used for quicker lookups

eval_results/                   # Saved evaluation run outputs (Gitignored)
figures/                        # Diagrams and screenshots for READMEs
```

## Architecture

[View architecture diagram](figures/architecture.mmd) | [View evaluation diagram](figures/evaluation.mmd)

## How to Run

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (package manager)
- An LLM API key (OpenAI by default)
- The ConvFinQA dataset at `data/convfinqa_dataset.json`

### Environment Variables

Copy the `.env.example` to `.env` and fill in the template

### Docker (recommended)

```bash
docker compose up --build
```

The app will be available at `http://localhost:8000`.

### Local (without Docker)

```bash
./start_local.sh
```

### Running Tests

```bash
uv run pytest tests/ -v
```

### Linting and Type Checking

```bash
uv run ruff check src/ eval/ tests/
uv run ruff format --check src/ eval/ tests/
uv run mypy
```

## Evaluation

The agent model used during evals is controlled by the `MODEL` env var (or `.env` file) - the same setting the main app uses. There is no `--model` CLI flag; set it in the environment instead:

```bash
MODEL=gpt-4o uv run python -m eval --mode gold
MODEL=anthropic:claude-sonnet-4-5 uv run python -m eval --mode gold
```

For Mode B (scenario simulation), the **judge** and **user simulator** models are separate and configurable via CLI flags (`--judge-model`, `--simulator-model`), both defaulting to `openai:gpt-4o`.

### Mode A: Gold Replay (Accuracy)

Replays dev-set questions against the agent and compares to gold answers.

```bash
uv run python -m eval --mode gold                  # Full dev set
uv run python -m eval --mode gold --max-records 50  # Quick run
uv run python -m eval --mode gold --split dev       # Explicit split
uv run python -m eval --mode gold --structured-output

# this is my recommended as it balances speed with comprehensiveness.
# select up to 10 questions per category, run on those
uv run python -m eval --mode uniform-quick --samples-per-category 10
```

Metrics produced:

| Metric                             | What it measures                                                                                                                                                                                                                                                                                                                 |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Execution Accuracy**             | Fraction of individual turns where the predicted answer matches gold. The primary accuracy number. _Example: 45 of 50 turns match gold → 90%._                                                                                                                                                                                   |
| **Conversation Accuracy**          | Fraction of records where _every_ turn is correct. Stricter than execution accuracy; one wrong turn fails the whole record. _Example: 10 records, each with 4 turns. 8 records have all turns correct → 80%. Even if execution accuracy is 95%, one mistake per record tanks this._                                              |
| **Extraction Failures**            | Turns where no numeric answer could be parsed from the agent's response. These count as incorrect. _Example: agent replies "revenue increased significantly" instead of "12.5%" → extraction failure, scored as wrong._                                                                                                          |
| **Error Cascade Rate**             | When turn N is wrong, what fraction of all subsequent turns in that record are also wrong. Measures how much errors compound through a conversation. _Example: a 5-turn record where turn 2 is wrong and turns 3-5 are also wrong → cascade rate for that record is 3/3 = 100%._                                                 |
| **Avg First Error Turn**           | Mean turn position of the first mistake across records that have at least one error. Higher is better; errors start later. _Example: 3 records have errors, with first mistakes at turns 2, 4, and 3 → average first error turn = 3.0._                                                                                          |
| **Accuracy by Question Type**      | Execution accuracy broken down by operation category (pure_lookup, percentage/ratio, difference, addition, table_aggregation, etc.). _Example: pure_lookup 95%, difference 82%, percentage 78%, table_aggregation 70%._                                                                                                          |
| **Per-Turn Accuracy & Error Rate** | Accuracy and error rate at each turn position across all records. Shows whether later turns are harder. _Example: turn 1: 95% accuracy / 2% error, turn 2: 88% / 5%, turn 4: 72% / 12%._                                                                                                                                         |
| **Survival Rate**                  | Fraction of conversations still error-free _through_ turn N, plus the fraction that dropped out (first error) at each turn. Like a Kaplan-Meier curve for conversation correctness. _Example: 100 conversations. 95 survive turn 1, 82 survive turn 2, 70 survive turn 3. Drop-out: 5% at turn 1, 13% at turn 2, 12% at turn 3._ |

Results saved as JSON + optional charts (accuracy by question type, error rate by turn).

### Mode B: Scenario Simulation (Conversational Quality)

Simulates multi-turn conversations with LLM-driven user personas, judges with binary pass/fail.

Purpose: Without a golden dataset, multi-turn evaluation focuses on detecting conversational failure modes. Each failure mode is paired with a metric that catches it:

| Failure Mode          | Description                                                              | Detecting Metric          |
| --------------------- | ------------------------------------------------------------------------ | ------------------------- |
| Context Drift         | Agent gradually loses track of the conversation topic                    | Conversation Relevancy    |
| Knowledge Attrition   | Agent forgets facts established in earlier turns                         | Knowledge Retention       |
| Contradictions        | Agent gives answers that conflict with its own prior responses           | Consistency               |
| Infinite Loops        | Agent repeats the same response or gets stuck in a cycle                 | Repetition Loop Detection |
| Role Drift            | Agent breaks character or ignores system instructions                    | Role Adherence            |
| False Task Completion | Agent claims to have answered but hasn't actually addressed the question | Task Completion           |

```bash
uv run python -m eval --mode scenarios                              # All scenarios
uv run python -m eval --mode scenarios --tag adversarial            # Adversarial only
uv run python -m eval --mode scenarios --pass-k 5                   # Reliability testing
uv run python -m eval --mode scenarios --max-scenarios 5            # Budget guard
uv run python -m eval --mode scenarios --judge-model anthropic:claude-sonnet-4-5
```

Windowed criteria (`knowledge_retention`, `consistency`, `repetition_loop`) evaluate the last N **turns** (default 6, configurable via `--judge-window`).

Add/remove scenarios in `eval/scenarios.py`. Use tags to organize them.

### Both Modes

```bash
uv run python -m eval --mode full --pass-k 3
```

Results saved to `eval_results/<timestamp>/`.
