# Design Notes: A Financial QnA Agent

This document covers the *what, why, and how* of the agent - the engineering decisions, the trade-offs behind them, and an honest evaluation of where it works and where it doesn't. It's written for anyone curious about how to build a reliable, tool-using LLM agent for numerical reasoning over real documents.

The headline decision, since it's the one that shapes everything else: **the LLM does the reasoning, a calculator tool does the arithmetic, and the agent never touches a domain-specific DSL.** More on that below.

## Approach

The brief - a conversational agent that answers numerical questions over financial documents - is wide open. You could build something bare-bones in an afternoon, or a full production system with security, observability, and horizontal scale. I aimed for the latter in *architecture* while staying pragmatic about scope: build the things that demonstrate how a real system would be put together, and make the rest easy to extend rather than gold-plating it up front.

I started by exploring the dataset (`exploration/`) to confirm the distribution of question types and categorise them, so I could target the agent's weak spots later. I used an LLM to discover the broad categories, then a cheap keyword-based classifier to sort every question - running an LLM over all ~14k questions just to label them would be needless cost when a deterministic classifier does the job.

From there I built it feature by feature, iterating on the evaluation results.

## Design Decisions and Justifications

### Why the agent writes math, not a DSL

This is the most important design decision, so it goes first.

ConvFinQA ships a domain-specific language for its reference programs - operations like `add(3, 425)`, `subtract(x, y)`, `divide(#0, z)`, where `#0` references the result of a prior step. A tempting approach is to train or prompt the agent to **emit this DSL directly**, then execute it. Several published baselines do exactly that.

I deliberately didn't. Coupling the agent to a dataset-specific DSL is brittle: it ties your model to one benchmark's notation, it's hard for the model to get right (the paper's own error analysis shows models frequently deduce the wrong program), and it doesn't generalise to the next dataset or the real world.

Instead, the division of labour is:

- **The LLM does all the reasoning** - reading the table, resolving "that value from the previous turn," figuring out which two numbers to subtract and in what order - and expresses the arithmetic as a **plain Python math expression**, e.g. `(206588 - 181001) / 181001`.
- **A calculator tool does the arithmetic**, deterministically and exactly. Under the hood, `safe_eval()` parses the expression with Python's `ast` module against a strict whitelist of operators and functions - no `eval()`/`exec()`, so there's no code-injection surface.

The LLM never knows the DSL exists. On the evaluation side, the harness extracts the number from the agent's natural-language answer and compares it to the dataset's pre-computed `executed_answer` with numeric tolerance - the eval bridges the gap so the agent doesn't have to.

**Why this is the robust choice.** LLMs are unreliable at mental arithmetic but excellent at *deciding what to compute*. So you let them do the part they're good at (reasoning) and hand the part they're bad at (calculation) to a deterministic tool. This is the standard, well-proven tool-use / function-calling pattern, and it's the opposite of hard-coding logic: the *reasoning* is fully LLM-driven and model-agnostic; only the *execution* of the final arithmetic is deterministic, which is exactly where you want determinism in a financial setting. Swap the model and nothing else changes.

### Core Architecture

| Aspect          | Choice                                                                   | Rationale                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| --------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Agent framework | pydantic-ai                                                              | Arguably the biggest decision to explain. The usual choices are: **(1)** LangGraph, **(2)** Pydantic AI, **(3)** roll your own custom harness with the raw SDK (e.g. a LiteLLM layer). <br><br> I went with Pydantic AI because: <br><br> **LangGraph is overkill here.** It's built for multi-agent orchestration: defining nodes, edges, state schemas, and graph compilation. That complexity pays off when you have agents handing off to each other, but this is a single-agent QA loop: user asks a question, agent optionally calls a calculator, returns an answer. There's no multi-agent routing, no conditional branching, no parallel agent execution. I'd be defining a single-node graph that does exactly what a Pydantic AI agent does in 10 lines. <br><br> **Pydantic AI is the right level of abstraction.** It's a much thinner layer that provides everything this needs and more: typed dependencies (`AgentDeps`), decorator-based tool registration, native streaming, and built-in instrumentation. It integrates cleanly with every major model provider, has first-class Pydantic typing throughout, and lets you use `BaseSettings` without extra plumbing. <br><br> **When LangGraph would win:** if this grew into a system with a retrieval agent, a verification agent, and a summarization agent all coordinating, its graph primitives would start to earn their keep. But for a single focused QA agent with tool use, Pydantic AI wins by miles. |
| LLM routing     | Pydantic AI auto-selection with native/Azure support                     | Pydantic AI works like LiteLLM: specify the model by name (e.g. `openai:gpt-4o`, `anthropic:claude-sonnet-4-5`) and it switches provider and loads the correct API key from env vars automatically. It also supports Azure and local models (Ollama/vLLM) with OpenAI-compatible responses without much extra configuration, so I went with this rather than adding LiteLLM as a separate dependency.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Frontend        | Chainlit                                                                 | A full React + FastAPI frontend would be the production answer, but it's more moving parts than this demo needs. Chainlit was the fastest path to a working UI with token streaming, tool-call display, and a settings panel for record selection - which is exactly what's needed to *show the agent thinking* (you can watch it call the calculator). I explored Pydantic AI's built-in UI first but it lacked the customizability I wanted.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Calculator      | AST-based `safe_eval()`                                                  | Parses expressions into an AST and walks it with a whitelist of operators (`+−×÷^`) and functions (`abs`, `round`, `min`, `max`). No `eval()`/`exec()`, even though that's the quick route - executing model-generated strings is a code-injection waiting to happen. This prevents injection while supporting all the arithmetic the agent needs, with minimal code.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Prompt strategy | Builder pattern + few-shot examples (from the train dataset)             | Prompting is a discipline of its own here. The key considerations were: <br><br> **1. Context formatting:** The dataset has pretext, posttext, and tables. How do you format this most effectively for LLMs? Tables should be converted to markdown, which has been shown to be easiest for LLMs to parse. I then sandwich them between the pre and post text for natural reading order. <br><br> **2. Modularity:** The components of the prompt should be modular and overridable so I can easily configure extra/fewer rules as needed. This also enhances readability. <br><br> **3. Examples:** Including few-shot learning examples has been shown to dramatically improve performance. But how many? Full examples? The representation affects token costs and accuracy (context bloat). <br><br> I went with the `PromptBuilder` approach with a set of good defaults. It composes role, rules, style, and extras independently so prompts are extensible without string surgery. 8 core rules enforce calculator use, single-answer responses, unit consistency, and document grounding. I analysed the train dataset and chose to implement 3 worked few-shot examples which cover all 8 question categories (pure_lookup, difference, percentage/ratio, addition, division, multiplication, multi_op, comparison). Token cost vs accuracy tradeoff: more examples are verbose but significantly improve first-turn accuracy. This is the best tradeoff in my opinion.                                                                                |
| Pre/post hooks  | Middleware pipeline                                                      | From experience, it's always good to have the option to interject pre or post LLM call. This is especially useful for things like guardrails, rate limiting, logging, etc. <br><br>Pre-hooks transform the message before the LLM call; post-hooks transform the response after. Pipeline is fault-tolerant: individual hook failures are logged and skipped, except intentional control flow. See the Security section below for the hooks implemented.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Security        | AST calculator + rate limiter + response guardrail + pinned dependencies | Three layers: <br><br> **1. AST-based calculator** (see above). No `eval()`/`exec()`, prevents code injection. <br><br> **2. Rate limiter** (pre-hook): Sliding-window rate limiter, thread-safe via `threading.Lock`, tracking request timestamps and raising `RateLimitExceededError` when the limit is hit. Prevents runaway costs from accidental loops or abuse. In a full FastAPI deployment I'd reach for `slowapi`/Redis; for this single-process app the in-memory version is sufficient. <br><br> **3. Guardrails** (post-hook): Detects empty or truncated responses that indicate a content filter was triggered upstream, and returns a safe fallback message instead of silently passing through a blank response. <br><br> **4. Pinned dependency versions**: a basic supply-chain precaution.<br><br>Some of this is more than a demo strictly needs - but these are cheap to implement up front and expensive to retrofit later, so they're the kind of thing I include by instinct.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Data layer      | In-memory `DataLoader`                                                   | This is another big one. I chose a simple in memory abstraction as the dataset is only ~3k records. Trivially fits in memory even with a dictionary index. This class provides plenty of nice functions to load rows for the agent, as well as get golden answers for the eval suite. `_split_index` and `_records_by_category` provide O(1) lookups by split and category. No database overhead for a read-only dataset. Tradeoff: doubles memory with the mapping index, but negligible at this scale.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Observability   | Langfuse via pydantic-ai `instrument=True`                               | No reason to reimplement the wheel. Uses Langfuse's SDK integration rather than their API manually. Traces every agent run automatically.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

**Known Limitation**: Global Agent state. Currently, the `Agent` is constructed at import time (along with `get_settings()` and `get_model()`), meaning all `ConvFinQAAgent` instances share a single underlying agent with the same model configuration.

This prevents running comparisons between different models (e.g. GPT-4o vs Claude) in the same process, and freezes settings at first import. It's fine for a single-model prototype, but in production the agent should be constructed per-instance via a factory or in `__init__` to support per-instance configuration.

### DevOps & Developer Experience

| Aspect            | Choice                                                    | Rationale                                                                                                                                                                                                                                                                                      |
| ----------------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Docker            | `docker compose up --build`                               | Standardized environment so anyone can run the app without wrestling with Python versions, dependencies, or env setup. One command to a working system.                                                                                                                                        |
| CI/CD             | GitHub Actions with ruff, mypy, pytest                    | Linting, type checking, and tests run on every push. Test coverage threshold set to >80% with a coverage badge in the repo. Catches regressions early and keeps quality visible. |
| Developer scripts | `scripts/debug_interactive.py`, `scripts/augment_data.py` | Quality of life stuff. Quick debugging REPL for when something breaks. Load a record and chat with the agent interactively without spinning up the full UI. `augment_data.py` pre-computes question categories to CSV for faster eval lookups.                                                 |

### Evaluation Suite

Evaluations a critical but sadly often neglected part of the AI product development cycle. It's also complex. You evaluate a single turn vs multi turn conversation differently, and this is a multi turn conversation.

I opted for a two mode approach as this is the rare time we have a golden dataset. Mode A addresses the task directly at hand - matching answers vs the standard reference. Mode B evaluates multi-turn metrics, important for user experience as a whole.

| Aspect      | Choice                                       | Rationale                                                                                                                                                                                                                                                                                 |
| ----------- | -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Eval Mode A | Gold replay with async batched parallelism   | Replays each record's Q&A turns against the agent and compares predicted vs gold answers. Uses state isolation (fresh agent per record), async batched parallelism (API-bound, not CPU-bound), fuzzy numeric matching, and stratified sampling across question categories. Details below. |
| Eval Mode B | LLM-as-judge with user simulation and pass^k | Multi-turn evaluation where you can't compare against a reference. Uses an LLM-driven user simulator, an LLM judge with windowed evaluation, and pass^k reliability scoring. Details below.                                                                                               |

#### Mode A: Gold Replay: Design and Metrics

The golden dataset gives us ground truth answers, so we should use them. This mode replays each record's Q&A turns against the agent and compares predicted vs gold answers.

**State isolation:** Each record gets its own `ConvFinQAAgent` instance so conversation histories and record contexts can't interleave across parallel runs.

**Parallelism:** `asyncio.gather` parallelizes across records within a batch (the bottleneck is API latency, not CPU). Turns within a record are sequential because turn N+1 depends on conversation history from turn N: you can't parallelize a conversation. This makes the test suite run much faster.

**Fuzzy matching:** Financial answers can differ by rounding, so exact string matching would produce false negatives. I use configurable relative (1%) and absolute (0.005) tolerances to handle this. Relative tolerance handles large numbers (1100 vs 1089); absolute tolerance handles near-zero values where relative error would be astronomical. Percentage-scale matching also catches format mismatches (agent says `25%`, gold stores `0.25`).

**Uniform sampling:** The eval uses representative sampling across question categories (n records per category where available) rather than random sampling.

- Why? --> Random sampling would over-represent `pure_lookup` (the most common type) and under-represent rarer types like `comparison` and `division`, giving an inflated accuracy number that hides weaknesses in harder question types.

**Why these metrics?** A single accuracy number is insufficient for evaluating a multi-turn conversational agent. A naive "% correct" hides whether the agent fails randomly or systematically, whether errors compound, and where in a conversation it breaks down. The metrics below decompose performance along the axes that matter for a financial QA system: per-question correctness, conversational reliability, failure propagation, and reasoning difficulty.

| Metric                         | What It Measures                                                                                                  | Why It Matters                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Execution Accuracy**         | Fraction of individual turns where the predicted answer matches gold (within tolerance).                          | The baseline metric. How often the agent gets the right number. But alone it's misleading: an agent could get 80% of turns right while failing every single conversation (if it always gets 1 out of 5 turns wrong). That's why we need the metrics below.                                                                                                                                                                         |
| **Conversation Accuracy**      | Fraction of full multi-turn conversations where _every_ turn is correct.                                          | This is the user-facing metric. A financial analyst doesn't care if 4 out of 5 answers are right, one wrong number in a chain of reasoning invalidates the whole analysis. This captures whether the agent is reliable end-to-end, not just on average. The gap between execution accuracy (75.3%) and conversation accuracy (54.2%) tells us errors are spread across many conversations rather than concentrated in a few.       |
| **Extraction Failures**        | Questions where no numeric answer could be parsed from the agent's response.                                      | Measures how often the agent fails to produce a usable answer at all (e.g., asks a clarification question, refuses, or returns text instead of a number). These are distinct from wrong answers. They indicate the agent didn't even attempt to answer, which is a different failure mode requiring different fixes.                                                                                                               |
| **Error Cascade Rate**         | After the first wrong turn in a conversation, what fraction of subsequent turns are also wrong.                   | Multi-turn financial QA is inherently sequential: "What was revenue?" → "And the growth rate?" → "So what's the projected value?". If turn 2 is wrong, turn 3 builds on a wrong premise. A high cascade rate (63.6%) means the agent doesn't self-correct: one mistake poisons the rest of the conversation. This directly informs whether we should re-ground each turn independently from the source document.                   |
| **Avg First Error Turn**       | The average turn position where the first mistake occurs (1-indexed in display).                                  | Tells us _when_ the agent starts failing. A low value means the agent struggles even on initial questions (retrieval or comprehension issue). A high value means it handles simple lookups but breaks on derived questions. At 2.5, the agent handles initial lookups well but struggles when questions require building on prior context or doing more complex reasoning.                                                         |
| **Accuracy by Question Type**  | Execution accuracy stratified by the kind of reasoning required (lookup, difference, percentage, addition, etc.). | Different question types exercise different capabilities. Addition (100%) is trivially reliable because it's a direct calculator operation. Difference (59.1%) and percentage/ratio (60.0%) are the weakest: they require determining subtraction order and applying multi-step arithmetic. This tells us exactly _which reasoning capabilities_ need improvement rather than trying to improve everything uniformly.              |
| **Per-Turn Accuracy**          | Accuracy at each turn position, aggregated across all conversations.                                              | Later turns tend to ask derived questions and the agent has more conversation history to get confused by. Error rate roughly triples from turns 1–2 (16.7%) to turn 5 (53.8%), confirming the compounding effect. Critical for deciding whether to cap conversation length or implement context re-grounding.                                                                                                                      |
| **Conversation Survival Rate** | Kaplan-Meier-style analysis: what fraction of conversations remain fully error-free through each turn.            | Borrowed from survival analysis. "Survival" means no error yet; "dropped" means this turn was where the first error occurred. More informative than per-turn accuracy because it tracks cumulative reliability. Survival drops from 83.3% at turn 1 to 38.5% by turn 5. Over 60% of conversations that reach 5 turns have already had at least one error. This most directly answers: "how many turns can I trust this agent for?" |

#### Mode B: LLM-as-Judge: Design and Metrics

Multi-turn evaluation is a fundamentally different problem. You can't compare against a reference due to the sheer number of permutations. You need to assess the overall conversational quality. The first question is: what can go wrong, and how do we catch it?

| Failure Mode          | Description                                                              | Detecting Metric          | How it's computed                                                                |
| --------------------- | ------------------------------------------------------------------------ | ------------------------- | -------------------------------------------------------------------------------- |
| Context Drift         | Agent gradually loses track of the conversation topic                    | Conversation Relevancy    | LLM judge scores whether each response addresses the current question in context |
| Knowledge Attrition   | Agent forgets facts established in earlier turns                         | Knowledge Retention       | Windowed check (last N turns) for references to previously stated facts          |
| Contradictions        | Agent gives answers that conflict with its own prior responses           | Consistency               | Windowed check for logical contradictions across recent turns                    |
| Infinite Loops        | Agent repeats the same response or gets stuck in a cycle                 | Repetition Loop Detection | Windowed check for near-duplicate responses within the last N turns              |
| Role Drift            | Agent breaks character or ignores system instructions                    | Role Adherence            | LLM judge checks if agent stays within its defined role and constraints          |
| False Task Completion | Agent claims to have answered but hasn't actually addressed the question | Task Completion           | LLM judge verifies the user's goal was actually achieved, not just acknowledged  |

Each failure mode maps to a judge criterion. These aren't arbitrary. They each catch a specific way multi-turn conversations break down.

**User simulator:** An LLM-driven simulator plays a user persona with specific constraints (e.g. "confused retail investor asking about revenue trends"). This generates realistic multi-turn conversations without manual scripting or accounting for all different types of scenarios.

**LLM-as-judge:** Manual judging is not scalable, the best way is to use another model as a judge. Windowed evaluation (last N turns) for context-sensitive criteria like knowledge retention. Judging the full transcript would dilute recent failures.

**pass^k for reliability:** A single pass/fail is noisy. pass@k (did _any_ of k runs pass?) measures capability. pass^k (did _all_ k runs pass?) measures reliability. The gap between them tells you how flaky the agent is. Budget guard prevents accidental cost blowups when running many repetitions.

## Data Flows

### User Chat Flow

```
User message
    │
    ▼
Chainlit on_message (src/app.py)
    │
    ▼
ConvFinQAAgent.chat_stream_with_tools()
    │
    ├──► Pre-hooks: RateLimiter (sliding window check)
    │         │
    │         ▼ (message passes through or RateLimitExceededError)
    │
    ├──► pydantic-ai Agent.iter()
    │         │
    │         ├── System prompt: PromptBuilder.system_prompt()
    │         │     (BASE_ROLE + CORE_RULES + FEW_SHOT_GUIDE + CONCISE/VERBOSE_STYLE)
    │         │
    │         ├── Dynamic prompt: add_document_context()
    │         │     (DataLoader.format_prompt() → XML-wrapped table + context)
    │         │
    │         ├── LLM call → provider (Azure / OpenAI / Anthropic / Ollama)
    │         │
    │         ├── Tool calls (if any):
    │         │     ├── _calculator → safe_eval() → result string
    │         │     └── _load_document → DataLoader.get_record() → updates AgentDeps
    │         │
    │         └── Final text response (streamed token-by-token)
    │
    ├──► Post-hooks: guardrail_response (detect empty/filtered output)
    │
    ▼
Chainlit streams tokens + tool call steps to UI
```

### Eval Gold Replay Flow (Mode A)

```
uv run python -m eval --mode gold
    │
    ▼
GoldRunner.run()
    │
    ├── Get record IDs from DataLoader (by split, optional max_records cap)
    │
    ├── For each batch of records (async via asyncio.gather):
    │     │
    │     ├── Fresh ConvFinQAAgent per record (state isolation)
    │     ├── load_record(record_id)
    │     ├── For each gold Q&A turn:
    │     │     ├── agent.achat(question)
    │     │     ├── extract_number(response) → predicted answer
    │     │     ├── numbers_match(predicted, gold, tolerance) → is_correct
    │     │     └── Emit TurnResult
    │     └──
    │
    ├── Compute metrics:
    │     ├── Execution accuracy (correct turns / total turns)
    │     ├── Conversation accuracy (fully-correct records / total records)
    │     ├── Stratified accuracy (by question_type, by turn_index)
    │     ├── Survival rate (error-free conversations through turn N)
    │     └── Error cascade rate (subsequent errors after first error)
    │
    ▼
Report: console tables + JSON + matplotlib charts
```

Q: Why create multiple agents for the eval suite if its async?  
A: The bottleneck isn't CPU. It's waiting for API responses. `asyncio.to_thread` runs each record's evaluation in a separate thread so multiple LLM calls happen concurrently. But **within each record, turns are sequential** because turn N+1 depends on the conversation history from turn N (`self._history` in the agent). See the known limitation in design section: the problem with sharing one agent: `ConvFinQAAgent` holds mutable state: `_history` and `current_record_id`. If two threads share the same agent and both call `load_record()` + `chat()`, their conversation histories would interleave and corrupt each other. Each concurrent record needs its own agent instance with isolated state.

### Eval Scenario Flow (Mode B)

```
uv run python -m eval --mode scenarios
    │
    ▼
ScenarioRunner.run()
    │
    ├── For each ConversationScenario × k repetitions:
    │     │
    │     ├── UserSimulator.run_conversation():
    │     │     ├── Generate user message (LLM with persona + constraints)
    │     │     ├── agent.chat(user_message)
    │     │     ├── Append to transcript
    │     │     └── Repeat until max_turns or [GOAL_COMPLETE]
    │     │
    │     ├── For each judge criterion:
    │     │     ├── judge_conversation(transcript, criterion, judge_fn)
    │     │     ├── Windowed criteria use last N turns only
    │     │     └── PASS / FAIL + reason
    │     │
    │     └── Aggregate: metric_pass_rates, pass@k, pass^k
    │
    ▼
Scenario report: per-scenario verdicts + failure reasons + JSON
```

## Folder Explanation

I organised it this way as its logical and intuitive. Concerns are seperated nicely.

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
└── question_categories.csv     # Pre-computed question categories

eval_results/                   # Saved evaluation run outputs (Gitignored)
figures/                        # Diagrams and screenshots for READMEs
```

## Eval / Error Analysis

The natural workflow here is a loop: analyse errors → fix the agent → re-run. The analysis below is from one pass over the latest run. The most interesting finding is that **most "errors" aren't the agent's fault** - they're problems with the reference data. That conclusion only emerges if you actually read the failures rather than trusting the accuracy number, which is the whole point of doing error analysis.

#### Broad Overview

Many issues come from either:

1. Dataset itself is wrong
   - Example: `Single_DRE/2002/page_40.pdf-2`. Table shows 455.0 but the answer should be 0.455. Post text is blank.
2. Golden dataset is wrong
   - By far the biggest % of all errors.
   - Example: `DOUBLE_LMT/2006/page_90.pdf`. Agent answers 1,100,000,000 which should be correct when I read the question as the table is in millions, but the golden dataset says 1,100 which implicitly assumes the person is asking in millions already which I disagree with
   - Many of the established answers are wrong. `Double_C/2010/page_223.pdf`. Question asked "what percentage did this total represent in relation to the carrying amount?" and the answer should be 469/392 = 119.6% if i follow the line of questioning.
3. Conservative answering
   - For financial questions, it's better to be unambiguous, since answers can have real consequences. I deliberately told the agent to ask a clarifying question when the user is ambiguous - e.g. "what's the change over two years?" might get back "Which two years?" or "Do you want the absolute or the percentage change?"
   - This costs accuracy against exact gold-answer matching (a clarifying question scores as "wrong"), but it's the right behaviour for real-world use. It's a deliberate trade-off, not a bug - and worth being explicit about.

It's not surprising that most of the genuine errors aren't the LLM's fault: this is a relatively tractable dataset for modern models. A useful next step would be to establish a no-tools "everything in the prompt" baseline to quantify exactly how much the calculator-tool approach buys you.

#### Eval Run Method and Results

The run below uses 10 questions across each question category (representative sampling, not random - see the eval design section for why) to balance coverage against time and token cost.

> **Note on the numbers.** The headline accuracy understates real performance, because a large fraction of the "failures" are wrong gold labels (see examples below), and others are the agent deliberately asking for clarification. The interesting signal is in the *shape* of the errors - where in a conversation they happen and how they cascade - not the single top-line percentage.

A reminder of the core design (full rationale [above](#why-the-agent-writes-math-not-a-dsl)): the agent emits plain Python math expressions like `(206588 - 181001) / 181001`, which `safe_eval()` in `tools.py` evaluates via Python's `ast` module against a strict operator/function whitelist - no `eval()`. On the evaluation side, `extract_number()` in `extractors.py` pulls the numeric answer out of the natural-language response, and `numbers_match()` compares it to the gold `executed_answer` with configurable relative and absolute tolerances. The agent never needs to know the dataset's DSL exists.

```
$ uv run python -m eval --mode uniform-quick --samples-per-category 10
2026-04-18 18:18:44,145 - src.agent.agent - WARNING - LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY not set - tracing will be disabled
2026-04-18 18:18:44,171 - src.core.config - INFO - Using model 'gpt-5.4' via Azure (responses): <REDACTED>
2026-04-18 18:18:44,207 - src.data.loader - INFO - Loaded 3458 records
2026-04-18 18:18:44,226 - src.data.loader - INFO - Loaded categories for 12594 turns
============================================================
MODE A (Uniform Quick): Gold Replay - uniform category sample
============================================================
Uniform category sample: 72 records across 8 categories
  addition        10 records
  comparison      4 records
  difference      10 records
  division        10 records
  multi_op        10 records
  multiplication  10 records
  percentage/ratio 10 records
  pure_lookup     10 records
2026-04-18 18:18:44,227 - eval.gold_runner - INFO - Processing batch 1-10 of 72 records
2026-04-18 18:19:17,958 - eval.gold_runner - INFO - Processing batch 11-20 of 72 records
2026-04-18 18:19:34,950 - eval.gold_runner - INFO - Processing batch 21-30 of 72 records
2026-04-18 18:19:51,396 - eval.gold_runner - INFO - Processing batch 31-40 of 72 records
2026-04-18 18:20:10,379 - eval.gold_runner - INFO - Processing batch 41-50 of 72 records
2026-04-18 18:20:24,783 - eval.gold_runner - INFO - Processing batch 51-60 of 72 records
2026-04-18 18:20:44,210 - eval.gold_runner - INFO - Processing batch 61-70 of 72 records
2026-04-18 18:20:59,549 - eval.gold_runner - INFO - Processing batch 71-72 of 72 records

============================================================
EVALUATION REPORT (Mode A: Gold Replay)
============================================================

--- Summary Metrics ---

Execution Accuracy:     78.5%  (216/275)
  How often the agent's answer matches the gold answer (per question).
Conversation Accuracy:  63.9%
  % of full conversations where every single turn was correct.
Extraction Failures:    12/275
  Questions where no numeric answer could be parsed from the agent's response.
Error Cascade Rate:     60.0%
  When the agent gets a turn wrong, how often the following turns are also wrong.
Avg First Error Turn:   2.0
  On average, the first mistake happens at this turn (higher is better).

--- Accuracy by Question Type ---
Breaks down accuracy by the kind of reasoning each question requires.
Count = number of questions of that type in the dataset.

Question Type          Accuracy    Count
----------------------------------------
pure_lookup              78.4%       88
difference               63.6%       44
multi_op                 85.4%       41
addition                100.0%       32
percentage/ratio         66.7%       30
division                 80.0%       20
multiplication           81.2%       16
comparison               75.0%        4

--- Per-Turn Accuracy & Error Rate ---
Each conversation has multiple turns (follow-up questions).
This shows accuracy at each turn position across all conversations.
e.g. Turn 3 aggregates every 3rd question from every conversation.

Turn         Accuracy   Error Rate    Count
------------------------------------------
Turn 1         80.6%       19.4%       72
Turn 2         83.3%       16.7%       72
Turn 3         73.6%       26.4%       53
Turn 4         81.0%       19.0%       42
Turn 5         61.5%       38.5%       26
Turn 6        100.0%        0.0%        8
Turn 7         50.0%       50.0%        2

--- Conversation Survival Rate (error-free through turn N) ---
Tracks what % of conversations are still fully correct up to each turn.
Survival = still error-free. Dropped = made their first mistake at this turn.
At Risk = number of conversations that reached this turn.

Turn         Survival    Dropped    At Risk
------------------------------------------
Turn 1         80.6%     19.4%         72
Turn 2         76.4%      4.2%         72
Turn 3         67.9%     13.2%         53
Turn 4         64.3%      0.0%         42
Turn 5         46.2%      7.7%         26
Turn 6         62.5%      0.0%          8
Turn 7         50.0%      0.0%          2

============================================================
Results saved to eval_results/20260418_181843/uniform_results.json
Charts saved to eval_results/20260418_181843/charts/
```

![Accuracy by Question Type](figures/eval_result_example/charts/accuracy_by_question_type.png)

![Error Rate by Turn](figures/eval_result_example/charts/error_rate_by_turn.png)

### Examples of Incorrect Answers

I conducted a manual analysis of the errors from the eval run, cross-referencing each against the source dataset tables, gold programs, and document text to determine true root cause and fault attribution. Below are representative examples from each error category.

1. Agent being too conservative and asking questions instead

| ID                              | Turn | Question                                            | Gold  | Agent Answer                                              |
| ------------------------------- | ---- | --------------------------------------------------- | ----- | --------------------------------------------------------- |
| `Double_C/2008/page_102.pdf`    | 5    | "by how much, then, did it increase over the year?" | -13.2 | Do you want the absolute change or the percentage change? |
| `Single_LMT/2006/page_90.pdf-2` | 2    | "what is the net change"                            | 6.0   | Which two years?                                          |

2. Agent unable to find answer

   The agent says "I can only answer based on the given document" when the answer is present in the document. Likely a retrieval issue where the relevant table or text section wasn't surfaced properly.

| ID                             | Turn | Question                                                                                                                                               | Gold     |     |
| ------------------------------ | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------- | --- |
| `Double_FBHS/2017/page_23.pdf` | 0    | "in the year of 2017, what percentage of the net sales were for international markets?"                                                                | 0.25     |
| `Double_PNC/2013/page_207.pdf` | 0    | "in 2014, what percentage did the notional value of derivatives designated as hedging instruments under gaap represent in relation to the fair value?" | 30.44323 |

3. Dataset issues
   - Table itself has incorrect data (eg addition of a - infront of number or something)
   - Golden dataset answer is wrong

| ID                              | Turn | Question                                                                                                                                                         | Gold   | Predicted    | What Went Wrong                                                                                                                                                            |
| ------------------------------- | ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Double_MRO/2017/page_111.pdf`  | 1    | "what was the purchases of reserves in place in 2016?"                                                                                                           | -13.0  | 34.0         | Golden answer is wrong. Agent returned 34 because the text says “2016 purchases of reserves in place: increased by 34 mmboe from acquisition of STACK assets in Oklahoma.” |
| `Double_LMT/2006/page_90.pdf`   | 0    | "as of december 31, 2006, what was the total of the future minimum lease commitments for all operating leases that have a remaining term of more than one year?" | 1100.0 | 1100000000.0 | Golden answer is wrong. Text says "$1.1 billion". Gold expects 1100 (millions). Agent returned raw dollars <- design decision                                              |
| `Single_ETR/2002/page_24.pdf-4` | 0    | "what were operating revenues in 2002?"                                                                                                                          | 1.2    | 1200000000.0 | Golden answer is wrong. Text says "operating revenues increased $411.0 million to $1.2 billion". Gold expects 1.2. Agent expanded to raw dollars <- design decision        |
| `Double_ETR/2017/page_114.pdf`  | 0    | "what was the total of payments for entergy arkansas, in millions?"                                                                                              | 6.0    | 2.0          | Golden answer is wrong (flipped). `entergy arkansas: 2.0, entergy louisiana: 6.0`. Gold says Arkansas=6 but the table says 2. Agent read correctly                         |
| `Double_MSI/2006/page_61.pdf`   | 0    | Golden answer is wrong (flipped). "what was the long-term debt in 2011?"                                                                                         | 1340.0 | 607.0        | `2007 col: 1340.0, 2011 col: 607.0`. Gold maps "2011" to the 2007 column value. Agent read the 2011 column correctly                                                       |

4.  Genuine errors

- Sign/Direction Errors. Magnitude correct, direction wrong.

| ID                             | Turn | Question                                      | Gold   | Predicted | Analysis                                                                                                                                                                                                                                               |
| ------------------------------ | ---- | --------------------------------------------- | ------ | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Double_PM/2017/page_99.pdf`   | 2    | "what was, then, the increase over the year?" | -932.0 | 932.0     | 2017=6035, 2016=6967. The question says "increase" but the actual change is a decrease. Gets it wrong.                                                                                                                                                 |
| `Double_ABMD/2006/page_75.pdf` | 2    | "what was, then, the decline over the year?"  | 332.0  | -332.0    | 2007=1703, 2008=1371. Gold returns +332 treating "the decline" as unsigned magnitude. Agent returned -332 interpreting "decline" as negative. Also: gold `conv_answer` says "432" while `executed_answer` is 332.0 --> internal dataset inconsistency. |

## Future Work / What I Would Improve on

1. Upgrade data loader from in-memory to a database (postgres).
   - Storing the training data (preprocessed) in a database would be important when theres a million records and you cant keep it all in memory
   - Ignored now as its only 3k rows, even with a mapping index that doubles memory, trivial.
2. Store conversations in database
   - We dont store messages or conversations. Hence, no way to have conversation history, or analysis of past real conversations.
3. Proper frontend and backend
   - Move to a fastAPI backend with React frontend. Best user experience, tried and tested.
4. Enable creation of more than 1 agent --> Move the pydantic-ai `Agent` from a module-level singleton into `ConvFinQAAgent.__init__`
   - Currently, the `Agent` is constructed at import time (along with `get_settings()` and `get_model()`), meaning all `ConvFinQAAgent` instances share a single underlying agent with the same model configuration.
   - This prevents running comparisons between different models (e.g. GPT-4o vs Claude) in the same process, and makes settings frozen at first import. Acceptable for a single-model prototype, but in production the agent should be constructed per-instance via a factory or in `__init__` to support per-instance configuration.
5. More in-depth analysis of the errors with un-exact matches
   - Instead of blindly trusting the golden dataset which also has issues, run once through it to fix the errors in it. This should yield the biggest difference in my opinion.
   - Instead of the manual tagging based on keywords for the category of question, use an LLM instead.
6. Other Tuning related
   - Improve prompts, test across a wide variety of models to see what suits this best, etc.
7. (Extra) QnA across documents
   - Right now the paradigm is querying over a single report only. Most times you want to synthesise info across documents, even across different tables.
   - Depending on scale and cost/latency tolerance, move towards normal RAG or Agentic RAG. Normal RAG would require embeddings --> need to experiment on chunking strategy, which embeddings etc.
8. (Extra) Production Related
   - Horizontal scaling:
     - Currently single uvicorn worker. Multi-worker Uvicorn/Gunicorn
     - Current rate limiting doesnt work across replicas or async. SlowAPI approach is scalable. Redis solves this + caching
     - Message history currently unbounded. Write memory management features (eg, only keep latest 10, or synthesise etc)
   - Docker limits
     - Single container with no health checks, resource limits etc.
   - Cache LLM responses --> pareto rule, 20% of docs likely to get the most questions of which some will be repeated. Cache to improve speed and reduce cost.
