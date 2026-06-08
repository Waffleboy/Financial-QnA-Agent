# The Dataset: ConvFinQA

This project uses [ConvFinQA](https://github.com/czyssrs/ConvFinQA) (Chen et al., 2022), a benchmark of **conversational numerical reasoning over real financial documents** - earnings reports, 10-Ks, and the like, each pairing free text with a data table.

I picked it because it is a faithful stand-in for the real problem: a financial analyst asking a chain of follow-up questions over a messy document, where each answer often depends on the last. It is also *imperfect data* - OCR noise, ambiguous units, and even wrong reference answers - which is exactly what you get in production. A lot of the engineering here is about building an agent (and an evaluation harness) that stays honest in the face of that. See the [error analysis in DESIGN.md](DESIGN.md#eval--error-analysis), where a large share of "wrong" answers turned out to be errors in the gold labels, not the agent.

## What the data looks like

Each record is a single financial document plus a multi-turn Q&A dialogue:

- **Document**: `pre_text` + a `table` + `post_text` (text before and after the table).
- **Dialogue**: a sequence of conversational questions, each with a reference answer.

The questions are deliberately conversational and chained - e.g. *"what was revenue in 2009?"* → *"and in 2010?"* → *"what was the percent change?"* - so turn N+1 frequently references the result of turn N. As the original paper puts it:

> The major challenge is to learn the chain of numerical reasoning throughout the conversation turns.

<img src="figures/exampleq.png" alt="Example Question" width="400"/>

### Two kinds of conversation

- **Type I - simple**: one multi-hop question decomposed into single reasoning steps, one step per turn.
- **Type II - hybrid**: two related multi-hop questions about the same report, interleaved into a longer conversation with longer reasoning chains across turns.

<img src="figures/conversation_types.png" alt="Conversation Types" width="500"/>

## Scale

~3,900 conversations / ~14,000 questions, split into train / dev / test.

| Split | Conversations |
|-------|----------------|
| Train | 3,037          |
| Dev   | 421            |
| Test  | 434            |
| **Total** | **3,892** (14,115 questions) |

<img src="figures/dataset_stats.png" alt="Dataset Statistics" width="350"/>

## Baselines (why the results are worth contextualizing)

The original work establishes human and model baselines. These are the numbers to read this project's ~78% execution accuracy *against*:

| Approach | Execution Accuracy |
|----------|--------------------|
| Human expert | **89.4%** |
| General crowd | 46.9% |
| GPT-3, answer-only prompt | 24.1% |
| GPT-3, chain-of-thought | 40.6% |
| GPT-3, DSL program prompt | 45.2% |
| FinQANet (RoBERTa-large) + retriever, DSL program | **68.9%** |

The paper's own error analysis is also a useful map of where these models break - and it lines up with what shows up in this project's evaluation:

> The model struggles with long reasoning chains. For later question turns with longer reasoning dependencies, it often deduces the wrong program. If the prediction for any turn is wrong, there is a very minor chance subsequent turns are correct.

> The model suffers from a lack of domain knowledge ... leading to missing retrieval facts, wrong value selections, and wrong mathematical generations.

This is precisely why the [evaluation suite](DESIGN.md#evaluation-suite) measures *error cascade* and *conversation survival* - not just a single accuracy number.

<img src="figures/figure5.png" alt="Accuracy by turn position" width="500"/>

## Record schema

The loader (`src/data/loader.py`) reads records in this shape:

```python
class ConvFinQARecord(BaseModel):
    id: str
    doc: Document          # pre_text, table, post_text
    dialogue: Dialogue     # conv_questions, conv_answers, turn_program, executed_answers, qa_split
    features: Features     # num_dialogue_turns, has_type2_question, has_duplicate_columns, has_non_numeric_values
```

Two fields matter for evaluation:

- **`turn_program`** - a dataset-specific DSL describing how the reference answer is computed, e.g. `subtract(206588, 181001)`, `divide(#0, 181001)` where `#0` references a prior step. **The agent never sees or produces this** - it reasons in natural language and emits plain Python math for a calculator tool. The DSL exists only in the data. (See ["Why the agent writes math, not a DSL"](DESIGN.md#design-decisions-and-justifications).)
- **`executed_answers`** - the pre-computed result of running that DSL program. This is the ground truth the harness compares against, with numeric tolerance matching.

## Known data-quality issues

This is realistic, imperfect data - and treating it as infallible would be a mistake. Issues present in the data include:

- **OCR/sign noise**: negative values sometimes written as `(12345)` or `-12345 (12345)` instead of `-12345`.
- **Duplicate column headers** in tables, disambiguated by suffixing (e.g. `Revenue (1)`, `Revenue (2)`).
- **Ambiguous units**: a value stated as "$1.1 billion" in the text but expected as `1100` (millions) in the gold answer - a genuine source of legitimate disagreement.
- **Outright wrong gold answers**: flipped row/column lookups, or answers that don't follow from the document.

The [error analysis](DESIGN.md#eval--error-analysis) digs into concrete examples of each. The takeaway that shaped a lot of the engineering: **a good evaluation harness has to account for the evaluator being wrong.**
