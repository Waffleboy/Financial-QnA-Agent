"""Configuration for evaluation runs."""

from dataclasses import dataclass

DEFAULT_JUDGE_MODEL = "openai:gpt-4o"
DEFAULT_SIMULATOR_MODEL = "openai:gpt-4o"


@dataclass
class EvalConfig:
    """Configuration for an evaluation run.

    All settings are configurable via CLI flags (see __main__.py).
    """

    # Numeric comparison
    relative_tolerance: float = 0.01  # 1% relative tolerance
    absolute_tolerance: float = 0.005  # for near-zero gold values

    # Mode A: Gold replay
    split: str = "dev"
    max_records: int | None = None  # None = all records in split
    batch_size: int = 5  # number of records to process concurrently
    structured_output: bool = (
        False  # if True, force agent to emit FINAL_ANSWER: <value>
    )

    # Mode A variant: Uniform quick
    samples_per_category: int = 3  # records sampled per question category

    # Mode B: Scenario simulation
    pass_k: int = (
        1  # number of runs for pass^k (use higher values like 3-5 for release evals)
    )
    max_turns: int = 8  # max turns per scenario conversation
    judge_model: str = DEFAULT_JUDGE_MODEL
    simulator_model: str = DEFAULT_SIMULATOR_MODEL
    judge_window: int = 6  # number of recent TURNS the judge evaluates (for retention, consistency, loops)
    max_scenarios: int | None = None  # cap scenarios to control eval cost
    max_total_judgements: int | None = (
        None  # global budget guard: scenarios * k * metrics
    )

    # Output
    output_dir: str = "eval_results"
    generate_charts: bool = True
