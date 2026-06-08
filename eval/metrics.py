"""Evaluation metrics: execution accuracy, conversation accuracy, stratification."""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass
class TurnResult:
    """Result of evaluating a single turn in a conversation."""

    record_id: str
    turn_index: int
    question: str
    gold_answer: float | str
    predicted_answer: float | str | None
    raw_response: str
    is_correct: bool
    question_type: str


# Operations known to appear in ConvFinQA gold programs.
_KNOWN_OPS = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "exp",
    "greater",
    "table_average",
    "table_max",
    "table_min",
    "table_sum",
)


def classify_program_type(program: str) -> str:
    """Classify a gold turn_program string by its operations.

    Categories (checked in order):
    1. pure_lookup      -- no function calls at all
    2. percentage/ratio -- subtract+divide, or chained divide
    3. difference       -- subtract only
    4. addition         -- add only
    5. division         -- divide only (non-chained)
    6. multiplication   -- multiply only
    7. comparison       -- greater()
    8. table_aggregation-- table_average / table_max / table_min / table_sum
    9. multi_op         -- multiple distinct operations not matching above
    10. other           -- anything else
    """
    prog = str(program)

    if "(" not in prog:
        return "pure_lookup"

    ops_present = [op for op in _KNOWN_OPS if op + "(" in prog]
    is_chained = "#" in prog

    if set(ops_present) == {"subtract", "divide"} or (
        set(ops_present) == {"divide"} and is_chained
    ):
        return "percentage/ratio"

    if ops_present == ["subtract"]:
        return "difference"
    if ops_present == ["add"]:
        return "addition"
    if ops_present == ["divide"]:
        return "division"
    if ops_present == ["multiply"]:
        return "multiplication"
    if "greater" in ops_present:
        return "comparison"
    if any(op.startswith("table_") for op in ops_present):
        return "table_aggregation"
    if len(ops_present) > 1:
        return "multi_op"

    return "other"


def program_produces_percentage(program: str) -> bool:
    """Return True if the gold program multiplies by const_100 (ratio-to-percentage)."""
    return bool(re.search(r"multiply\s*\([^)]*const_100\b", str(program)))


def classify_program_complexity(program: str) -> str:
    """Classify program complexity from the gold DSL program string."""
    if "#" in program:
        return "multi_op"
    if any(
        op in program for op in ("add(", "subtract(", "multiply(", "divide(", "exp(")
    ):
        return "single_op"
    return "simple_lookup"


def compute_execution_accuracy(results: list[TurnResult]) -> float:
    """Fraction of turns where the predicted answer matches gold."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.is_correct) / len(results)


def compute_conversation_accuracy(results: list[TurnResult]) -> float:
    """Fraction of records where ALL turns are correct."""
    if not results:
        return 0.0
    records: dict[str, bool] = {}
    for r in results:
        if r.record_id not in records:
            records[r.record_id] = True
        if not r.is_correct:
            records[r.record_id] = False
    return sum(1 for v in records.values() if v) / len(records)


def compute_stratified_accuracy(
    results: list[TurnResult], key: str
) -> dict[Any, dict[str, Any]]:
    """Compute accuracy grouped by an attribute of TurnResult.

    Returns dict mapping group value -> {"accuracy": float, "count": int}
    """
    groups: dict[Any, list[bool]] = defaultdict(list)
    for r in results:
        groups[getattr(r, key)].append(r.is_correct)
    return {
        k: {"accuracy": sum(v) / len(v), "count": len(v)} for k, v in groups.items()
    }


def compute_first_error_position(results: list[TurnResult]) -> dict[str, int | None]:
    """For each record, find the turn index of the first error (or None if all correct)."""
    records: dict[str, list[TurnResult]] = defaultdict(list)
    for r in results:
        records[r.record_id].append(r)

    first_errors: dict[str, int | None] = {}
    for record_id, turns in records.items():
        turns.sort(key=lambda t: t.turn_index)
        first_errors[record_id] = next(
            (t.turn_index for t in turns if not t.is_correct), None
        )
    return first_errors


def compute_survival_rate(results: list[TurnResult]) -> dict[int, dict[str, Any]]:
    """Compute the fraction of conversations still error-free through each turn.

    For turn N, survival = (conversations with no error up to turn N) /
                           (conversations that have at least N+1 turns).

    Returns dict mapping turn index -> {
        "survival": float,
        "dropped": float,  # fraction that had their first error at this turn
        "at_risk": int,    # conversations that reach this turn
    }
    """
    records: dict[str, list[TurnResult]] = defaultdict(list)
    for r in results:
        records[r.record_id].append(r)

    # For each record: total turns and first error position
    record_info: list[tuple[int, int | None]] = []
    for turns in records.values():
        turns.sort(key=lambda t: t.turn_index)
        total = len(turns)
        first_err = next((t.turn_index for t in turns if not t.is_correct), None)
        record_info.append((total, first_err))

    max_turn = max(r.turn_index for r in results)
    survival: dict[int, dict[str, Any]] = {}

    for turn in range(max_turn + 1):
        at_risk = sum(1 for total, _ in record_info if total > turn)
        if at_risk == 0:
            break
        # Survived through this turn: first error is after this turn, or no error
        survived = sum(
            1
            for total, first_err in record_info
            if total > turn and (first_err is None or first_err > turn)
        )
        # Dropped at this turn: first error IS this turn
        dropped = sum(
            1 for total, first_err in record_info if total > turn and first_err == turn
        )
        survival[turn] = {
            "survival": survived / at_risk,
            "dropped": dropped / at_risk,
            "at_risk": at_risk,
        }

    return survival


def compute_error_cascade_rate(results: list[TurnResult]) -> float:
    """When turn N is wrong, what fraction of subsequent turns are also wrong?"""
    records: dict[str, list[TurnResult]] = defaultdict(list)
    for r in results:
        records[r.record_id].append(r)

    subsequent_total = 0
    subsequent_wrong = 0
    for turns in records.values():
        turns.sort(key=lambda t: t.turn_index)
        found_error = False
        for t in turns:
            if found_error:
                subsequent_total += 1
                if not t.is_correct:
                    subsequent_wrong += 1
            elif not t.is_correct:
                found_error = True

    if subsequent_total == 0:
        return 0.0
    return subsequent_wrong / subsequent_total
