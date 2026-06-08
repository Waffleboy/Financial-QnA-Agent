"""Report generation: console tables, JSON export, optional matplotlib charts."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from eval.metrics import (
    TurnResult,
    compute_conversation_accuracy,
    compute_error_cascade_rate,
    compute_execution_accuracy,
    compute_first_error_position,
    compute_stratified_accuracy,
    compute_survival_rate,
)

RESPONSE_PREVIEW_LEN = 200


def results_to_json(results: list[TurnResult]) -> dict[str, Any]:
    """Convert results into a JSON-serializable summary dict."""
    ea = compute_execution_accuracy(results)
    ca = compute_conversation_accuracy(results)
    by_type = compute_stratified_accuracy(results, "question_type")
    by_turn = compute_stratified_accuracy(results, "turn_index")
    cascade = compute_error_cascade_rate(results)
    first_errors = compute_first_error_position(results)

    # Average first-error turn (only for records that have errors)
    error_positions = [v for v in first_errors.values() if v is not None]
    avg_first_error = (
        sum(error_positions) / len(error_positions) if error_positions else None
    )

    record_ids = list(dict.fromkeys(r.record_id for r in results))

    # Error rate per turn position
    turn_counts: dict[int, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "wrong": 0}
    )
    for r in results:
        turn_counts[r.turn_index]["total"] += 1
        if not r.is_correct:
            turn_counts[r.turn_index]["wrong"] += 1

    error_rate_by_turn = {
        k: v["wrong"] / v["total"] if v["total"] > 0 else 0.0
        for k, v in sorted(turn_counts.items())
    }

    survival = compute_survival_rate(results)

    return {
        "execution_accuracy": ea,
        "conversation_accuracy": ca,
        "total_questions": len(results),
        "total_records": len(record_ids),
        "correct_questions": sum(1 for r in results if r.is_correct),
        "extraction_failures": sum(1 for r in results if r.predicted_answer is None),
        "error_cascade_rate": cascade,
        "avg_first_error_turn": avg_first_error,
        "by_question_type": by_type,
        "by_turn_index": {str(k): v for k, v in sorted(by_turn.items())},
        "error_rate_by_turn": {str(k): v for k, v in error_rate_by_turn.items()},
        "survival_rate_by_turn": {str(k): v for k, v in sorted(survival.items())},
        "turn_results": [
            {
                "record_id": r.record_id,
                "turn_index": r.turn_index,
                "question": r.question,
                "gold_answer": r.gold_answer,
                "predicted_answer": r.predicted_answer,
                "is_correct": r.is_correct,
                "question_type": r.question_type,
                "raw_response": r.raw_response[:RESPONSE_PREVIEW_LEN],
            }
            for r in results
        ],
    }


def generate_report(
    results: list[TurnResult],
    json_path: Path | str | None = None,
    chart_path: Path | str | None = None,
) -> None:
    """Print console report, optionally save JSON and charts."""
    data = results_to_json(results)

    print("\n" + "=" * 60)
    print("EVALUATION REPORT (Mode A: Gold Replay)")
    print("=" * 60)

    print("\n--- Summary Metrics ---")
    print(
        f"\nExecution Accuracy:     {data['execution_accuracy']:.1%}  ({data['correct_questions']}/{data['total_questions']})"
    )
    print("  How often the agent's answer matches the gold answer (per question).")
    print(f"Conversation Accuracy:  {data['conversation_accuracy']:.1%}")
    print("  % of full conversations where every single turn was correct.")
    print(
        f"Extraction Failures:    {data['extraction_failures']}/{data['total_questions']}"
    )
    print(
        "  Questions where no numeric answer could be parsed from the agent's response."
    )
    print(f"Error Cascade Rate:     {data['error_cascade_rate']:.1%}")
    print(
        "  When the agent gets a turn wrong, how often the following turns are also wrong."
    )
    if data["avg_first_error_turn"] is not None:
        print(f"Avg First Error Turn:   {data['avg_first_error_turn'] + 1:.1f}")
        print(
            "  On average, the first mistake happens at this turn (higher is better)."
        )

    print("\n--- Accuracy by Question Type ---")
    print("Breaks down accuracy by the kind of reasoning each question requires.")
    print("Count = number of questions of that type in the dataset.\n")
    print(f"{'Question Type':<20} {'Accuracy':>10} {'Count':>8}")
    print("-" * 40)
    for qtype, info in sorted(
        data["by_question_type"].items(), key=lambda x: -x[1]["count"]
    ):
        print(f"{qtype:<20} {info['accuracy']:>9.1%} {info['count']:>8}")

    print("\n--- Per-Turn Accuracy & Error Rate ---")
    print("Each conversation has multiple turns (follow-up questions).")
    print("This shows accuracy at each turn position across all conversations.")
    print("e.g. Turn 3 aggregates every 3rd question from every conversation.\n")
    print(f"{'Turn':<10} {'Accuracy':>10} {'Error Rate':>12} {'Count':>8}")
    print("-" * 42)
    for turn_str in sorted(data["by_turn_index"].keys(), key=int):
        info = data["by_turn_index"][turn_str]
        err = data["error_rate_by_turn"].get(turn_str, 0.0)
        display_turn = int(turn_str) + 1
        print(
            f"Turn {display_turn:<5} {info['accuracy']:>9.1%} {err:>11.1%} {info['count']:>8}"
        )

    # Survival rate table
    if data["survival_rate_by_turn"]:
        print("\n--- Conversation Survival Rate (error-free through turn N) ---")
        print("Tracks what % of conversations are still fully correct up to each turn.")
        print(
            "Survival = still error-free. Dropped = made their first mistake at this turn."
        )
        print("At Risk = number of conversations that reached this turn.\n")
        print(f"{'Turn':<10} {'Survival':>10} {'Dropped':>10} {'At Risk':>10}")
        print("-" * 42)
        for turn_str in sorted(data["survival_rate_by_turn"].keys(), key=int):
            info = data["survival_rate_by_turn"][turn_str]
            display_turn = int(turn_str) + 1
            print(
                f"Turn {display_turn:<5} {info['survival']:>9.1%} {info['dropped']:>9.1%} {info['at_risk']:>10}"
            )

    print("\n" + "=" * 60)

    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        print(f"Results saved to {path}")

    if chart_path is not None:
        _generate_charts(data, Path(chart_path))


def generate_scenario_report(
    summaries: list[dict[str, Any]],
    json_path: Path | str | None = None,
) -> None:
    """Print scenario evaluation report (Mode B)."""
    if not summaries:
        print("\nNo scenarios matched the given tag. Nothing to report.")
        return

    print("\n" + "=" * 60)
    print("EVALUATION REPORT (Mode B: Scenario Simulation)")
    print("=" * 60)

    for s in summaries:
        status = "PASS" if s["pass_hat_k"] else "FAIL"
        print(f"\n--- {s['scenario_name']} [{status}] ---")
        print(
            f"  pass^{s['k']}: {'YES' if s['pass_hat_k'] else 'NO'}  |  pass@{s['k']}: {'YES' if s['pass_at_k'] else 'NO'}"
        )
        if s.get("expected_failure_modes"):
            print(f"  expected_failure_modes: {', '.join(s['expected_failure_modes'])}")
        print(f"  {'Metric':<30} {'Pass Rate':>10}")
        print(f"  {'-' * 42}")
        for metric, rate in s["metric_pass_rates"].items():
            label = "PASS" if rate == 1.0 else f"{rate:.0%}"
            print(f"  {metric:<30} {label:>10}")

        # Aggregate failure reasons across runs (not just last run)
        failure_reasons: dict[str, Counter[str]] = defaultdict(Counter)
        for run in s["runs"]:
            for metric, passed in run["metric_results"].items():
                if not passed:
                    reason = run["metric_reasons"].get(metric, "")
                    if reason:
                        failure_reasons[metric][reason[:RESPONSE_PREVIEW_LEN]] += 1
        for metric, counter in failure_reasons.items():
            top_reason, count = counter.most_common(1)[0]
            print(f"  >> {metric}: {top_reason} (n={count}/{s['k']})")

    print("\n" + "=" * 60)
    total = len(summaries)
    passed = sum(1 for s in summaries if s["pass_hat_k"])
    k = summaries[0]["k"] if summaries else 0
    print(f"\npass^{k} summary: {passed}/{total} scenarios fully reliable")

    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"scenarios": summaries}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"Scenario results saved to {path}")


def _generate_charts(data: dict[str, Any], output_dir: Path) -> None:
    """Generate bar charts. Skips gracefully if matplotlib not installed."""
    if not HAS_MATPLOTLIB:
        print(
            "matplotlib not installed, skipping charts. Install with: pip install matplotlib"
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Accuracy by question type
    types = sorted(data["by_question_type"].keys())
    accs = [data["by_question_type"][t]["accuracy"] for t in types]
    counts = [data["by_question_type"][t]["count"] for t in types]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(types, accs, color="#4C78A8")
    ax.set_ylabel("Accuracy")
    ax.set_title("Execution Accuracy by Question Type")
    ax.set_ylim(0, 1.05)
    for bar, count in zip(bars, counts, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"n={count}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_by_question_type.png", dpi=150)
    plt.close()

    # Chart 2: Error rate by turn position
    turns = sorted(data["error_rate_by_turn"].keys(), key=int)
    error_rates = [data["error_rate_by_turn"][t] for t in turns]
    turn_labels = [f"Turn {int(t) + 1}" for t in turns]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(turn_labels, error_rates, color="#E45756")
    ax.set_ylabel("Error Rate")
    ax.set_title("Error Rate by Turn Position")
    ax.set_ylim(0, max(error_rates + [0.1]) * 1.2)
    for bar, t in zip(bars, turns, strict=False):
        count = data["by_turn_index"].get(t, {}).get("count", 0)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"n={count}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(output_dir / "error_rate_by_turn.png", dpi=150)
    plt.close()

    print(f"Charts saved to {output_dir}/")
