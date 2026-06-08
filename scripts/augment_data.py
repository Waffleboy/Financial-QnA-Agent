"""Pre-compute question categories for every turn in the dataset.

Writes data/question_categories.csv with columns:
    record_id, turn_index, question, category, split

Usage:
    python scripts/augment_data.py
"""

import csv
import json
from pathlib import Path

from eval.metrics import classify_program_type

DATA_PATH = Path(__file__).parent.parent / "data" / "convfinqa_dataset.json"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "question_categories.csv"


def main() -> None:
    """Generate question_categories.csv from the ConvFinQA dataset."""
    with open(DATA_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    rows: list[dict[str, str | int]] = []
    for split_name, records in dataset.items():
        if not isinstance(records, list):
            continue
        for record in records:
            record_id = record.get("id")
            if not record_id:
                continue
            dialogue = record.get("dialogue", {})
            questions = dialogue.get("conv_questions", [])
            programs = dialogue.get("turn_program", [])
            for turn_idx, (question, program) in enumerate(
                zip(questions, programs, strict=True)
            ):
                rows.append(
                    {
                        "record_id": record_id,
                        "turn_index": turn_idx,
                        "question": question,
                        "category": classify_program_type(program),
                        "split": split_name,
                    }
                )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["record_id", "turn_index", "question", "category", "split"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    from collections import Counter

    counts = Counter(r["category"] for r in rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")
    print("Category distribution:")
    for cat, n in counts.most_common():
        print(f"  {cat:<15} {n:>5}  ({n / len(rows):.1%})")


if __name__ == "__main__":
    main()
