"""Shared fixtures for ConvFinQA tests.
This is just for unit testing and for sanity checks
"""

import json
import os
from pathlib import Path

import pytest

# Prevent real API calls / Langfuse instrumentation during tests
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "")


def make_record(
    record_id: str,
    table: dict,
    pre_text: str,
    post_text: str,
    questions: list[str],
    answers: list[str],
    programs: list[str],
    executed_answers: list[str],
) -> dict:
    """Build a ConvFinQA-shaped sample record for testing."""
    return {
        "id": record_id,
        "doc": {
            "table": table,
            "pre_text": pre_text,
            "post_text": post_text,
        },
        "dialogue": {
            "conv_questions": questions,
            "conv_answers": answers,
            "turn_program": programs,
            "executed_answers": executed_answers,
        },
    }


SAMPLE_RECORD = make_record(
    record_id="Single_TEST/2024/page_1.pdf-1",
    table={
        "Revenue": {"2023": 100000, "2022": 80000},
        "Expenses": {"2023": 60000, "2022": 50000},
    },
    pre_text="The following table shows our financial results.",
    post_text="Revenue grew by 25% year over year.",
    questions=[
        "What was the revenue in 2023?",
        "What was the percentage change in revenue?",
    ],
    answers=["100000", "25%"],
    programs=["100000", "subtract(100000, 80000), divide(#0, 80000)"],
    executed_answers=["100000", "0.25"],
)

SAMPLE_RECORD_2 = make_record(
    record_id="Single_TEST/2024/page_2.pdf-1",
    table={"Assets": {"Current": 5000, "Non-current": 15000}},
    pre_text="Balance sheet summary.",
    post_text="Total assets increased.",
    questions=["What are total assets?"],
    answers=["20000"],
    programs=["add(5000, 15000)"],
    executed_answers=["20000"],
)

SAMPLE_RECORD_3 = make_record(
    record_id="Single_TEST/2024/page_3.pdf-1",
    table={"Liabilities": {"Current": 3000, "Non-current": 7000}},
    pre_text="Liability overview.",
    post_text="Total liabilities were stable.",
    questions=["What are total liabilities?"],
    answers=["10000"],
    programs=["add(3000, 7000)"],
    executed_answers=["10000"],
)

SAMPLE_DATASET = {"dev": [SAMPLE_RECORD, SAMPLE_RECORD_2], "train": [SAMPLE_RECORD_3]}


@pytest.fixture
def sample_dataset_path(tmp_path: Path) -> Path:
    """Write a sample dataset JSON to a temp file and return the path."""
    p = tmp_path / "dataset.json"
    p.write_text(json.dumps(SAMPLE_DATASET), encoding="utf-8")
    return p


@pytest.fixture
def sample_record() -> dict:
    return SAMPLE_RECORD.copy()


@pytest.fixture
def sample_record_2() -> dict:
    return SAMPLE_RECORD_2.copy()
