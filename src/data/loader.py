"""Data loader for ConvFinQA dataset.

Loads records by ID and formats them into structured prompts
for LLM consumption.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, TypedDict, cast

from src.core.logger import get_logger

logger = get_logger(__name__)

DATA_PATH = Path(__file__).parent.parent.parent / "data" / "convfinqa_dataset.json"
CATEGORIES_PATH = (
    Path(__file__).parent.parent.parent / "data" / "question_categories.csv"
)


class DialogueData(TypedDict):
    conv_questions: list[str]
    conv_answers: list[str]
    turn_program: list[str]
    executed_answers: list[float | int | str]
    qa_split: list[int]


class DocumentData(TypedDict):
    pre_text: str
    post_text: str
    table: dict[str, dict[str, float | str | int]]


class Record(TypedDict, total=False):
    id: str  # noqa: A003 - matches dataset schema
    doc: DocumentData
    dialogue: DialogueData
    features: dict[str, Any]


class DataLoader:
    """
    This is a utility class for managing and formatting the cleaned ConvFinQA dataset records.

    This class can:
    1) load cleaned ConvFinQA records from a JSON file,
    2) retrieve records by ID or index,
    3) format financial tables into markdown,
    4) prepare structured prompts for the LLM for effective answering.

    Attributes:
        _records (dict[str, Record]): A mapping of record IDs to their corresponding
            Record dictionaries containing document, table, and dialogue information.
        _index (list[str]): An ordered list of record IDs maintained for numeric indexing
            support, allowing access to records by 0-based position.

    Methods:
        record_ids: Property that returns all available record IDs in the dataset.
        get_record(record_id): Retrieve a record by string ID or numeric index.
        format_table(table): Convert nested table dictionary structure into markdown format.
        format_prompt(record_id): Generate a structured XML-formatted prompt for LLM inference,
            combining document context and tabular data.
        get_gold_answers(record_id): Extract gold standard Q&A pairs with their corresponding
            programs and executed answers for a given record.

    Example:
        loader = DataLoader()
        prompt = loader.format_prompt("Single_JKHY/2014/page_30.pdf-2")
        answers = loader.get_gold_answers(0)
    """

    def __init__(
        self, path: Path = DATA_PATH, categories_path: Path = CATEGORIES_PATH
    ) -> None:
        self._records: dict[str, Record] = {}
        self._index: list[str] = []
        self._split_index: dict[str, list[str]] = defaultdict(list)
        # (record_id, turn_index) -> category
        self._categories: dict[tuple[str, int], str] = {}
        # category -> list of record_ids that contain at least one turn of that category
        self._records_by_category: dict[str, list[str]] = defaultdict(list)
        self._load(path)
        self._load_categories(categories_path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}. "
                f"Ensure the ConvFinQA dataset JSON is placed at this location."
            )
        try:
            with open(path, encoding="utf-8") as f:
                dataset = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse dataset JSON at {path}: {e}") from e

        if not isinstance(dataset, dict):
            raise ValueError(
                f"Expected top-level JSON object in dataset, got {type(dataset).__name__}"
            )

        for split_name, split in dataset.items():
            if not isinstance(split, list):
                logger.warning(
                    "Skipping non-list split '%s' (type: %s)",
                    split_name,
                    type(split).__name__,
                )
                continue
            for record in split:
                if not isinstance(record, dict) or "id" not in record:
                    logger.warning(
                        "Skipping malformed record (missing 'id'): %s",
                        type(record).__name__,
                    )
                    continue
                self._records[record["id"]] = cast(Record, record)
                self._index.append(record["id"])
                self._split_index[split_name].append(record["id"])

        if not self._records:
            raise ValueError(f"No valid records found in dataset at {path}")

        logger.info("Loaded %d records", len(self._records))

    def _load_categories(self, path: Path) -> None:
        """Load pre-computed question categories from CSV."""
        if not path.exists():
            logger.warning(
                "Categories file not found at %s. Run 'python scripts/augment_data.py' to generate it.",
                path,
            )
            return
        seen_records: dict[str, set[str]] = defaultdict(set)
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["record_id"], int(row["turn_index"]))
                self._categories[key] = row["category"]
                seen_records[row["category"]].add(row["record_id"])
        for category, record_ids in seen_records.items():
            self._records_by_category[category] = sorted(record_ids)
        logger.info("Loaded categories for %d turns", len(self._categories))

    def get_question_category(self, record_id: str, turn_index: int) -> str | None:
        """Return the pre-computed category for a specific turn, or None if not available."""
        return self._categories.get((record_id, turn_index))

    def record_ids_by_category(self, split: str) -> dict[str, list[str]]:
        """Return record IDs grouped by question category for a given split.

        A record appears under a category if it has at least one turn of that category.
        """
        split_ids = set(self.record_ids_by_split(split))
        result: dict[str, list[str]] = {}
        for category, record_ids in self._records_by_category.items():
            filtered = [r for r in record_ids if r in split_ids]
            if filtered:
                result[category] = filtered
        return result

    @property
    def record_ids(self) -> list[str]:
        """Return all available record IDs."""
        return list(self._records.keys())

    def record_ids_by_split(self, split: str) -> list[str]:
        """Return record IDs belonging to a specific dataset split."""
        if split not in self._split_index:
            raise KeyError(
                f"Unknown split '{split}'. Available: {list(self._split_index)}"
            )
        return list(self._split_index[split])

    def get_record(self, record_id: str | int) -> Record:
        """Return the raw record dict for a given ID.

        Can query by numeric index (0-based) or by the actual string ID
        eg 'Single_JKHY/2014/page_30.pdf-2'.
        """
        if isinstance(record_id, int):
            if record_id < 0 or record_id >= len(self._index):
                raise IndexError(
                    f"Index {record_id} out of range. "
                    f"Valid range: 0-{len(self._index) - 1}"
                )
            return self._records[self._index[record_id]]

        if record_id not in self._records:
            matches = [rid for rid in self._records if record_id in rid]
            if len(matches) == 1:
                logger.warning(
                    "Partial ID '%s' resolved to '%s' via substring match",
                    record_id,
                    matches[0],
                )
                return self._records[matches[0]]
            if len(matches) > 1:
                raise KeyError(
                    f"Partial ID '{record_id}' is ambiguous - matched {len(matches)} records: "
                    f"{matches[:10]}{'...' if len(matches) > 10 else ''}"
                )
            raise KeyError(
                f"Record '{record_id}' not found. Use .record_ids to see available IDs."
            )
        return self._records[record_id]

    def format_table(self, table: dict[str, dict[str, float | str | int]]) -> str:
        """Convert the nested table dict into a markdown table.

        Input shape: {column_name: {row_label: value, ...}, ...}
        Output: markdown table with columns as headers and rows as data rows.
        """
        if not isinstance(table, dict) or not table:
            raise ValueError("Table must be a non-empty dict")

        columns = list(table.keys())
        row_labels = list(
            dict.fromkeys(label for col in table.values() for label in col)
        )

        # header
        header = "| | " + " | ".join(columns) + " |"
        separator = "|---|" + "|".join("---" for _ in columns) + "|"

        # data rows
        rows = []
        for label in row_labels:
            values = []
            for col in columns:
                val = table[col].get(label, "")
                if isinstance(val, float) and val == int(val):
                    values.append(str(int(val)))
                else:
                    values.append(str(val))
            rows.append(f"| {label} | " + " | ".join(values) + " |")

        return "\n".join([header, separator, *rows])

    def format_prompt(self, record_id: str | int) -> str:
        """Format a record into a structured prompt for the LLM."""
        record = self.get_record(record_id)
        doc = record.get("doc")
        if not isinstance(doc, dict):
            raise ValueError(
                f"Record '{record_id}' is missing 'doc' field or it is not a dict"
            )

        for key in ("table", "pre_text", "post_text"):
            if key not in doc:
                raise ValueError(
                    f"Record '{record_id}' doc is missing required field '{key}'"
                )

        table_md = self.format_table(doc["table"])

        return (
            "<document>\n"
            "<context>\n"
            f"{doc['pre_text']}\n"
            "</context>\n"
            "\n"
            "<table>\n"
            f"{table_md}\n"
            "</table>\n"
            "\n"
            "<context>\n"
            f"{doc['post_text']}\n"
            "</context>\n"
            "</document>"
        )

    def get_gold_answers(self, record_id: str | int) -> list[dict[str, Any]]:
        """Return the gold Q&A pairs for a record."""
        record = self.get_record(record_id)
        dialogue = record.get("dialogue")
        if not isinstance(dialogue, dict):
            raise ValueError(
                f"Record '{record_id}' is missing 'dialogue' field or it is not a dict"
            )

        required_keys = (
            "conv_questions",
            "conv_answers",
            "turn_program",
            "executed_answers",
        )
        missing = [k for k in required_keys if k not in dialogue]
        if missing:
            raise ValueError(
                f"Record '{record_id}' dialogue is missing required fields: {', '.join(missing)}"
            )

        return [
            {
                "question": q,
                "answer": a,
                "program": p,
                "executed_answer": e,
            }
            for q, a, p, e in zip(
                dialogue["conv_questions"],
                dialogue["conv_answers"],
                dialogue["turn_program"],
                dialogue["executed_answers"],
                strict=True,
            )
        ]
