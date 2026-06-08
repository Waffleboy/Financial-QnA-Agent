"""Tests for src/data/loader.py - DataLoader."""

import json

import pytest

from src.data.loader import DataLoader


class TestSplitFiltering:
    def test_record_ids_by_split(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        dev_ids = loader.record_ids_by_split("dev")
        train_ids = loader.record_ids_by_split("train")
        assert len(dev_ids) == 2
        assert len(train_ids) == 1
        assert "Single_TEST/2024/page_1.pdf-1" in dev_ids
        assert "Single_TEST/2024/page_2.pdf-1" in dev_ids
        assert "Single_TEST/2024/page_3.pdf-1" in train_ids
        assert set(dev_ids).isdisjoint(set(train_ids))

    def test_unknown_split_raises(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(KeyError):
            loader.record_ids_by_split("nonexistent")


class TestDataLoaderInit:
    def test_loads_valid_dataset(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        assert len(loader.record_ids) == 3

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Dataset file not found"):
            DataLoader(path=tmp_path / "nonexistent.json")

    def test_invalid_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Failed to parse dataset JSON"):
            DataLoader(path=p)

    def test_top_level_not_dict(self, tmp_path):
        p = tmp_path / "array.json"
        p.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match="Expected top-level JSON object"):
            DataLoader(path=p)

    def test_no_valid_records(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text(json.dumps({"test": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="No valid records found"):
            DataLoader(path=p)

    def test_skips_non_list_splits(self, tmp_path):
        data = {
            "metadata": "not a list",
            "test": [
                {
                    "id": "rec1",
                    "doc": {"table": {"A": {"r": 1}}, "pre_text": "", "post_text": ""},
                    "dialogue": {
                        "conv_questions": ["q"],
                        "conv_answers": ["a"],
                        "turn_program": ["p"],
                        "executed_answers": ["e"],
                    },
                },
            ],
        }
        p = tmp_path / "mixed.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        loader = DataLoader(path=p)
        assert len(loader.record_ids) == 1

    def test_skips_records_without_id(self, tmp_path):
        data = {
            "test": [{"no_id_field": True}, {"id": "valid", "doc": {}, "dialogue": {}}]
        }
        p = tmp_path / "noid.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        loader = DataLoader(path=p)
        assert len(loader.record_ids) == 1
        assert loader.record_ids[0] == "valid"


class TestGetRecord:
    def test_get_by_string_id(self, sample_dataset_path, sample_record):
        loader = DataLoader(path=sample_dataset_path)
        record = loader.get_record("Single_TEST/2024/page_1.pdf-1")
        assert record["id"] == sample_record["id"]

    def test_get_by_index(self, sample_dataset_path, sample_record):
        loader = DataLoader(path=sample_dataset_path)
        record = loader.get_record(0)
        assert record["id"] == sample_record["id"]

    def test_get_second_by_index(self, sample_dataset_path, sample_record_2):
        loader = DataLoader(path=sample_dataset_path)
        record = loader.get_record(1)
        assert record["id"] == sample_record_2["id"]

    def test_index_out_of_range_high(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(IndexError, match="out of range"):
            loader.get_record(999)

    def test_index_out_of_range_negative(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(IndexError, match="out of range"):
            loader.get_record(-1)

    def test_string_id_not_found(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(KeyError, match="not found"):
            loader.get_record("nonexistent_id")

    def test_get_by_partial_id_unique_match(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        # "page_3.pdf-1" only appears in one record ID
        record = loader.get_record("page_3.pdf-1")
        assert record["id"] == "Single_TEST/2024/page_3.pdf-1"

    def test_get_by_partial_id_ambiguous_raises(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        # "TEST/2024" matches all 3 records
        with pytest.raises(KeyError, match="ambiguous"):
            loader.get_record("TEST/2024")

    def test_get_by_partial_id_no_match(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(KeyError, match="not found"):
            loader.get_record("ZZZZZ_no_match")


class TestRecordIds:
    def test_returns_all_ids(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        ids = loader.record_ids
        assert "Single_TEST/2024/page_1.pdf-1" in ids
        assert "Single_TEST/2024/page_2.pdf-1" in ids
        assert "Single_TEST/2024/page_3.pdf-1" in ids
        assert len(ids) == 3

    def test_returns_new_list_each_call(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        ids1 = loader.record_ids
        ids2 = loader.record_ids
        assert ids1 == ids2
        assert ids1 is not ids2  # new list each time


class TestFormatTable:
    def test_basic_table(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        table = {
            "Revenue": {"2023": 100000, "2022": 80000},
            "Expenses": {"2023": 60000, "2022": 50000},
        }
        result = loader.format_table(table)
        assert "Revenue" in result
        assert "Expenses" in result
        assert "2023" in result
        assert "2022" in result
        assert "100000" in result
        assert "80000" in result

    def test_has_markdown_structure(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        table = {"Col": {"Row": 42}}
        result = loader.format_table(table)
        lines = result.split("\n")
        assert lines[0].startswith("|")  # header
        assert "---" in lines[1]  # separator
        assert lines[2].startswith("|")  # data row

    def test_float_that_is_int_renders_without_decimal(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        table = {"Col": {"Row": 42.0}}
        result = loader.format_table(table)
        assert "42" in result
        assert "42.0" not in result

    def test_actual_float_renders_with_decimal(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        table = {"Col": {"Row": 3.14}}
        result = loader.format_table(table)
        assert "3.14" in result

    def test_empty_table_raises(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(ValueError, match="non-empty dict"):
            loader.format_table({})

    def test_non_dict_raises(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        with pytest.raises(ValueError, match="non-empty dict"):
            loader.format_table("not a dict")

    def test_missing_value_fills_empty(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        table = {
            "A": {"row1": 1, "row2": 2},
            "B": {"row1": 10},  # missing row2
        }
        result = loader.format_table(table)
        lines = result.split("\n")
        # row2 should exist with an empty cell for B
        row2_line = [line for line in lines if "row2" in line]
        assert len(row2_line) == 1


class TestFormatPrompt:
    def test_contains_xml_tags(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        prompt = loader.format_prompt(0)
        assert "<document>" in prompt
        assert "</document>" in prompt
        assert "<context>" in prompt
        assert "</context>" in prompt
        assert "<table>" in prompt
        assert "</table>" in prompt

    def test_contains_pre_and_post_text(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        prompt = loader.format_prompt(0)
        assert "The following table shows our financial results." in prompt
        assert "Revenue grew by 25% year over year." in prompt

    def test_contains_table_data(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        prompt = loader.format_prompt(0)
        assert "Revenue" in prompt
        assert "100000" in prompt

    def test_missing_doc_raises(self, tmp_path):
        data = {"test": [{"id": "nodoc"}]}
        p = tmp_path / "nodoc.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        loader = DataLoader(path=p)
        with pytest.raises(ValueError, match="missing 'doc' field"):
            loader.format_prompt("nodoc")

    def test_missing_table_in_doc_raises(self, tmp_path):
        data = {"test": [{"id": "notable", "doc": {"pre_text": "", "post_text": ""}}]}
        p = tmp_path / "notable.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        loader = DataLoader(path=p)
        with pytest.raises(ValueError, match="missing required field 'table'"):
            loader.format_prompt("notable")


class TestGetGoldAnswers:
    def test_returns_correct_qa_pairs(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        answers = loader.get_gold_answers(0)
        assert len(answers) == 2
        assert answers[0]["question"] == "What was the revenue in 2023?"
        assert answers[0]["answer"] == "100000"
        assert answers[0]["program"] == "100000"
        assert answers[0]["executed_answer"] == "100000"

    def test_second_record(self, sample_dataset_path):
        loader = DataLoader(path=sample_dataset_path)
        answers = loader.get_gold_answers(1)
        assert len(answers) == 1
        assert answers[0]["question"] == "What are total assets?"

    def test_missing_dialogue_raises(self, tmp_path):
        data = {"test": [{"id": "nodlg", "doc": {}}]}
        p = tmp_path / "nodlg.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        loader = DataLoader(path=p)
        with pytest.raises(ValueError, match="missing 'dialogue' field"):
            loader.get_gold_answers("nodlg")

    def test_missing_dialogue_keys_raises(self, tmp_path):
        data = {
            "test": [
                {
                    "id": "partial",
                    "dialogue": {
                        "conv_questions": ["q"],
                        # Missing other required keys
                    },
                },
            ],
        }
        p = tmp_path / "partial.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        loader = DataLoader(path=p)
        with pytest.raises(ValueError, match="missing required fields"):
            loader.get_gold_answers("partial")
