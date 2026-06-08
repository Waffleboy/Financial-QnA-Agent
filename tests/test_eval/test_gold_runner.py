"""Tests for gold replay runner (Mode A)."""

from unittest.mock import MagicMock

import pytest

from eval.config import EvalConfig
from eval.gold_runner import GoldRunner


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.load_record = MagicMock(return_value="test-record-id")
    agent.reset = MagicMock()
    return agent


@pytest.fixture
def mock_loader(sample_dataset_path):
    from src.data.loader import DataLoader

    return DataLoader(path=sample_dataset_path)


class TestGoldRunner:
    def test_single_record_all_correct(self, mock_agent, mock_loader):
        """Agent answers both questions correctly for record 0."""
        mock_agent.chat = MagicMock(
            side_effect=["The revenue was 100000.", "The change was 25%."]
        )

        config = EvalConfig(max_records=1, split="dev", batch_size=1)
        runner = GoldRunner(agent=mock_agent, loader=mock_loader, config=config)
        results = runner.run()

        assert len(results) == 2
        assert results[0].is_correct is True
        assert results[0].question_type == "pure_lookup"
        assert results[1].is_correct is True
        assert results[1].question_type == "percentage/ratio"
        mock_agent.load_record.assert_called_once()
        mock_agent.reset.assert_called()

    def test_single_record_second_wrong(self, mock_agent, mock_loader):
        mock_agent.chat = MagicMock(side_effect=["100000", "The change was 50%."])
        config = EvalConfig(max_records=1, split="dev", batch_size=1)
        runner = GoldRunner(agent=mock_agent, loader=mock_loader, config=config)
        results = runner.run()
        assert results[0].is_correct is True
        assert results[1].is_correct is False

    def test_multiple_records(self, mock_agent, mock_loader):
        mock_agent.chat = MagicMock(side_effect=["100000", "25%", "20000"])
        config = EvalConfig(max_records=None, split="dev", batch_size=1)
        runner = GoldRunner(agent=mock_agent, loader=mock_loader, config=config)
        results = runner.run()
        assert len(results) == 3
        assert mock_agent.load_record.call_count == 2

    def test_unparseable_response(self, mock_agent, mock_loader):
        mock_agent.chat = MagicMock(side_effect=["I'm not sure.", "25%"])
        config = EvalConfig(max_records=1, split="dev", batch_size=1)
        runner = GoldRunner(agent=mock_agent, loader=mock_loader, config=config)
        results = runner.run()
        assert results[0].is_correct is False
        assert results[0].predicted_answer is None

    def test_results_have_correct_record_id(self, mock_agent, mock_loader):
        mock_agent.chat = MagicMock(side_effect=["100000", "25%"])
        config = EvalConfig(max_records=1, split="dev", batch_size=1)
        runner = GoldRunner(agent=mock_agent, loader=mock_loader, config=config)
        results = runner.run()
        assert results[0].record_id == "Single_TEST/2024/page_1.pdf-1"
        assert results[0].turn_index == 0
        assert results[1].turn_index == 1

    def test_respects_split(self):
        mock_loader = MagicMock()
        mock_loader.record_ids_by_split = MagicMock(return_value=["r1"])
        mock_loader.get_gold_answers = MagicMock(
            return_value=[{"question": "q", "executed_answer": 1.0, "program": "1.0"}]
        )
        mock_loader.get_question_category = MagicMock(return_value=None)
        mock_agent = MagicMock()
        mock_agent.reset = MagicMock()
        mock_agent.load_record = MagicMock()
        mock_agent.chat = MagicMock(return_value="1")
        runner = GoldRunner(
            agent=mock_agent,
            loader=mock_loader,
            config=EvalConfig(split="dev", batch_size=1),
        )
        runner.run()
        mock_loader.record_ids_by_split.assert_called_once_with("dev")

    def test_explicit_record_ids(self, mock_agent, mock_loader):
        """run() accepts an explicit list of record IDs, bypassing split logic."""
        mock_agent.chat = MagicMock(side_effect=["20000"])
        config = EvalConfig(split="dev", batch_size=1)
        runner = GoldRunner(agent=mock_agent, loader=mock_loader, config=config)
        results = runner.run(record_ids=["Single_TEST/2024/page_2.pdf-1"])
        assert len(results) == 1
        assert results[0].record_id == "Single_TEST/2024/page_2.pdf-1"
