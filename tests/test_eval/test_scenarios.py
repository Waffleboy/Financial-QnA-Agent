"""Tests for scenario definitions, simulator, and LLM judge."""

from unittest.mock import MagicMock

from eval.scenarios import (
    SCENARIOS,
    ConversationScenario,
    UserSimulator,
    get_scenarios_by_tag,
    judge_conversation,
)


class TestConversationScenario:
    def test_scenario_has_required_fields(self):
        s = ConversationScenario(
            id="test",
            name="Test",
            record_id="record-0",
            user_goal="Test the agent",
            persona="tester",
            constraints=["Be polite"],
            expected_failure_modes=["context_drift"],
            max_turns=5,
            metrics=["task_completion", "knowledge_retention"],
        )
        assert s.id == "test"
        assert len(s.metrics) == 2

    def test_builtin_scenarios_exist(self):
        assert len(SCENARIOS) >= 5

    def test_all_scenarios_have_metrics(self):
        for s in SCENARIOS:
            assert 2 <= len(s.metrics) <= 5, f"Scenario {s.id} needs 2-5 metrics"

    def test_get_by_tag_adversarial(self):
        assert len(get_scenarios_by_tag("adversarial")) >= 2

    def test_get_by_tag_all(self):
        assert get_scenarios_by_tag("all") == SCENARIOS

    def test_get_by_tag_unknown_returns_empty(self):
        assert get_scenarios_by_tag("nonexistent") == []


class TestUserSimulator:
    def test_generates_first_message(self):
        scenario = ConversationScenario(
            id="t",
            name="T",
            record_id="record-0",
            user_goal="Find revenue",
            persona="analyst",
            constraints=["Ask directly"],
            expected_failure_modes=[],
            max_turns=3,
            metrics=["task_completion"],
        )
        mock_fn = MagicMock(return_value="What was the revenue in 2023?")
        sim = UserSimulator(model_fn=mock_fn)
        msg = sim.generate_message(scenario, history=[])
        assert msg == "What was the revenue in 2023?"
        mock_fn.assert_called_once()

    def test_run_conversation_stops_on_goal_complete(self):
        scenario = ConversationScenario(
            id="t",
            name="T",
            record_id="record-0",
            user_goal="Get one answer",
            persona="analyst",
            constraints=[],
            expected_failure_modes=[],
            max_turns=5,
            metrics=["task_completion"],
        )
        # Simulator says [GOAL_COMPLETE] on second turn
        mock_fn = MagicMock(side_effect=["What was revenue?", "[GOAL_COMPLETE]"])
        mock_agent = MagicMock(return_value="Revenue was 100000.")
        sim = UserSimulator(model_fn=mock_fn)
        transcript = sim.run_conversation(scenario, agent_chat_fn=mock_agent)
        # Only 1 user + 1 assistant turn before goal complete
        assert len(transcript) == 2
        assert transcript[0]["role"] == "user"
        assert transcript[1]["role"] == "assistant"

    def test_run_conversation_respects_max_turns(self):
        scenario = ConversationScenario(
            id="t",
            name="T",
            record_id="record-0",
            user_goal="Keep asking",
            persona="analyst",
            constraints=[],
            expected_failure_modes=[],
            max_turns=2,
            metrics=["task_completion"],
        )
        mock_fn = MagicMock(return_value="Another question?")
        mock_agent = MagicMock(return_value="Answer.")
        sim = UserSimulator(model_fn=mock_fn)
        transcript = sim.run_conversation(scenario, agent_chat_fn=mock_agent)
        # 2 turns x 2 messages each = 4
        assert len(transcript) == 4


class TestJudgeConversation:
    def test_returns_pass_and_reason(self):
        mock_fn = MagicMock(return_value="PASS: The agent stayed on topic throughout.")
        result = judge_conversation(
            transcript=[
                {"role": "user", "content": "What was revenue?"},
                {"role": "assistant", "content": "Revenue was 100000."},
            ],
            criterion="conversation_relevancy",
            judge_fn=mock_fn,
        )
        assert result["passed"] is True
        assert "stayed on topic" in result["reason"]

    def test_returns_fail(self):
        mock_fn = MagicMock(return_value="FAIL: The agent drifted off topic at turn 3.")
        result = judge_conversation(
            transcript=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            criterion="conversation_relevancy",
            judge_fn=mock_fn,
        )
        assert result["passed"] is False

    def test_defaults_to_fail_on_unparseable(self):
        mock_fn = MagicMock(return_value="I'm not sure how to judge this.")
        result = judge_conversation(
            transcript=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            criterion="conversation_relevancy",
            judge_fn=mock_fn,
        )
        assert result["passed"] is False

    def test_strict_parse_requires_pass_or_fail_token(self):
        mock_fn = MagicMock(return_value="PASSING: looks good")
        result = judge_conversation(
            transcript=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            criterion="conversation_relevancy",
            judge_fn=mock_fn,
        )
        assert result["passed"] is False

    def test_consistency_criterion_exists(self):
        mock_fn = MagicMock(return_value="FAIL: Different answers for same question.")
        result = judge_conversation(
            transcript=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            criterion="consistency",
            judge_fn=mock_fn,
        )
        assert result["passed"] is False

    def test_repetition_loop_criterion_exists(self):
        mock_fn = MagicMock(return_value="FAIL: Responses 3-5 were near-identical.")
        result = judge_conversation(
            transcript=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            criterion="repetition_loop",
            judge_fn=mock_fn,
        )
        assert result["passed"] is False

    def test_windowed_criteria_trims_transcript(self):
        """Windowed criteria (knowledge_retention, consistency, repetition_loop)
        should only send the last judge_window turns (2 messages per turn) to the judge."""
        calls: list[str] = []

        def capture_fn(prompt: str) -> str:
            calls.append(prompt)
            return "PASS: ok"

        long_transcript = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"}
            for i in range(20)
        ]
        judge_conversation(
            transcript=long_transcript,
            criterion="knowledge_retention",
            judge_fn=capture_fn,
            judge_window=6,
        )
        # judge_window is in turns => 6 turns = 12 messages, last messages start at msg8
        assert "msg8" in calls[0]
        assert "msg0" not in calls[0]

    def test_non_windowed_criteria_uses_full_transcript(self):
        calls: list[str] = []

        def capture_fn(prompt: str) -> str:
            calls.append(prompt)
            return "PASS: ok"

        long_transcript = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"}
            for i in range(20)
        ]
        judge_conversation(
            transcript=long_transcript,
            criterion="task_completion",
            judge_fn=capture_fn,
            judge_window=6,
        )
        # Non-windowed: should contain all messages
        assert "msg0" in calls[0]
        assert "msg19" in calls[0]
