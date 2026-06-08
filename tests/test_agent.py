"""Tests for src/agent/agent.py - ConvFinQAAgent.

Full e2e test is TestChatFullFlow::test_multi_turn_conversation
"""

import os
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai import FinalResultEvent, FunctionToolCallEvent, FunctionToolResultEvent
from pydantic_ai.exceptions import AgentRunError, ContentFilterError, ModelHTTPError

from src.agent.pre_post_hooks import (
    UNSAFE_RESPONSE_MESSAGE,
    RateLimiter,
    RateLimitExceededError,
    guardrail_response,
)

# Patch get_model before importing agent module so it doesn't try to connect
with patch.dict(os.environ, {"MODEL": "gpt-4o"}, clear=False):
    from src.agent.agent import (
        AgentDeps,
        ConvFinQAAgent,
        _calculator,
        _load_document,
        add_document_context,
    )
    from src.data.loader import DataLoader


@pytest.fixture
def loader(sample_dataset_path):
    """Create a DataLoader from sample data."""
    return DataLoader(path=sample_dataset_path)


@pytest.fixture
def agent_instance(loader):
    """Create a ConvFinQAAgent with sample loader."""
    return ConvFinQAAgent(loader=loader)


class TestAgentDeps:
    def test_defaults(self, loader):
        deps = AgentDeps(loader=loader)
        assert deps.loader is loader
        assert deps.current_record_id is None

    def test_custom_record_id(self, loader):
        deps = AgentDeps(loader=loader, current_record_id="test_id")
        assert deps.current_record_id == "test_id"


class TestConvFinQAAgentInit:
    def test_default_init(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        assert agent._loader is loader
        assert agent._pre_hooks == []
        assert agent._post_hooks == []
        assert agent._history == []
        assert agent.current_record_id is None

    def test_custom_hooks(self, loader):
        pre = [lambda m: m]
        post = [lambda m, r: r]
        agent = ConvFinQAAgent(loader=loader, pre_hooks=pre, post_hooks=post)
        assert agent._pre_hooks is pre
        assert agent._post_hooks is post


class TestLoadRecord:
    def test_load_by_index(self, agent_instance):
        actual_id = agent_instance.load_record(0)
        assert actual_id == "Single_TEST/2024/page_1.pdf-1"
        assert agent_instance.current_record_id == "Single_TEST/2024/page_1.pdf-1"

    def test_load_by_string_id(self, agent_instance):
        actual_id = agent_instance.load_record("Single_TEST/2024/page_2.pdf-1")
        assert actual_id == "Single_TEST/2024/page_2.pdf-1"

    def test_load_clears_history(self, agent_instance):
        agent_instance._history = [MagicMock()]
        agent_instance.load_record(0)
        assert agent_instance._history == []

    def test_load_invalid_record(self, agent_instance):
        with pytest.raises(KeyError):
            agent_instance.load_record("nonexistent")


class TestReset:
    def test_reset_clears_state(self, agent_instance):
        agent_instance.load_record(0)
        agent_instance._history = [MagicMock()]
        agent_instance.reset()
        assert agent_instance.current_record_id is None
        assert agent_instance._history == []


class TestPreHooks:
    def test_pre_hooks_transform_message(self, loader):
        def uppercase_hook(msg):
            return msg.upper()

        agent = ConvFinQAAgent(loader=loader, pre_hooks=[uppercase_hook])
        result = agent._run_pre_hooks("hello")
        assert result == "HELLO"

    def test_pre_hooks_chain(self, loader):
        def add_prefix(msg):
            return "PREFIX:" + msg

        def add_suffix(msg):
            return msg + ":SUFFIX"

        agent = ConvFinQAAgent(loader=loader, pre_hooks=[add_prefix, add_suffix])
        result = agent._run_pre_hooks("test")
        assert result == "PREFIX:test:SUFFIX"

    def test_pre_hook_rate_limit_error_propagates(self, loader):
        def always_rate_limit(msg):
            raise RateLimitExceededError(1, 60)

        agent = ConvFinQAAgent(loader=loader, pre_hooks=[always_rate_limit])
        with pytest.raises(RateLimitExceededError):
            agent._run_pre_hooks("msg")

    def test_pre_hook_other_error_skipped(self, loader):
        def broken_hook(msg):
            raise RuntimeError("broken")

        def working_hook(msg):
            return msg + "_ok"

        agent = ConvFinQAAgent(loader=loader, pre_hooks=[broken_hook, working_hook])
        # The broken hook is skipped, message passes unchanged to working hook
        result = agent._run_pre_hooks("test")
        assert result == "test_ok"


class TestPostHooks:
    def test_post_hooks_transform_response(self, loader):
        def upper_response(_msg, resp):
            return resp.upper()

        agent = ConvFinQAAgent(loader=loader, post_hooks=[upper_response])
        result = agent._run_post_hooks("q", "answer")
        assert result == "ANSWER"

    def test_post_hooks_chain(self, loader):
        def hook1(_msg, resp):
            return resp + "_h1"

        def hook2(_msg, resp):
            return resp + "_h2"

        agent = ConvFinQAAgent(loader=loader, post_hooks=[hook1, hook2])
        result = agent._run_post_hooks("q", "base")
        assert result == "base_h1_h2"

    def test_post_hook_error_skipped(self, loader):
        def broken(_msg, resp):
            raise RuntimeError("boom")

        def working(_msg, resp):
            return resp + "_ok"

        agent = ConvFinQAAgent(loader=loader, post_hooks=[broken, working])
        result = agent._run_post_hooks("q", "test")
        assert result == "test_ok"


class TestChatFullFlow:
    """End-to-end flow test with mocked LLM: load, chat, multi-turn, reset."""

    def test_multi_turn_conversation(self, loader):
        agent_inst = ConvFinQAAgent(
            loader=loader,
            pre_hooks=[RateLimiter(max_calls=10, period=60)],
            post_hooks=[guardrail_response],
        )

        # Load a record
        actual_id = agent_inst.load_record(0)
        assert actual_id == "Single_TEST/2024/page_1.pdf-1"
        assert agent_inst.current_record_id == "Single_TEST/2024/page_1.pdf-1"
        assert agent_inst._history == []

        # Turn 1: first question
        turn1_messages = [MagicMock(name="turn1_msg")]
        mock_result_1 = MagicMock()
        mock_result_1.output = "The revenue in 2023 was $100,000."
        mock_result_1.all_messages.return_value = turn1_messages

        with patch(
            "src.agent.agent.agent.run_sync", return_value=mock_result_1
        ) as mock_run:
            response_1 = agent_inst.chat("What was the revenue in 2023?")
            # Verify run_sync was called with current history (empty for first turn)
            call_kwargs = mock_run.call_args
            assert call_kwargs.kwargs["message_history"] == []

        assert response_1 == "The revenue in 2023 was $100,000."
        assert agent_inst._history == turn1_messages

        # Turn 2: follow-up question - history from turn 1 should be passed
        turn2_messages = [MagicMock(name="turn2_msg_1"), MagicMock(name="turn2_msg_2")]
        mock_result_2 = MagicMock()
        mock_result_2.output = "The revenue increased by 25%."
        mock_result_2.all_messages.return_value = turn2_messages

        with patch(
            "src.agent.agent.agent.run_sync", return_value=mock_result_2
        ) as mock_run:
            response_2 = agent_inst.chat("What was the percentage change?")
            call_kwargs = mock_run.call_args
            assert call_kwargs.kwargs["message_history"] == turn1_messages

        assert response_2 == "The revenue increased by 25%."
        assert agent_inst._history == turn2_messages

        # Load a different record - history should reset
        agent_inst.load_record(1)
        assert agent_inst._history == []
        assert agent_inst.current_record_id == "Single_TEST/2024/page_2.pdf-1"

        # Turn 3: question on new record, fresh history
        mock_result_3 = MagicMock()
        mock_result_3.output = "Total assets are $20,000."
        mock_result_3.all_messages.return_value = [MagicMock()]

        with patch(
            "src.agent.agent.agent.run_sync", return_value=mock_result_3
        ) as mock_run:
            response_3 = agent_inst.chat("What are total assets?")
            call_kwargs = mock_run.call_args
            assert call_kwargs.kwargs["message_history"] == []

        assert response_3 == "Total assets are $20,000."

        # Reset clears everything
        agent_inst.reset()
        assert agent_inst.current_record_id is None
        assert agent_inst._history == []


class TestChatErrorHandling:
    """Test chat method's error handling by mocking the pydantic-ai agent."""

    def test_content_filter_error(self, agent_instance):
        agent_instance.load_record(0)
        with patch(
            "src.agent.agent.agent.run_sync", side_effect=ContentFilterError("blocked")
        ):
            result = agent_instance.chat("test")
            assert result == UNSAFE_RESPONSE_MESSAGE

    def test_model_http_error(self, agent_instance):
        agent_instance.load_record(0)
        mock_error = ModelHTTPError(
            status_code=429, model_name="test", body="rate limited"
        )
        with patch("src.agent.agent.agent.run_sync", side_effect=mock_error):
            result = agent_instance.chat("test")
            assert "HTTP 429" in result

    def test_agent_run_error(self, agent_instance):
        agent_instance.load_record(0)
        with patch("src.agent.agent.agent.run_sync", side_effect=AgentRunError("fail")):
            result = agent_instance.chat("test")
            assert "something went wrong" in result

    def test_chat_runs_hooks(self, loader):
        calls = []

        def pre_hook(msg):
            calls.append(("pre", msg))
            return msg

        def post_hook(msg, resp):
            calls.append(("post", msg, resp))
            return resp

        agent = ConvFinQAAgent(
            loader=loader, pre_hooks=[pre_hook], post_hooks=[post_hook]
        )
        agent.load_record(0)

        mock_result = MagicMock()
        mock_result.output = "response text"
        mock_result.all_messages.return_value = []

        with patch("src.agent.agent.agent.run_sync", return_value=mock_result):
            result = agent.chat("hello")

        assert ("pre", "hello") in calls
        assert ("post", "hello", "response text") in calls
        assert result == "response text"

    def test_chat_updates_history(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)

        mock_messages = [MagicMock()]
        mock_result = MagicMock()
        mock_result.output = "ok"
        mock_result.all_messages.return_value = mock_messages

        with patch("src.agent.agent.agent.run_sync", return_value=mock_result):
            agent.chat("hello")

        assert agent._history == mock_messages


class TestChatStream:
    @pytest.mark.asyncio
    async def test_stream_yields_text(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)

        mock_stream = AsyncMock()
        mock_stream.stream_text = MagicMock(
            return_value=_async_gen(["Hello", " world"])
        )
        mock_stream.all_messages.return_value = []

        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_stream)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("src.agent.agent.agent.run_stream", return_value=mock_ctx):
            chunks = []
            async for text in agent.chat_stream("test"):
                chunks.append(text)

        assert chunks == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_stream_content_filter_error(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)

        with patch(
            "src.agent.agent.agent.run_stream",
            side_effect=ContentFilterError("blocked"),
        ):
            chunks = []
            async for text in agent.chat_stream("test"):
                chunks.append(text)

        assert chunks == [UNSAFE_RESPONSE_MESSAGE]


class TestCurrentRecordId:
    def test_none_before_load(self, agent_instance):
        assert agent_instance.current_record_id is None

    def test_set_after_load(self, agent_instance):
        agent_instance.load_record(0)
        assert agent_instance.current_record_id == "Single_TEST/2024/page_1.pdf-1"

    def test_none_after_reset(self, agent_instance):
        agent_instance.load_record(0)
        agent_instance.reset()
        assert agent_instance.current_record_id is None


class TestAddDocumentContext:
    """Test the @agent.system_prompt callback directly."""

    def test_no_record_loaded(self, loader):
        deps = AgentDeps(loader=loader, current_record_id=None)
        ctx = MagicMock()
        ctx.deps = deps
        result = add_document_context(ctx)
        assert "No document is currently loaded" in result

    def test_valid_record(self, loader):
        deps = AgentDeps(loader=loader, current_record_id=0)
        ctx = MagicMock()
        ctx.deps = deps
        result = add_document_context(ctx)
        assert "<document>" in result
        assert "Revenue" in result

    def test_malformed_record_returns_error(self, loader):
        deps = AgentDeps(loader=loader, current_record_id="nonexistent")
        ctx = MagicMock()
        ctx.deps = deps
        result = add_document_context(ctx)
        assert "Error loading document context" in result


class TestCalculatorTool:
    """Test the _calculator agent tool wrapper."""

    def test_delegates_to_calculator(self):
        result = _calculator("2 + 3")
        assert result == "5"

    def test_error_handling(self):
        result = _calculator("1 / 0")
        assert "Error" in result


class TestLoadDocumentTool:
    """Test the _load_document agent tool."""

    def test_load_by_string_id(self, loader):
        deps = AgentDeps(loader=loader)
        ctx = MagicMock()
        ctx.deps = deps
        result = _load_document(ctx, "Single_TEST/2024/page_1.pdf-1")
        assert "Loaded document: Single_TEST/2024/page_1.pdf-1" in result
        assert "<document>" in result
        assert deps.current_record_id == "Single_TEST/2024/page_1.pdf-1"

    def test_load_by_numeric_index_string(self, loader):
        deps = AgentDeps(loader=loader)
        ctx = MagicMock()
        ctx.deps = deps
        result = _load_document(ctx, "0")
        assert "Loaded document: Single_TEST/2024/page_1.pdf-1" in result
        assert deps.current_record_id == "Single_TEST/2024/page_1.pdf-1"

    def test_load_nonexistent_returns_error(self, loader):
        deps = AgentDeps(loader=loader)
        ctx = MagicMock()
        ctx.deps = deps
        result = _load_document(ctx, "nonexistent_record")
        assert result.startswith("Error:")
        assert deps.current_record_id is None

    def test_load_invalid_index_returns_error(self, loader):
        deps = AgentDeps(loader=loader)
        ctx = MagicMock()
        ctx.deps = deps
        result = _load_document(ctx, "99999")
        assert result.startswith("Error:")
        assert deps.current_record_id is None


class TestChatStreamErrors:
    @pytest.mark.asyncio
    async def test_stream_model_http_error(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)
        mock_error = ModelHTTPError(
            status_code=500, model_name="test", body="server error"
        )

        with patch("src.agent.agent.agent.run_stream", side_effect=mock_error):
            chunks = []
            async for text in agent.chat_stream("test"):
                chunks.append(text)

        assert len(chunks) == 1
        assert "HTTP 500" in chunks[0]

    @pytest.mark.asyncio
    async def test_stream_agent_run_error(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)

        with patch(
            "src.agent.agent.agent.run_stream", side_effect=AgentRunError("fail")
        ):
            chunks = []
            async for text in agent.chat_stream("test"):
                chunks.append(text)

        assert len(chunks) == 1
        assert "something went wrong" in chunks[0]


class TestChatStreamWithTools:
    @pytest.mark.asyncio
    async def test_happy_path_with_tool_calls_and_text(self, loader):
        """Test the full iteration loop: tool_call -> tool_result -> text_delta."""
        from pydantic_ai import Agent as PydanticAgent

        agent_inst = ConvFinQAAgent(loader=loader)
        agent_inst.load_record(0)

        # Build mock tool call event
        tool_call_part = MagicMock()
        tool_call_part.tool_name = "calculator"
        tool_call_part.args = "(100-80)/80"
        tool_call_event = MagicMock(spec=FunctionToolCallEvent)
        tool_call_event.part = tool_call_part

        # Build mock tool result event
        tool_result = MagicMock()
        tool_result.tool_name = "calculator"
        tool_result.content = "0.25"
        tool_result_event = MagicMock(spec=FunctionToolResultEvent)
        tool_result_event.result = tool_result

        # Build mock model request node with FinalResultEvent then text streaming
        final_result_event = MagicMock(spec=FinalResultEvent)

        # Mock tool node
        tool_node = MagicMock()

        @asynccontextmanager
        async def tool_stream(ctx):
            yield _async_gen([tool_call_event, tool_result_event])

        tool_node.stream = tool_stream

        # Mock model request node
        model_node = MagicMock()

        @asynccontextmanager
        async def model_stream(ctx):
            s = MagicMock()
            s.__aiter__ = lambda self: _async_gen([final_result_event]).__aiter__()
            s.stream_text = MagicMock(return_value=_async_gen(["The ", "answer"]))
            yield s

        model_node.stream = model_stream

        # Mock the run context
        mock_result = MagicMock()
        mock_result.all_messages.return_value = [MagicMock()]

        @asynccontextmanager
        async def mock_iter(message, deps, message_history):
            run = MagicMock()
            run.__aiter__ = lambda self: _async_gen([tool_node, model_node]).__aiter__()
            run.ctx = MagicMock()
            run.result = mock_result
            yield run

        with (
            patch.object(
                PydanticAgent,
                "is_call_tools_node",
                side_effect=lambda n: n is tool_node,
            ),
            patch.object(
                PydanticAgent,
                "is_model_request_node",
                side_effect=lambda n: n is model_node,
            ),
            patch("src.agent.agent.agent.iter", side_effect=mock_iter),
        ):
            events = []
            async for event in agent_inst.chat_stream_with_tools("What is the change?"):
                events.append(event)

        # Verify tool_call event
        assert events[0] == {
            "type": "tool_call",
            "name": "calculator",
            "args": "(100-80)/80",
        }
        # Verify tool_result event
        assert events[1] == {
            "type": "tool_result",
            "name": "calculator",
            "result": "0.25",
        }
        # Verify text_delta events
        assert events[2] == {"type": "text_delta", "content": "The "}
        assert events[3] == {"type": "text_delta", "content": "answer"}
        # Verify history was updated
        assert agent_inst._history == [mock_result.all_messages.return_value[0]]

    @pytest.mark.asyncio
    async def test_content_filter_error(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)

        with patch(
            "src.agent.agent.agent.iter", side_effect=ContentFilterError("blocked")
        ):
            events = []
            async for event in agent.chat_stream_with_tools("test"):
                events.append(event)

        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert events[0]["content"] == UNSAFE_RESPONSE_MESSAGE

    @pytest.mark.asyncio
    async def test_model_http_error(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)
        mock_error = ModelHTTPError(
            status_code=503, model_name="test", body="unavailable"
        )

        with patch("src.agent.agent.agent.iter", side_effect=mock_error):
            events = []
            async for event in agent.chat_stream_with_tools("test"):
                events.append(event)

        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert "HTTP 503" in events[0]["content"]

    @pytest.mark.asyncio
    async def test_agent_run_error(self, loader):
        agent = ConvFinQAAgent(loader=loader)
        agent.load_record(0)

        with patch("src.agent.agent.agent.iter", side_effect=AgentRunError("fail")):
            events = []
            async for event in agent.chat_stream_with_tools("test"):
                events.append(event)

        assert len(events) == 1
        assert events[0]["type"] == "text_delta"
        assert "something went wrong" in events[0]["content"]


async def _async_gen(items):
    for item in items:
        yield item
