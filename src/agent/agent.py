"""Pydantic AI agent for ConvFinQA conversational question answering.

Right now its configured as a global agent instance with a chat() method for simplicity,
but it could be easily refactored to support multiple agents or more complex interactions if needed.

Specifically, this means you cannot have agents with different models or system prompts without refactoring,
but for our use case of a single assistant agent this is fine and keeps things simple.
"""

import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai import (
    Agent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    RunContext,
)
from pydantic_ai.exceptions import AgentRunError, ContentFilterError, ModelHTTPError
from pydantic_ai.messages import ModelMessage

from src.agent.pre_post_hooks import UNSAFE_RESPONSE_MESSAGE
from src.agent.prompts import PromptBuilder
from src.agent.tools import calculator
from src.core.config import get_model, get_model_settings, get_settings
from src.core.logger import get_logger
from src.data.loader import DataLoader

logger = get_logger(__name__)


@dataclass
class AgentDeps:
    """Runtime dependencies for the agent.
    We use this so we dont need to write more boilerplate for init etc
    """

    loader: DataLoader
    current_record_id: str | int | None = None


# load settings via pydantic env var
_settings = get_settings()

if not os.environ.get("LANGFUSE_PUBLIC_KEY") or not os.environ.get(
    "LANGFUSE_SECRET_KEY"
):
    logger.warning(
        "LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY not set - tracing will be disabled"
    )

# build the agent with the model and system prompt
# if you want to customize the prompt, you can modify the with_extra (after importing from src.agent.prompts)
# system_prompt=(
#       PromptBuilder()
#       .with_rules(*CORE_RULES)
#       .with_style(VERBOSE_STYLE)
#       .with_extra("You speak in a friendly, encouraging tone.")
#       .build()
#   )

agent = Agent(
    get_model(),
    system_prompt=PromptBuilder.system_prompt(verbose=_settings.verbose),
    deps_type=AgentDeps,
    instrument=True,
    model_settings=get_model_settings(),
)


@agent.system_prompt
def add_document_context(ctx: RunContext[AgentDeps]) -> str:
    """Inject the current record's document into the system prompt."""
    # PromptBuilder formats it for agent/llm use, but you could also just return raw text here if you wanted.

    if ctx.deps.current_record_id is None:
        return "No document is currently loaded. The user can select one from the settings panel, or you can use the _load_document tool if they mention a specific record ID or index."
    try:
        return PromptBuilder.document_prompt(
            ctx.deps.loader.format_prompt(ctx.deps.current_record_id)
        )
    except (KeyError, ValueError) as e:
        logger.error(
            "Failed to format document for record %s: %s", ctx.deps.current_record_id, e
        )
        return f"Error loading document context for record {ctx.deps.current_record_id}. The record may be malformed."


@agent.tool
def _load_document(ctx: RunContext[AgentDeps], record_id: str) -> str:
    """Load a financial document by its record ID or numeric index.

    Use this when the user mentions a specific document to analyze,
    e.g. 'Double_ETR/2011/page_341.pdf' or index '42'.

    Args:
        record_id: The document ID (e.g. 'Single_AAPL/2002/page_23.pdf-1') or a numeric index.
    """
    loader = ctx.deps.loader

    # Support numeric index passed as string
    parsed_id: str | int
    try:
        parsed_id = int(record_id)
    except ValueError:
        parsed_id = record_id

    try:
        record = loader.get_record(parsed_id)
    except (KeyError, IndexError) as e:
        return f"Error: {e}"

    actual_id: str = record["id"]
    ctx.deps.current_record_id = actual_id

    try:
        document_content = loader.format_prompt(actual_id)
    except (KeyError, ValueError) as e:
        return f"Loaded record '{actual_id}' but failed to format document: {e}"

    return f"Loaded document: {actual_id}\n\n{document_content}"


@agent.tool_plain
def _calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Use this for ALL arithmetic.

    Args:
        expression: A Python math expression, e.g. '(206588 - 181001) / 181001'
    """
    return calculator(expression)


def _format_agent_error(
    e: ContentFilterError | ModelHTTPError | AgentRunError, message: str
) -> str:
    """Map agent exceptions to user-facing error messages."""
    if isinstance(e, ContentFilterError):
        logger.warning("Content filter triggered for message: %s", message)
        return UNSAFE_RESPONSE_MESSAGE
    if isinstance(e, ModelHTTPError):
        logger.error("Model API HTTP error (status %s): %s", e.status_code, e)
        return f"Sorry, the AI service returned an error (HTTP {e.status_code}). Please try again."
    logger.error("Agent run failed: %s", e)
    return (
        "Sorry, something went wrong while processing your request. Please try again."
    )


class ConvFinQAAgent:
    """The main agent class.
    Manages agent state: record context and conversation history.
    """

    def __init__(
        self,
        loader: DataLoader | None = None,
        pre_hooks: list[Callable[[str], str]] | None = None,
        post_hooks: list[Callable[[str, str], str]] | None = None,
    ) -> None:
        # load the dataset in a particular formatted way via dataloader
        self._loader = loader or DataLoader()
        # AgentDeps is a dataclass that holds runtime dependencies for the agent, like the data loader and current record ID.
        self._deps = AgentDeps(loader=self._loader)
        # message store for convo history.
        self._history: list[ModelMessage] = []
        # hooks: pre_hooks take (message) -> message, post_hooks take (message, response) -> response
        self._pre_hooks = pre_hooks or []
        self._post_hooks = post_hooks or []

    def _run_pre_hooks(self, message: str) -> str:
        """Run pre-hooks in order. Each can transform the message.

        Hooks like RateLimitExceededError are intentional control flow and
        are re-raised. Other hook failures are logged and skipped so one
        broken hook doesn't take down the whole request.
        """
        from src.agent.pre_post_hooks import RateLimitExceededError

        for hook in self._pre_hooks:
            try:
                message = hook(message)
            except RateLimitExceededError:
                raise
            except (TypeError, ValueError, RuntimeError):
                logger.exception("Pre-hook %r failed, skipping", hook)
        return message

    def _run_post_hooks(self, message: str, response: str) -> str:
        """Run post-hooks in order. Each can transform the response.

        Individual hook failures are logged and skipped.
        """
        for hook in self._post_hooks:
            try:
                response = hook(message, response)
            except (TypeError, ValueError, RuntimeError):
                logger.exception("Post-hook %r failed, skipping", hook)
        return response

    @property
    def current_record_id(self) -> str | int | None:
        """Return the currently loaded record ID, or None."""
        return self._deps.current_record_id

    def load_record(self, record_id: str | int) -> str:
        """Load a record into context. Clears conversation history.
        Assumption: only ask questions about one record at a time.
        """
        record = self._loader.get_record(record_id)
        actual_id: str = record["id"]
        self._deps.current_record_id = actual_id
        self._history = []
        return actual_id

    def chat(self, message: str) -> str:
        """Send a message and return the agent's response.
        Mainly for synchronous use and testing.
        For streaming responses, use .chat_stream().
        For chainlit, use .chat_stream_with_tools() to get tool call events as well.
        """
        message = self._run_pre_hooks(message)
        try:
            result = agent.run_sync(
                message,
                deps=self._deps,
                message_history=self._history,
            )
        except (ContentFilterError, ModelHTTPError, AgentRunError) as e:
            return _format_agent_error(e, message)
        self._history = result.all_messages()
        return self._run_post_hooks(message, result.output)

    async def achat(self, message: str) -> str:
        """Async version of chat(). Uses pydantic-ai's native async agent.run().
        Mainly to parallelize the tests so they dont take forever.
        """
        message = self._run_pre_hooks(message)
        try:
            result = await agent.run(
                message,
                deps=self._deps,
                message_history=self._history,
            )
        except (ContentFilterError, ModelHTTPError, AgentRunError) as e:
            return _format_agent_error(e, message)
        self._history = result.all_messages()
        return self._run_post_hooks(message, result.output)

    async def chat_stream(self, message: str) -> AsyncIterator[str]:
        """Simple streaming endpoint to stream the agent's response token by token.

        Note: post-hooks run after the stream is fully consumed, so they can
        log/guardrail the complete response but cannot transform already-yielded tokens.
        """
        message = self._run_pre_hooks(message)
        collected: list[str] = []
        try:
            async with agent.run_stream(
                message,
                deps=self._deps,
                message_history=self._history,
            ) as stream:
                async for text in stream.stream_text(delta=True):
                    collected.append(text)
                    yield text
                self._history = stream.all_messages()
        except (ContentFilterError, ModelHTTPError, AgentRunError) as e:
            yield _format_agent_error(e, message)
            return
        self._run_post_hooks(message, "".join(collected))

    async def chat_stream_with_tools(
        self, message: str
    ) -> AsyncIterator[dict[str, Any]]:
        """
        This is mainly for chainlit to show the tool calls as well.

        Iterate over agent nodes, yielding tool calls, results, and text deltas.

        Yields dicts with a "type" key:
            {"type": "tool_call", "name": str, "args": str}
            {"type": "tool_result", "name": str, "result": str}
            {"type": "text_delta", "content": str}
        """
        message = self._run_pre_hooks(message)

        # also store the tokens as you stream because we may want to do something with it after
        # TODO: Ideally we would run it per each token generated or per n tokens generated thats how openai etc does it
        # but this is just a demo so...
        collected: list[str] = []
        try:
            async with agent.iter(
                message,
                deps=self._deps,
                message_history=self._history,
            ) as run:
                async for node in run:
                    if Agent.is_call_tools_node(node):
                        async with node.stream(run.ctx) as stream:
                            async for event in stream:
                                if isinstance(event, FunctionToolCallEvent):
                                    yield {
                                        "type": "tool_call",
                                        "name": event.part.tool_name,
                                        "args": event.part.args,
                                    }
                                elif isinstance(event, FunctionToolResultEvent):
                                    yield {
                                        "type": "tool_result",
                                        "name": event.result.tool_name,
                                        "result": str(event.result.content),
                                    }
                    elif Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as request_stream:
                            async for model_event in request_stream:
                                if isinstance(model_event, FinalResultEvent):
                                    break
                            async for text in request_stream.stream_text(delta=True):
                                collected.append(text)
                                yield {"type": "text_delta", "content": text}

                if run.result:
                    self._history = run.result.all_messages()
        except (ContentFilterError, ModelHTTPError, AgentRunError) as e:
            yield {"type": "text_delta", "content": _format_agent_error(e, message)}
            return
        self._run_post_hooks(message, "".join(collected))

    def reset(self) -> None:
        """Clear loaded record and conversation history."""
        self._deps.current_record_id = None
        self._history = []
