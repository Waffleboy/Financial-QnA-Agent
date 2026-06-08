"""Chainlit frontend for ConvFinQA agent.
I hate chainlit and streamlit but its the fastest to get a working UI up.
If i have time ill rewrite this in react or something later, but for now this is fine for testing and demos.

"""

import json
import sys

import chainlit as cl
from chainlit.input_widget import Select, TextInput

from src.agent import ConvFinQAAgent
from src.agent.pre_post_hooks import (
    RateLimiter,
    RateLimitExceededError,
    guardrail_response,
)
from src.core.config import get_settings
from src.core.logger import get_logger
from src.data import DataLoader

logger = get_logger(__name__)

try:
    loader = DataLoader()
except (FileNotFoundError, ValueError) as e:
    logger.critical("Failed to load dataset: %s", e)
    sys.stderr.write(f"FATAL: Failed to load dataset - {e}\n")
    sys.exit(1)

# Placeholder + show records (capped by config)
_settings = get_settings()
RECORD_OPTIONS = ["-- Select a record --"] + [
    f"{i}: {rid}"
    for i, rid in enumerate(loader.record_ids[: _settings.max_records_displayed])
]


async def _update_status(record_id: str | None = None) -> None:
    """Show a compact task-list indicator with the active record."""
    task_list = cl.TaskList()
    if record_id:
        task_list.status = "Selected record"
        task = cl.Task(
            title=f"Loaded Record ID: {record_id}", status=cl.TaskStatus.DONE
        )
        await task_list.add_task(task)
    else:
        task_list.status = "No record selected"
    await task_list.send()


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialise agent and show record picker."""
    qa = ConvFinQAAgent(
        loader,
        pre_hooks=[RateLimiter(max_calls=20, period=60)],
        post_hooks=[guardrail_response],
    )
    cl.user_session.set("qa", qa)

    await cl.ChatSettings(
        [
            Select(
                id="record",
                label="Select Record",
                values=RECORD_OPTIONS,
                initial_index=0,
            ),
            TextInput(
                id="record_search",
                label="Or enter record ID / index directly",
                placeholder="e.g. 42 or Single_AAPL/2002/page_23.pdf-1",
            ),
        ]
    ).send()

    await _update_status()
    await cl.Message(
        content="Welcome! Select a record from the settings panel (gear icon), or just tell me which document to load (e.g. 'load Double_ETR/2011/page_341.pdf').",
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, str]) -> None:
    """Handle record switching from settings panel."""
    qa: ConvFinQAAgent = cl.user_session.get("qa")  # type: ignore[assignment]
    await _load_record(qa, settings)


async def _load_record(qa: ConvFinQAAgent, settings: dict[str, str]) -> None:
    """Load a record from settings, preferring the text input if provided."""
    raw = (settings.get("record_search") or "").strip()

    if not raw:
        dropdown = settings.get("record", RECORD_OPTIONS[0])
        if dropdown == RECORD_OPTIONS[0]:
            return
        raw = dropdown.split(": ", 1)[0]

    try:
        record_id: str | int = int(raw)
    except ValueError:
        record_id = raw

    try:
        actual_id = qa.load_record(record_id)
    except (KeyError, IndexError) as e:
        logger.warning("Failed to load record '%s': %s", record_id, e)
        await cl.Message(content=f"**Error:** {e}").send()
        return

    await _update_status(actual_id)
    await cl.Message(
        content=f"Loaded record: **{actual_id}**\n\nAsk me anything about this financial document.",
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Handle user messages with streaming responses."""
    qa: ConvFinQAAgent = cl.user_session.get("qa")  # type: ignore[assignment]

    tool_calls: list[dict[str, str]] = []
    pending_call: dict[str, str] | None = None

    response_msg: cl.Message | None = None
    tool_msg_sent = False

    async def _send_tool_message() -> None:
        nonlocal tool_msg_sent
        if tool_msg_sent or not tool_calls:
            return
        lines = [f"{tc['expr']} = {tc['output']}" for tc in tool_calls]
        async with cl.Step(name="Calculator", type="tool") as step:
            step.output = "\n".join(lines)
        tool_calls.clear()
        tool_msg_sent = True

    try:
        async for event in qa.chat_stream_with_tools(message.content):
            if event["type"] == "tool_call":
                if event["name"] == "_load_document":
                    # Track document load separately from calculator calls
                    pending_call = {"tool": "load_document", "expr": "", "output": ""}
                else:
                    try:
                        expr = json.loads(event["args"]).get(
                            "expression", event["args"]
                        )
                    except (json.JSONDecodeError, AttributeError):
                        expr = event["args"]
                    pending_call = {"tool": "calculator", "expr": expr, "output": ""}

            elif event["type"] == "tool_result":
                if pending_call and pending_call["tool"] == "load_document":
                    # Show a step for the document load and update the status bar
                    record_id = qa.current_record_id
                    async with cl.Step(name="Load Document", type="tool") as step:
                        step.output = f"Loaded: {record_id}"
                    if record_id is not None:
                        await _update_status(str(record_id))
                    pending_call = None
                elif pending_call:
                    pending_call["output"] = event["result"]
                    tool_calls.append(pending_call)
                    pending_call = None

            elif event["type"] == "text_delta":
                if response_msg is None:
                    # Show tool calls before the assistant message appears.
                    await _send_tool_message()
                    response_msg = cl.Message(content="")
                    await response_msg.send()

                await response_msg.stream_token(event["content"])
    except RateLimitExceededError:
        await cl.Message(
            content="You're sending messages too fast. Please wait a moment and try again."
        ).send()
        return
    except Exception:
        logger.exception("Unexpected error during message processing")
        await cl.Message(
            content="An unexpected error occurred. Please try again."
        ).send()
        return

    if response_msg is None:
        await _send_tool_message()
        return

    await response_msg.update()
