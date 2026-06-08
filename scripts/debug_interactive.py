"""Interactive REPL for quick debugging of the agent

Usage:
    python -m scripts.interactive          # drops into IPython/Python shell
    python -m scripts.interactive --chat   # quick chat loop

or with the env
    uv run python -m scripts.debug_interactive
"""

import asyncio
import sys

from src.agent.agent import ConvFinQAAgent
from src.agent.prompts import PromptBuilder
from src.data.loader import DataLoader


class DebugAgent(ConvFinQAAgent):
    """ConvFinQAAgent with extra debug helpers for prompt inspection."""

    def _debug_final_prompt(self, record_id: str | int | None = None) -> str:
        """Return the full system prompt that would be sent to the LLM.

        If record_id is given, loads that record first.
        If omitted, uses the currently loaded record (if any).
        """
        if record_id is not None:
            self.load_record(record_id)

        static = PromptBuilder.system_prompt()
        rid = self.current_record_id
        if rid is None:
            doc = "No document is currently loaded. Ask the user to select a record."
        else:
            doc = PromptBuilder.document_prompt(self._loader.format_prompt(rid))

        return static + "\n\n" + doc

    def _debug_document_prompt(self, record_id: str | int | None = None) -> str:
        """Return just the document context portion of the prompt."""
        if record_id is not None:
            self.load_record(record_id)

        rid = self.current_record_id
        if rid is None:
            return "No document loaded."
        return PromptBuilder.document_prompt(self._loader.format_prompt(rid))

    def _debug_gold_answers(self, record_id: str | int | None = None) -> list[dict]:
        """Return gold Q&A pairs for the given or currently loaded record."""
        rid = record_id if record_id is not None else self.current_record_id
        if rid is None:
            raise ValueError(
                "No record loaded. Pass a record_id or call load_record() first."
            )
        return self._loader.get_gold_answers(rid)

    def _debug_record(self, record_id: str | int | None = None) -> dict:
        """Return the raw record dict."""
        rid = record_id if record_id is not None else self.current_record_id
        if rid is None:
            raise ValueError(
                "No record loaded. Pass a record_id or call load_record() first."
            )
        return self._loader.get_record(rid)


def make_agent() -> DebugAgent:
    loader = DataLoader()
    return DebugAgent(loader=loader)


def chat_loop(bot: DebugAgent) -> None:
    """Minimal REPL: load a record then ask questions."""
    print("=== ConvFinQA Interactive Chat ===")
    print("Commands:  :load <id>   :reset   :quit")
    print()

    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not msg:
            continue
        if msg == ":quit":
            break
        if msg == ":reset":
            bot.reset()
            print("(reset)")
            continue
        if msg.startswith(":load "):
            rid = msg.split(None, 1)[1]
            try:
                rid = int(rid)
            except ValueError:
                pass
            actual = bot.load_record(rid)
            print(f"Loaded record: {actual}")
            continue

        response = bot.chat(msg)
        print(f"bot> {response}\n")


if __name__ == "__main__":
    bot = make_agent()

    if "--chat" in sys.argv:
        chat_loop(bot)
    else:
        # Drop into an interactive shell with `bot` and `loader` available
        banner = (
            "\n--- ConvFinQA interactive shell ---\n"
            "Available objects:\n"
            "  bot          → DebugAgent instance (extends ConvFinQAAgent)\n"
            "  loader       → DataLoader instance\n"
            "  PromptBuilder → PromptBuilder class\n"
            "\nDebug helpers:\n"
            "  bot._debug_final_prompt(0)     → full system prompt for record 0\n"
            "  bot._debug_document_prompt(0)  → just the document context\n"
            "  bot._debug_gold_answers(0)     → gold Q&A pairs\n"
            "  bot._debug_record(0)           → raw record dict\n"
            "\nExamples:\n"
            "  bot.load_record(0)\n"
            "  bot.chat('What is the net revenue?')\n"
            "  print(bot._debug_final_prompt())  → prompt for currently loaded record\n"
        )
        loader = bot._loader

        try:
            from IPython import start_ipython

            start_ipython(
                argv=[],
                user_ns={
                    "bot": bot,
                    "loader": loader,
                    "asyncio": asyncio,
                    "PromptBuilder": PromptBuilder,
                },
            )
        except ImportError:
            import code

            code.interact(
                banner=banner,
                local={
                    "bot": bot,
                    "loader": loader,
                    "asyncio": asyncio,
                    "PromptBuilder": PromptBuilder,
                },
            )
