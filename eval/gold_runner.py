"""Mode A: Gold Replay Runner.

Replays golden dataset questions through the agent and collects results.
Supports async batched execution for parallelism across records.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from eval.config import EvalConfig
from eval.extractors import extract_number, numbers_match, parse_gold_answer
from eval.metrics import TurnResult, classify_program_type, program_produces_percentage
from src.core.logger import get_logger
from src.data.loader import DataLoader

logger = get_logger(__name__)


class ChatAgent(Protocol):
    """Protocol for agents used by the gold runner."""

    def reset(self) -> None: ...  # noqa: D102
    def load_record(self, record_id: str | int) -> str: ...  # noqa: D102
    def chat(self, message: str) -> str: ...  # noqa: D102
    async def achat(self, message: str) -> str: ...  # noqa: D102


def _category_for_turn(loader: DataLoader, record_id: str, turn_idx: int) -> str:
    """Get pre-computed category, falling back to runtime classification."""
    cat: str | None = loader.get_question_category(record_id, turn_idx)
    if cat is not None:
        return cat
    # Fallback: classify by gold program at runtime (categories CSV not generated)
    gold_qa = loader.get_gold_answers(record_id)
    if turn_idx < len(gold_qa):
        return classify_program_type(gold_qa[turn_idx]["program"])
    return "pure_lookup"


class GoldRunner:
    """Run agent against golden dataset questions and collect per-turn results."""

    def __init__(
        self, agent: ChatAgent, loader: DataLoader, config: EvalConfig | None = None
    ) -> None:
        self._agent = agent
        self._loader = loader
        self._config = config or EvalConfig()

    def _build_turn_result(
        self,
        record_id: str,
        turn_idx: int,
        qa: dict[str, Any],
        raw_response: str,
    ) -> TurnResult:
        """Score a single turn and build a TurnResult."""
        question = qa["question"]
        gold_answer = parse_gold_answer(qa["executed_answer"])
        question_type = _category_for_turn(self._loader, record_id, turn_idx)
        program = qa["program"]
        is_pct = question_type == "percentage/ratio" or program_produces_percentage(
            program
        )
        predicted = extract_number(raw_response)
        is_correct = numbers_match(
            predicted,
            gold_answer,
            relative_tolerance=self._config.relative_tolerance,
            absolute_tolerance=self._config.absolute_tolerance,
            is_percentage=is_pct,
        )
        return TurnResult(
            record_id=record_id,
            turn_index=turn_idx,
            question=question,
            gold_answer=gold_answer,
            predicted_answer=predicted,
            raw_response=raw_response,
            is_correct=is_correct,
            question_type=question_type,
        )

    def _prepare_record(
        self, record_id: str, agent: ChatAgent
    ) -> list[dict[str, Any]] | None:
        """Reset agent, load record, and return gold QA pairs (None on failure)."""
        agent.reset()
        try:
            agent.load_record(record_id)
            return self._loader.get_gold_answers(record_id)
        except (KeyError, ValueError) as e:
            logger.error("Failed to load record %s: %s", record_id, e)
            return None

    def _build_prompt(self, question: str) -> str:
        if self._config.structured_output:
            return question + "\n\nPlease respond with exactly: FINAL_ANSWER: <value>"
        return question

    async def _evaluate_record_async(
        self, record_id: str, agent: ChatAgent
    ) -> list[TurnResult]:
        """Evaluate all turns for a single record using async chat."""
        gold_qa = self._prepare_record(record_id, agent)
        if gold_qa is None:
            return []

        results: list[TurnResult] = []
        for turn_idx, qa in enumerate(gold_qa):
            prompt = self._build_prompt(qa["question"])
            try:
                raw_response = await agent.achat(prompt)
            except (RuntimeError, ValueError, OSError) as e:
                logger.error("Agent error on %s turn %d: %s", record_id, turn_idx, e)
                raw_response = f"ERROR: {e}"
            results.append(
                self._build_turn_result(record_id, turn_idx, qa, raw_response)
            )
        return results

    def _evaluate_record_sync(
        self, record_id: str, agent: ChatAgent
    ) -> list[TurnResult]:
        """Evaluate all turns for a single record using sync chat."""
        gold_qa = self._prepare_record(record_id, agent)
        if gold_qa is None:
            return []

        results: list[TurnResult] = []
        for turn_idx, qa in enumerate(gold_qa):
            prompt = self._build_prompt(qa["question"])
            try:
                raw_response = agent.chat(prompt)
            except (RuntimeError, ValueError, OSError) as e:
                logger.error("Agent error on %s turn %d: %s", record_id, turn_idx, e)
                raw_response = f"ERROR: {e}"
            results.append(
                self._build_turn_result(record_id, turn_idx, qa, raw_response)
            )
        return results

    def run(self, record_ids: list[str] | None = None) -> list[TurnResult]:
        """Execute gold replay across all records.

        Uses async batched parallelism when batch_size > 1, otherwise
        runs sequentially with the injected agent.

        Args:
            record_ids: Explicit list of record IDs to evaluate. If None,
                        uses the split from config (with optional max_records cap).
        """
        if record_ids is None:
            config = self._config
            record_ids = self._loader.record_ids_by_split(config.split)
            if config.max_records is not None:
                record_ids = record_ids[: config.max_records]

        if self._config.batch_size <= 1:
            return self._run_sequential(record_ids)
        return asyncio.run(self._run_batched(record_ids))

    def _run_sequential(self, record_ids: list[str]) -> list[TurnResult]:
        """Process records one at a time using the injected agent (sync)."""
        all_results: list[TurnResult] = []
        for i, record_id in enumerate(record_ids):
            logger.info(
                "Evaluating record %d/%d: %s", i + 1, len(record_ids), record_id
            )
            results = self._evaluate_record_sync(record_id, self._agent)
            all_results.extend(results)
        self._agent.reset()
        return all_results

    async def _run_batched(self, record_ids: list[str]) -> list[TurnResult]:
        """Process records in async batches using native async agent.run().

        Each record gets its own agent instance for state isolation.
        Records within a batch run concurrently via asyncio.gather;
        batches are processed sequentially.
        """
        batch_size = self._config.batch_size
        all_results: list[TurnResult] = []

        for batch_start in range(0, len(record_ids), batch_size):
            batch = record_ids[batch_start : batch_start + batch_size]
            logger.info(
                "Processing batch %d-%d of %d records",
                batch_start + 1,
                min(batch_start + batch_size, len(record_ids)),
                len(record_ids),
            )
            coros = [
                self._evaluate_record_async(rid, self._make_agent()) for rid in batch
            ]
            batch_results = await asyncio.gather(*coros)
            for results in batch_results:
                all_results.extend(results)

        return all_results

    def _make_agent(self) -> ChatAgent:
        """Create a fresh agent instance that shares the same loader."""
        from src.agent.agent import ConvFinQAAgent

        return ConvFinQAAgent(loader=self._loader)
