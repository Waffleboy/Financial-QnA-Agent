"""
This file defines pre- and post- hooks for the agent's main methods.

Pre-hooks run before the agent processes a message, allowing you to modify or log the input / save to db.
Post-hooks run after the agent produces a response, allowing you to modify or log the output / save to db.

This is mostly for flexibility or for guardrails, etc.

Usage example:
    agent = ConvFinQAAgent(
        pre_hooks=[RateLimiter(max_calls=20, period=60)],
        post_hooks=[guardrail_response],
    )
"""

import threading
import time

from src.core.logger import get_logger

logger = get_logger(__name__)

UNSAFE_RESPONSE_MESSAGE = "Unsafe response detected"


class RateLimitExceededError(Exception):
    """Raised when a user exceeds the message rate limit."""

    def __init__(self, max_calls: int, period: float) -> None:
        super().__init__(f"Rate limit exceeded: max {max_calls} messages per {period}s")


class RateLimiter:
    """Simple rate limiter. In production use redis or something lol

    Pre-hook that rejects messages exceeding the rate limit.

    Uses a sliding window to track call timestamps. Thread-safe via threading.lock
    """

    def __init__(self, max_calls: int = 20, period: float = 60.0) -> None:
        self._max_calls = max_calls
        self._period = period
        self._timestamps: list[float] = []
        self._lock = threading.Lock()

    def __call__(self, message: str) -> str:
        """Check rate limit and return the message if within bounds."""
        with self._lock:
            now = time.monotonic()
            self._timestamps = [t for t in self._timestamps if now - t < self._period]
            if len(self._timestamps) >= self._max_calls:
                logger.warning(
                    "Rate limit exceeded: %d calls in %.1fs window",
                    self._max_calls,
                    self._period,
                )
                raise RateLimitExceededError(self._max_calls, self._period)
            self._timestamps.append(now)
        return message


def guardrail_response(_message: str, response: str) -> str:
    """Return a canned message if the response was triggered by a content filter.

    When a provider's content filter fires, pydantic-ai raises ContentFilterError
    *during* the agent call - so for hard blocks the exception is caught in the
    agent methods before this hook ever runs.

    This hook catches the softer case: the agent returned a response string, but
    it's the empty/canned placeholder that pydantic-ai substitutes after a
    partial content-filter event (e.g. the response was truncated).
    """
    if not response or not response.strip():
        logger.warning("Empty response detected - possible content filter truncation")
        return UNSAFE_RESPONSE_MESSAGE
    return response
