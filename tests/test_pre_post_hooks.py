"""Tests for src/agent/pre_post_hooks.py - RateLimiter and guardrail_response."""

import threading
from unittest.mock import patch

import pytest

from src.agent.pre_post_hooks import (
    UNSAFE_RESPONSE_MESSAGE,
    RateLimiter,
    RateLimitExceededError,
    guardrail_response,
)


class TestRateLimitExceededError:
    def test_message_format(self):
        err = RateLimitExceededError(max_calls=10, period=60.0)
        assert "10" in str(err)
        assert "60" in str(err)

    def test_is_exception(self):
        assert issubclass(RateLimitExceededError, Exception)


class TestRateLimiter:
    def test_allows_within_limit(self):
        limiter = RateLimiter(max_calls=3, period=60.0)
        for _ in range(3):
            result = limiter("hello")
            assert result == "hello"

    def test_blocks_over_limit(self):
        limiter = RateLimiter(max_calls=2, period=60.0)
        limiter("msg1")
        limiter("msg2")
        with pytest.raises(RateLimitExceededError):
            limiter("msg3")

    def test_returns_message_unchanged(self):
        limiter = RateLimiter(max_calls=10, period=60.0)
        msg = "test message with special chars: !@#$%"
        assert limiter(msg) == msg

    def test_sliding_window_expires(self):
        fake_time = 1000.0
        with patch(
            "src.agent.pre_post_hooks.time.monotonic", side_effect=lambda: fake_time
        ):
            limiter = RateLimiter(max_calls=2, period=10.0)
            limiter("msg1")
            limiter("msg2")

        fake_time = 1011.0
        with patch(
            "src.agent.pre_post_hooks.time.monotonic", side_effect=lambda: fake_time
        ):
            result = limiter("msg3")
            assert result == "msg3"

    def test_thread_safety(self):
        """Multiple threads hitting the rate limiter concurrently."""
        limiter = RateLimiter(max_calls=50, period=60.0)
        results: list[bool] = []
        errors: list[bool] = []
        lock = threading.Lock()
        barrier = threading.Barrier(60)

        def call_limiter():
            barrier.wait()
            try:
                limiter("msg")
                with lock:
                    results.append(True)
            except RateLimitExceededError:
                with lock:
                    errors.append(True)

        threads = [threading.Thread(target=call_limiter) for _ in range(60)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) + len(errors) == 60
        assert len(results) == 50
        assert len(errors) == 10

    def test_default_values(self):
        limiter = RateLimiter()
        assert limiter._max_calls == 20
        assert limiter._period == 60.0


class TestGuardrailResponse:
    def test_normal_response_passes_through(self):
        assert (
            guardrail_response("q", "The revenue was $100k") == "The revenue was $100k"
        )

    def test_empty_response_returns_unsafe_message(self):
        assert guardrail_response("q", "") == UNSAFE_RESPONSE_MESSAGE

    def test_whitespace_only_returns_unsafe_message(self):
        assert guardrail_response("q", "   \n\t  ") == UNSAFE_RESPONSE_MESSAGE

    def test_none_response_returns_unsafe_message(self):
        # The function checks `not response`, which is True for None
        assert guardrail_response("q", None) == UNSAFE_RESPONSE_MESSAGE

    def test_message_param_unused(self):
        """The _message parameter is unused - verify it doesn't affect output."""
        r1 = guardrail_response("question A", "answer")
        r2 = guardrail_response("question B", "answer")
        assert r1 == r2 == "answer"
