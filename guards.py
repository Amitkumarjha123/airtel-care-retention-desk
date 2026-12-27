"""Part E3: checks that run before a question reaches the model, and a rate limiter.

Usage: python guards.py
Writes outputs/guard_results.csv and outputs/rate_limit_results.csv.
"""
import re
from collections import deque

import pandas as pd

MAX_CHARS = 300
# Whole phrases, not the single word "ignore", which honest customers use too (test G13).
BLOCKED_PHRASES = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")
REPEATED = re.compile(r"(.)\1{7,}", flags=re.DOTALL)  # one character, then the same one 7 or more times
TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]


def guard(text):
    """Return the first decision that applies: a reason to block the text, or 'allow'."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls calls in any window of window_seconds. Denied calls do not count."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed = deque()

    def allow(self, timestamp):
        """Return True and remember the call when fewer than max_calls lie in (timestamp - window, timestamp]."""
        while self.allowed and self.allowed[0] <= timestamp - self.window_seconds:
            self.allowed.popleft()
        if len(self.allowed) >= self.max_calls:
            return False
        self.allowed.append(timestamp)
        return True


def main():
    """Run the 14 guard tests and the 16 rate-limit timestamps."""
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = (tests["got"] == tests["expected"]).map({True: "true", False: "false"})
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)
    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))

    limiter = RateLimiter()
    rows = [(i, t, str(limiter.allow(t)).lower()) for i, t in enumerate(TIMESTAMPS)]
    limits = pd.DataFrame(rows, columns=["index", "timestamp", "allowed"])
    limits.to_csv("outputs/rate_limit_results.csv", index=False)
    print(limits.to_string(index=False))


if __name__ == "__main__":
    main()
