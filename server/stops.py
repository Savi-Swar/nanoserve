"""Incremental stop-sequence matching over decoded text.

OpenAI semantics: generation ends at the first occurrence of any stop string,
the stop string itself is not returned, and a streaming client never receives
text that is later cut. The last point is the subtle one: with stop "###"
and the model emitting "#", "#", "#" one token at a time, the first two "#"
must be held back until it is known whether a stop is forming. The matcher
therefore releases text only up to the longest suffix that is still a proper
prefix of some stop string, and flushes that suffix if the request ends
without a match.
"""

from __future__ import annotations


class StopWatch:
    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.maxlen = max((len(s) for s in self.stops), default=0)
        self.sent = 0  # characters of the decoded text already released
        self.hit: int | None = None  # character index where the stop begins

    def feed(self, full: str) -> str:
        """Text newly safe to release given the whole decoded output so far.
        Sets `hit` when a stop string is found; nothing after it is released."""
        if self.hit is not None:
            return ""
        # a match must start at or after the first unreleased character minus
        # (maxlen - 1): anything earlier would have been released already
        start = max(0, self.sent - self.maxlen + 1)
        best = None
        for s in self.stops:
            i = full.find(s, start)
            if i != -1 and i >= self.sent - (len(s) - 1) and (best is None or i < best):
                best = i
        if best is not None:
            self.hit = best
            delta = full[self.sent : best] if best > self.sent else ""
            self.sent = max(self.sent, best)
            return delta
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(full)), 0, -1):
                if full.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        end = len(full) - hold
        if end <= self.sent:
            return ""
        delta = full[self.sent : end]
        self.sent = end
        return delta

    def flush(self, full: str) -> str:
        """The request ended without a match: release whatever was held back."""
        if self.hit is not None:
            return ""
        delta = full[self.sent :]
        self.sent = len(full)
        return delta

    def cut(self, full: str) -> str:
        """The final text: everything before the stop, or all of it."""
        return full if self.hit is None else full[: self.hit]
