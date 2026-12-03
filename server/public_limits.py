"""Limits for serving on the public internet (`serve.py --public`).

A public endpoint on one laptop has to refuse work cheaply, before it costs
a forward pass:

- request bodies above `max_body_bytes` get 413 without being read;
- `max_tokens` above `max_tokens_cap` gets 400 (explicit, not clamped, so a
  client never silently receives less than it asked for);
- `ignore_eos` is refused, so a client cannot force every request to the cap;
- each client gets `per_client_per_min` requests per minute and the whole
  server `global_per_min`, as token buckets; past either, 429 with
  Retry-After.

The client is the first X-Forwarded-For address when the request came
through the local tunnel (Tailscale Funnel sets it), else the socket peer.
Only a loopback peer is trusted to set X-Forwarded-For.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field


@dataclass
class PublicLimits:
    max_body_bytes: int = 8192
    max_tokens_cap: int = 128
    per_client_per_min: float = 20.0
    global_per_min: float = 120.0
    clock: object = time.monotonic
    _buckets: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _refill(self, key: str, per_min: float, now: float) -> float:
        # capacity is one minute's worth: a burst of per_min, then the rate
        tokens, last = self._buckets.get(key, (per_min, now))
        return min(per_min, tokens + (now - last) * per_min / 60.0)

    def admit(self, client: str) -> float:
        """0 when the request may proceed (one token spent from the client's
        bucket and the global one), else the seconds until both have a token.
        A refused request spends nothing."""
        now = self.clock()
        ck = "client:" + client
        with self._lock:
            c = self._refill(ck, self.per_client_per_min, now)
            g = self._refill("*", self.global_per_min, now)
            ok = c >= 1.0 and g >= 1.0
            self._buckets[ck] = (c - ok, now)
            self._buckets["*"] = (g - ok, now)
            if len(self._buckets) > 10_000:  # forget idle clients
                self._buckets = {
                    k: v for k, v in self._buckets.items() if now - v[1] < 120
                }
            if ok:
                return 0.0
            waits = [
                (1.0 - t) * 60.0 / per_min
                for t, per_min in (
                    (c, self.per_client_per_min),
                    (g, self.global_per_min),
                )
                if t < 1.0
            ]
            return max(waits)

    @staticmethod
    def retry_after(wait: float) -> str:
        return str(max(1, math.ceil(wait)))

    def check_tokens(self, max_tokens: int, ignore_eos: bool) -> str | None:
        if max_tokens > self.max_tokens_cap:
            return (
                f"max_tokens is capped at {self.max_tokens_cap} on this public server"
            )
        if ignore_eos:
            return "ignore_eos is not allowed on this public server"
        return None


def client_id(peer_host: str, forwarded_for: str | None) -> str:
    if forwarded_for and peer_host in ("127.0.0.1", "::1"):
        return forwarded_for.split(",")[0].strip() or peer_host
    return peer_host
