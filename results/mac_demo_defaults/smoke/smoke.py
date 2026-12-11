"""Send 5 greedy prompts, one at a time, to two servers and compare the outputs.

Usage: python -I smoke.py PORT_A PORT_B OUT.json
Exit 0 only if every completion text and token count match.
"""

import json
import sys
import time
import urllib.request

PROMPTS = [
    "The capital of France is",
    "Write a haiku about a lighthouse.",
    "def fibonacci(n):",
    "Explain in one sentence why the sky is blue.",
    "List three prime numbers greater than 50:",
]


def call(port, path, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def run(port):
    out = []
    for p in PROMPTS:
        body = {"prompt": p, "max_tokens": 48, "temperature": 0.0}
        t = time.time()
        r = call(port, "/v1/completions", body)
        out.append(
            {
                "prompt": p,
                "text": r["choices"][0]["text"],
                "finish": r["choices"][0].get("finish_reason"),
                "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                "s": round(time.time() - t, 3),
            }
        )
    return out


a, b, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
res = {
    "a": {"port": a, "info": call(a, "/info")},
    "b": {"port": b, "info": call(b, "/info")},
}
res["a"]["out"] = run(a)
res["b"]["out"] = run(b)
res["match"] = [
    x["text"] == y["text"] and x["completion_tokens"] == y["completion_tokens"]
    for x, y in zip(res["a"]["out"], res["b"]["out"])
]
res["all_match"] = all(res["match"])
res["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open(path, "w"), indent=1)
print(
    json.dumps(
        {
            "match": res["match"],
            "all_match": res["all_match"],
            "b_prefill_first": res["b"]["info"].get("prefill_first"),
        }
    )
)
sys.exit(0 if res["all_match"] else 1)
