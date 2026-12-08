#!/usr/bin/env python3
"""Decode bench for Maya on u22: runs N chat completions, prints engine timings.

Usage: python3 bench_decode.py [max_tokens] [runs]
"""
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("BENCH_BASE", "http://127.0.0.1:8081")
MODEL = os.environ.get("BENCH_MODEL", "glm-5.3-flash-xs-2gpu")
PROMPT_FILE = os.environ.get("BENCH_PROMPT", "/data/AI/project-maya/tests/bench-prompt.txt")


def wait_ready(timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=3) as r:
                d = json.load(r)
            if d.get("data"):
                time.sleep(3)
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def bench(max_tokens, runs):
    with open(PROMPT_FILE) as f:
        content = f.read()
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
    }).encode()
    for i in range(runs):
        t0 = time.time()
        req = urllib.request.Request(
            BASE + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.load(r)
        wall = time.time() - t0
        text = out["choices"][0]["message"].get("content") or ""
        with urllib.request.urlopen(BASE + "/v1/status", timeout=5) as r:
            lt = json.load(r).get("last_timings", {})
        dn, da = lt.get("draft_n", 0), lt.get("draft_n_accepted", 0)
        print(f"run{i+1}: wall {wall:.1f}s  engine {lt.get('predicted_per_second', 0):.1f} tok/s "
              f"({lt.get('predicted_n')} tokens, prompt {lt.get('prompt_n')}, "
              f"acceptance {da}/{dn} = {100.0 * da / max(1, dn):.1f}%)  "
              f"chars {len(text)}", flush=True)


if __name__ == "__main__":
    mt = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if not wait_ready():
        print("engine not ready", file=sys.stderr)
        sys.exit(1)
    bench(mt, runs)
