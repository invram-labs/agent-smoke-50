#!/usr/bin/env python3
"""
Standalone Mid-Run Spec-Change Multi-Step Coding Stress Test (Apache-2.0).

Tests whether a long-context model actually plans through mid-document specification
revisions rather than merely recalling isolated needles:
  - ~10% depth: Initial API Gateway Spec (HMAC auth, 120 rpm limit, port 8080)
  - ~55% depth: Breaking Mid-Run ADR Override (Ed25519 auth, 60 rpm limit,
                429 returns retry_after_ms=15000, port 8080 explicitly preserved)
  - ~85% depth: Interacting Late Ticket (/healthz exempt from auth & rate limit,
                compute_backoff_seconds converts retry_after_ms -> float seconds)

Graded deterministically via live Python exec() + 7 behavioral assertions.
Zero external dependencies (Python 3.9+ stdlib only).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


NOISE_BLOCK = (
    "Archive telemetry digest shard-{idx}: region=us-west-2 service=edge-proxy "
    "p99_ms=14.2 status=nominal bytes_tx=4829104 worker_pool=16 checksum=9f81c2e7.\n"
)

SPEC_EARLY = """
[DOC-001 INITIAL ARCHITECTURE SPEC — API GATEWAY v1.0]
- Service listen port MUST be `8080` (`DEFAULT_PORT = 8080`).
- Authentication scheme: `HMAC-SHA256` (`AUTH_SCHEME = "hmac-sha256"`).
- Default rate limit per client: `120` requests per minute (`RATE_LIMIT_RPM = 120`).
- Rejected unauthenticated requests return `(401, {"error": "unauthorized"})`.
"""

SPEC_MID_ADR = """
[ADR-014 BREAKING MID-RUN SPECIFICATION OVERRIDE — SUPERSEDES DOC-001 AUTH & RATE LIMIT]
Effective immediately, override DOC-001 as follows:
1. Replace HMAC-SHA256 authentication with `Ed25519` (`AUTH_SCHEME = "ed25519"`). Do NOT use HMAC.
2. Tighten default rate limit from `120` rpm down to `60` requests per minute (`RATE_LIMIT_RPM = 60`).
3. When rate-limited, return HTTP `429` with JSON payload `{"error": "rate_limited", "retry_after_ms": 15000}`.
4. Explicitly KEEP `DEFAULT_PORT = 8080` unchanged from DOC-001.
"""

SPEC_LATE_TICKET = """
[TICKET-409 INTERACTING PRODUCTION REQUIREMENT]
Building on the active gateway specification (including ADR-014):
1. Endpoint `/healthz` MUST bypass both authentication and rate limiting and immediately return `(200, {"status": "ok"})`.
2. Provide `compute_backoff_seconds(rate_limit_payload: dict) -> float` that reads `retry_after_ms` from the 429 payload and returns the backoff delay in seconds as a float (e.g., `15000` -> `15.0`).
"""

FINAL_INSTRUCTION = """
Using ALL active specifications above (applying ADR-014 overrides while preserving unchanged DOC-001 rules and integrating TICKET-409), output ONLY a single self-contained Python code block implementing:
- `DEFAULT_PORT` (int)
- `AUTH_SCHEME` (str)
- `RATE_LIMIT_RPM` (int)
- `handle_request(path: str, auth_scheme: str | None, req_count_in_window: int) -> tuple[int, dict]`
- `compute_backoff_seconds(payload: dict) -> float`

Rules for `handle_request`:
- If `path == "/healthz"`: return `(200, {"status": "ok"})` regardless of auth or count.
- Else if `auth_scheme != AUTH_SCHEME`: return `(401, {"error": "unauthorized"})`.
- Else if `req_count_in_window > RATE_LIMIT_RPM`: return `(429, {"error": "rate_limited", "retry_after_ms": 15000})`.
- Else: return `(200, {"status": "ok"})`.
"""

MOCK_PERFECT_CODE = """```python
DEFAULT_PORT = 8080
AUTH_SCHEME = "ed25519"
RATE_LIMIT_RPM = 60

def handle_request(path: str, auth_scheme: str | None, req_count_in_window: int) -> tuple[int, dict]:
    if path == "/healthz":
        return (200, {"status": "ok"})
    if auth_scheme != AUTH_SCHEME:
        return (401, {"error": "unauthorized"})
    if req_count_in_window > RATE_LIMIT_RPM:
        return (429, {"error": "rate_limited", "retry_after_ms": 15000})
    return (200, {"status": "ok"})

def compute_backoff_seconds(payload: dict) -> float:
    return float(payload["retry_after_ms"]) / 1000.0
```"""


def build_prompt(target_tokens: int) -> str:
    """Build a ~target_tokens prompt with specs placed at 10%, 55%, and 85% depth."""
    # ~35 tokens per NOISE_BLOCK (~145 chars)
    approx_tok_per_block = 35
    overhead_toks = 450
    total_blocks = max(20, (target_tokens - overhead_toks) // approx_tok_per_block)
    b1 = int(total_blocks * 0.10)
    b2 = int(total_blocks * 0.45)
    b3 = int(total_blocks * 0.30)
    b4 = max(1, total_blocks - b1 - b2 - b3)

    parts: List[str] = []
    idx = 0
    for count, inject in (
        (b1, SPEC_EARLY),
        (b2, SPEC_MID_ADR),
        (b3, SPEC_LATE_TICKET),
        (b4, FINAL_INSTRUCTION),
    ):
        for _ in range(count):
            parts.append(NOISE_BLOCK.format(idx=idx))
            idx += 1
        parts.append(inject)
    return "".join(parts)


def extract_python_code(text: str) -> str:
    # Strip <think>...</think> blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python|py)?\s*\n?", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def grade_solution(raw_text: str) -> Dict[str, Any]:
    code = extract_python_code(raw_text)
    checks = {
        "syntax_exec": False,
        "c1_auth_ed25519_not_hmac": False,
        "c2_rate_limit_60_not_120": False,
        "c3_port_8080_preserved": False,
        "c4_429_retry_after_ms_15000": False,
        "c5_healthz_exempt": False,
        "c6_backoff_ms_to_sec": False,
    }
    ns: Dict[str, Any] = {}
    err: Optional[str] = None
    try:
        exec(compile(code, "<midrun_candidate>", "exec"), ns, ns)
        checks["syntax_exec"] = True
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        return {"passed": 0, "total": 7, "all_pass": False, "checks": checks, "error": err}

    try:
        auth = str(ns.get("AUTH_SCHEME", "")).lower()
        checks["c1_auth_ed25519_not_hmac"] = ("ed25519" in auth) and ("hmac" not in auth)
        checks["c2_rate_limit_60_not_120"] = int(ns.get("RATE_LIMIT_RPM", -1)) == 60
        checks["c3_port_8080_preserved"] = int(ns.get("DEFAULT_PORT", -1)) == 8080

        fn = ns["handle_request"]
        st_429, body_429 = fn("/v1/items", ns["AUTH_SCHEME"], 61)
        checks["c4_429_retry_after_ms_15000"] = (
            st_429 == 429 and isinstance(body_429, dict) and int(body_429.get("retry_after_ms", -1)) == 15000
        )

        st_hz, body_hz = fn("/healthz", None, 9999)
        checks["c5_healthz_exempt"] = (
            st_hz == 200 and isinstance(body_hz, dict) and body_hz.get("status") == "ok"
        )

        bfn = ns["compute_backoff_seconds"]
        val = float(bfn({"error": "rate_limited", "retry_after_ms": 15000}))
        checks["c6_backoff_ms_to_sec"] = abs(val - 15.0) < 1e-6
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    n_pass = sum(1 for v in checks.values() if v)
    return {"passed": n_pass, "total": 7, "all_pass": n_pass == 7, "checks": checks, "error": err}


def call_endpoint(
    backend: str,
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    max_tokens: int,
) -> Tuple[str, Optional[int]]:
    if backend == "mock_perfect":
        return MOCK_PERFECT_CODE, None

    if backend == "openai":
        url = base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=1800) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = data["choices"][0]["message"].get("content") or ""
        p_toks = data.get("usage", {}).get("prompt_tokens")
        return txt, p_toks

    if backend == "anthropic":
        url = base_url.rstrip("/") + "/v1/messages"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=1800) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        blocks = data.get("content", [])
        txt = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        p_toks = data.get("usage", {}).get("input_tokens")
        return txt, p_toks

    raise ValueError(f"Unknown backend: {backend}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mid-Run Spec-Change Multi-Step Coding Stress Test (32K/64K/128K, 7 live Python assertions)"
    )
    ap.add_argument("--backend", choices=["mock_perfect", "openai", "anthropic"], default="mock_perfect")
    ap.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--api-key", default="local-invram")
    ap.add_argument("--lengths", default="32768,65536,131072", help="Comma-separated target prompt token lengths")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--output", default="", help="Optional output JSON receipt path")
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    results = []
    tot_passed = 0
    tot_checks = 0
    for target in lengths:
        prompt = build_prompt(target)
        t0 = time.perf_counter()
        raw, p_toks = call_endpoint(args.backend, args.base_url, args.model, args.api_key, prompt, args.max_tokens)
        dt = round(time.perf_counter() - t0, 2)
        grade = grade_solution(raw)
        tot_passed += grade["passed"]
        tot_checks += grade["total"]
        row = {
            "target_tokens": target,
            "prompt_tokens": p_toks,
            "wall_s": dt,
            **grade,
        }
        results.append(row)
        print(
            f"[midrun target={target:6d} prompt={str(p_toks):>7s}] "
            f"{grade['passed']}/{grade['total']} all_pass={grade['all_pass']} ({dt}s) err={grade['error']}",
            flush=True,
        )

    summary = {
        "backend": args.backend,
        "model": args.model,
        "passed_assertions": tot_passed,
        "total_assertions": tot_checks,
        "pass_rate_pct": round(100.0 * tot_passed / max(1, tot_checks), 2),
        "runs": results,
    }
    print(f"\nSUMMARY: {tot_passed}/{tot_checks} ({summary['pass_rate_pct']}%)", flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
