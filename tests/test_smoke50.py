# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit, negative-grader, live HTTP server, and hygiene tests for Apache-2.0 `agent-smoke-50`."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_smoke_50.suite import build_all_50_smoke_prompts, run_negative_selftest


def test_all_50_mock_and_negative_selftest():
    prompts = build_all_50_smoke_prompts()
    assert len(prompts) == 50
    run_negative_selftest(prompts)
    for p in prompts:
        ok, errs = p.verifier(p.mock_answer, "stop", max(1, len(p.mock_answer) // 4))
        assert ok, f"{p.id} mock failed strict verifier: {errs}"
        if p.recount_verifier is not None:
            ok_rc, errs_rc = p.recount_verifier(p.mock_answer, "stop", max(1, len(p.mock_answer) // 4))
            assert ok_rc, f"{p.id} mock failed recount verifier: {errs_rc}"


def test_grd_10_case_insensitivity():
    prompts = {p.id: p for p in build_all_50_smoke_prompts()}
    p10 = prompts["grd_10_contradiction_catch"]
    for variant in (
        "`worker-2` at `10:01:09`.",
        "WORKER-2 hit OOM at 10:01:09.",
        "Worker-2 at 10:01:09",
    ):
        ok, errs = p10.verifier(variant, "stop", 10)
        assert ok, f"grd_10 rejected valid case variant {variant!r}: {errs}"


def test_unified_diff_dual_strict_and_recount():
    prompts = [p for p in build_all_50_smoke_prompts() if p.category == "unified_diff"]
    assert len(prompts) == 10
    p0 = prompts[0]
    assert p0.recount_verifier is not None
    # Corrupt ONLY the @@ hunk line count (e.g., @@ -1,4 +1,6 @@ -> @@ -1,4 +1,7 @@) while keeping exact patch body!
    bad_count_diff = p0.mock_answer.replace("@@ -1,4 +1,6 @@", "@@ -1,4 +1,7 @@", 1)
    assert bad_count_diff != p0.mock_answer
    ok_strict, errs_strict = p0.verifier(bad_count_diff, "stop", 30)
    ok_recount, errs_recount = p0.recount_verifier(bad_count_diff, "stop", 30)
    assert not ok_strict and errs_strict, "Expected strict @@ verifier to reject off-by-1 hunk line count"
    assert ok_recount and not errs_recount, f"Expected git apply --recount verifier to pass: {errs_recount}"


def test_live_openai_http_end_to_end():
    prompts = build_all_50_smoke_prompts()[:5]
    ans_by_msg = {p.messages[-1]["content"]: p.mock_answer for p in prompts}

    class _MockOAIHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            last_msg = req["messages"][-1]["content"]
            reply = ans_by_msg[last_msg]
            body = json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": max(1, len(reply) // 4)},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _MockOAIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            out_jsonl = pathlib.Path(td) / "out.jsonl"
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "run_smoke50.py"),
                    "--backend", "openai",
                    "--base-url", f"http://127.0.0.1:{port}/v1",
                    "--model", "mock-oai",
                    "--limit", "5",
                    "--output", str(out_jsonl),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "OVERALL (strict @@):  5/ 5 (100.0%)" in res.stdout, res.stdout
            rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(rows) == 5
            for r in rows:
                assert r["passed"] is True and r["passed_recount"] is True
                assert "decode_tok_s" in r and "errors" in r and "recount_errors" in r
    finally:
        srv.shutdown()
        srv.server_close()


def test_public_repo_hygiene():
    """Verify zero personal host paths or hardcoded non-loopback IPv4 addresses in the public repo."""
    import re

    personal_path_re = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+")
    ipv4_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    allowed_ips = {"127.0.0.1", "0.0.0.0", "10.0.0.1", "192.0.2.1", "198.51.100.1", "203.0.113.1"}
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or p == pathlib.Path(__file__).resolve():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not personal_path_re.search(txt), f"HYGIENE VIOLATION in {p.relative_to(REPO_ROOT)}: personal host path"
        for ip in ipv4_re.findall(txt):
            assert ip in allowed_ips or ip.startswith(("127.", "10.", "192.168.")), (
                f"HYGIENE VIOLATION in {p.relative_to(REPO_ROOT)}: non-local IPv4 literal {ip!r}"
            )


if __name__ == "__main__":
    test_all_50_mock_and_negative_selftest()
    test_grd_10_case_insensitivity()
    test_unified_diff_dual_strict_and_recount()
    test_live_openai_http_end_to_end()
    test_public_repo_hygiene()
    print("[PASS] All standalone Apache-2.0 agent-smoke-50 tests & hygiene audits PASSED!")
