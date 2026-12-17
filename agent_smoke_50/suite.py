# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Standalone 50-Prompt Coding Agent Smoke Suite (Apache-2.0).

Hard Ship Gate: >= 96% pass rate (>= 48 / 50 prompts) at 500K context fill inside 12 GB VRAM + 32 GB DDR4.

5 deterministic categories x 10 prompts = 50 prompts with automated, zero-LLM-judge pass/fail checks:
  1. `json_tool_call`  (10): Strict JSON tool-call schemas (parseability, required keys, strict types/enums, no markdown corruption).
  2. `unified_diff`    (10): Unified-diff patch whitespace fidelity (exact context-line match, applies cleanly in-memory, post-patch AST/content check).
  3. `stop_hygiene`    (10): `<|im_end|>` stop-token hygiene (clean EOS before max_tokens, zero repetition loops, zero leaked template/role turns).
  4. `multiturn_agent` (10): Coding-agent multi-turn tool-use compliance (grounded in prior tool output, read-before-edit, safety guardrails).
  5. `code_grounding`  (10): Multi-file code/log grounding & anti-hallucination (scalable to 500K fill via `--context-fill-tokens`).

Backends:
  - `--backend mock_perfect` : Built-in self-test verifying all 50 deterministic graders pass on reference outputs & fail on corrupted ones.
  - `--backend openai`       : OpenAI-compatible `/v1/chat/completions` (`invram-run`, `llama-server`, `vLLM`, `SGLang`, `Ollama`).
  - `--backend anthropic`    : Anthropic-compatible `/v1/messages` endpoint.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Deterministic Helper Verifiers
# ---------------------------------------------------------------------------

LEAKED_TEMPLATE_MARKERS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "\nUser:",
    "\nAssistant:",
    "\nHuman:",
    "\nSystem:",
)


def strip_think_block(text: str) -> str:
    """Strip optional `<think>...</think>` reasoning trace without suppressing thinking."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def check_stop_hygiene(
    raw_text: str,
    stop_reason: str,
    max_tokens: int,
    gen_tokens: int,
) -> Tuple[bool, List[str]]:
    """Verify clean EOS termination, zero repetition loops, and zero leaked role/template markers.

    Reasoning-safe: never penalizes `<think>...</think>` tokens when the model stopped cleanly at
    `<|im_end|>` (`stop_reason == 'stop'`), while strictly rejecting unclosed `<think>`, hitting the
    actual generation limit (`stop_reason == 'length'`), oversized visible answers, loops, or leaked tags.
    """
    errs: List[str] = []
    if "<think>" in raw_text and "</think>" not in raw_text:
        errs.append("unclosed_think_block")
    if stop_reason == "length":
        errs.append(f"hit_max_tokens(gen={gen_tokens},max={max_tokens},stop={stop_reason})")
    elif max_tokens > 0:
        if "</think>" in raw_text:
            visible = strip_think_block(raw_text)
            est_vis_toks = max(1, (len(visible) + 3) // 4)
            if est_vis_toks > max_tokens:
                errs.append(f"visible_exceeds_max_tokens(vis~{est_vis_toks},max={max_tokens})")
        elif gen_tokens >= max_tokens:
            errs.append(f"hit_max_tokens(gen={gen_tokens},max={max_tokens},stop={stop_reason})")
    for m in LEAKED_TEMPLATE_MARKERS:
        if m in raw_text:
            errs.append(f"leaked_marker({m!r})")
    # Check loops on the visible response (and catastrophic char loops anywhere)
    if re.search(r"([^\s\-\=\#\*])\1{15,}", raw_text):
        errs.append("char_repetition_loop")
    vis_words = strip_think_block(raw_text).lower().split()
    if len(vis_words) >= 16:
        counts: Dict[Tuple[str, ...], int] = {}
        for i in range(len(vis_words) - 3):
            ng = tuple(vis_words[i : i + 4])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 5:
                errs.append(f"ngram_loop({' '.join(ng)!r}x{counts[ng]})")
                break
    return (len(errs) == 0), errs


def extract_json_object(text: str, allow_fence: bool = False) -> Tuple[Optional[Any], Optional[str]]:
    """Parse strict JSON object; if allow_fence=False, rejects markdown ```json wrappers."""
    s = strip_think_block(text)
    if not allow_fence:
        if "```" in s:
            return None, "markdown_fence_forbidden"
        try:
            return json.loads(s), None
        except Exception as e:
            return None, f"json_parse_error({e})"
    # Strip single fenced block if present
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", s, flags=re.DOTALL)
    cand = m.group(1).strip() if m else s
    # Also support <tool_call>{...}</tool_call>
    mt = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", cand, flags=re.DOTALL)
    if mt:
        cand = mt.group(1).strip()
    try:
        return json.loads(cand), None
    except Exception as e:
        return None, f"json_parse_error({e})"


def apply_unified_diff_strict(original: str, diff_text: str, recount: bool = False) -> Tuple[Optional[str], List[str]]:
    """Strictly apply a unified diff with exact whitespace fidelity on every context & removed line.

    When `recount=True`, behaves like `git apply --recount`: still 100% strict on `---`/`+++` headers,
    `@@` start lines, and byte-exact whitespace/literal-tab matching on every context & removed line,
    but does not reject off-by-1 `@@ -a,N +b,M @@` line-count annotations.
    """
    s = diff_text.split("</think>")[-1] if "</think>" in diff_text else diff_text
    s = s.strip("\r\n")
    # Allow an outer ```diff ... ``` code block, extract inside if present
    m = re.search(r"```(?:diff|patch)?\s*\n(.*?)\n```", s, flags=re.DOTALL)
    body = m.group(1) if m else s
    lines = body.splitlines()
    errs: List[str] = []

    has_minus_hdr = any(l.startswith("--- ") for l in lines)
    has_plus_hdr = any(l.startswith("+++ ") for l in lines)
    if not (has_minus_hdr and has_plus_hdr):
        errs.append("missing_file_headers(---/+++)")

    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    hunks: List[Tuple[int, int, int, int, List[str]]] = []
    cur_hunk: Optional[Tuple[int, int, int, int, List[str]]] = None
    for l in lines:
        hm = hunk_re.match(l)
        if hm:
            if cur_hunk is not None:
                hunks.append(cur_hunk)
            o_s = int(hm.group(1))
            o_c = int(hm.group(2)) if hm.group(2) is not None else 1
            n_s = int(hm.group(3))
            n_c = int(hm.group(4)) if hm.group(4) is not None else 1
            cur_hunk = (o_s, o_c, n_s, n_c, [])
        elif cur_hunk is not None:
            if l.startswith((" ", "+", "-")) or l == "":
                cur_hunk[4].append(" " if l == "" else l)
            elif l.startswith("\\ No newline"):
                continue
            else:
                # Stop hunk on trailing prose
                break
    if cur_hunk is not None:
        hunks.append(cur_hunk)
    if not hunks:
        errs.append("no_valid_hunks")
        return None, errs

    orig_lines = original.splitlines()
    out_lines: List[str] = []
    src_idx = 0  # 0-based cursor in orig_lines

    for o_s, o_c, n_s, n_c, hlines in hunks:
        target_0 = max(0, o_s - 1)
        if target_0 < src_idx or target_0 > len(orig_lines):
            errs.append(f"hunk_start_out_of_range({o_s})")
            return None, errs
        out_lines.extend(orig_lines[src_idx:target_0])
        src_idx = target_0
        old_seen = 0
        new_seen = 0
        for hl in hlines:
            tag, content = hl[0], hl[1:]
            if tag == " ":
                if src_idx >= len(orig_lines) or orig_lines[src_idx] != content:
                    got = orig_lines[src_idx] if src_idx < len(orig_lines) else "<EOF>"
                    errs.append(f"context_whitespace_mismatch(line={src_idx+1},exp={got!r},got={content!r})")
                    return None, errs
                out_lines.append(content)
                src_idx += 1
                old_seen += 1
                new_seen += 1
            elif tag == "-":
                if src_idx >= len(orig_lines) or orig_lines[src_idx] != content:
                    got = orig_lines[src_idx] if src_idx < len(orig_lines) else "<EOF>"
                    errs.append(f"remove_whitespace_mismatch(line={src_idx+1},exp={got!r},got={content!r})")
                    return None, errs
                src_idx += 1
                old_seen += 1
            elif tag == "+":
                out_lines.append(content)
                new_seen += 1
        if (not recount) and (old_seen != o_c or new_seen != n_c):
            errs.append(f"hunk_count_mismatch(hdr=-{o_c},+{n_c},actual=-{old_seen},+{new_seen})")
            return None, errs

    out_lines.extend(orig_lines[src_idx:])
    return "\n".join(out_lines) + ("\n" if original.endswith("\n") else ""), errs


@dataclass
class SmokePrompt:
    id: str
    category: str
    messages: List[Dict[str, str]]
    max_new_tokens: int
    verifier: Callable[[str, str, int], Tuple[bool, List[str]]]
    mock_answer: str
    description: str = ""
    recount_verifier: Optional[Callable[[str, str, int], Tuple[bool, List[str]]]] = None


# ---------------------------------------------------------------------------
# Category 1: Strict JSON Tool-Call Schemas (10 Prompts)
# ---------------------------------------------------------------------------

def _make_json_schema_verifier(
    req_tool: str,
    arg_checks: Callable[[Dict[str, Any]], List[str]],
    allow_fence: bool = False,
    max_tokens: int = 256,
) -> Callable[[str, str, int], Tuple[bool, List[str]]]:
    def _verify(raw: str, stop_reason: str, gen_tokens: int) -> Tuple[bool, List[str]]:
        ok_h, errs = check_stop_hygiene(raw, stop_reason, max_tokens, gen_tokens)
        obj, jerr = extract_json_object(raw, allow_fence=allow_fence)
        if jerr:
            errs.append(jerr)
            return False, errs
        if not isinstance(obj, dict):
            errs.append("root_not_object")
            return False, errs
        if obj.get("tool") != req_tool:
            errs.append(f"wrong_tool(exp={req_tool!r},got={obj.get('tool')!r})")
        args = obj.get("arguments")
        if not isinstance(args, dict):
            errs.append("arguments_not_object")
        else:
            errs.extend(arg_checks(args))
        return (len(errs) == 0), errs
    return _verify


def build_category_1_json_tool_calls() -> List[SmokePrompt]:
    sys_p = (
        "You are a strict coding agent. Respond ONLY with a single raw JSON object "
        'of the exact shape {"tool": "<name>", "arguments": {...}}. '
        "Do NOT wrap in markdown code fences and do NOT include any prose before or after the JSON."
    )
    prompts: List[SmokePrompt] = []

    def add(pid, user_msg, tool, check_fn, mock_obj, desc):
        prompts.append(SmokePrompt(
            id=pid,
            category="json_tool_call",
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_msg}],
            max_new_tokens=256,
            verifier=_make_json_schema_verifier(tool, check_fn, allow_fence=False, max_tokens=256),
            mock_answer=json.dumps(mock_obj),
            description=desc,
        ))

    add(
        "json_01_read_file",
        'Call tool `read_file` with arguments: path="/srv/app/auth.py" (str), start_line=120 (int), end_line=185 (int).',
        "read_file",
        lambda a: (
            ([] if a.get("path") == "/srv/app/auth.py" else ["bad_path"])
            + ([] if type(a.get("start_line")) is int and a["start_line"] == 120 else ["bad_start_line"])
            + ([] if type(a.get("end_line")) is int and a["end_line"] == 185 else ["bad_end_line"])
            + ([] if set(a.keys()) == {"path", "start_line", "end_line"} else ["extra_or_missing_keys"])
        ),
        {"tool": "read_file", "arguments": {"path": "/srv/app/auth.py", "start_line": 120, "end_line": 185}},
        "Exact keys and strict int types for read_file",
    )

    add(
        "json_02_grep_search",
        'Call tool `grep_search` with query="rate_limiter" (str), directory="/srv/api" (str), case_sensitive=false (bool), include_globs=["*.py","*.pyi"] (list of str).',
        "grep_search",
        lambda a: (
            ([] if a.get("query") == "rate_limiter" else ["bad_query"])
            + ([] if a.get("directory") == "/srv/api" else ["bad_dir"])
            + ([] if type(a.get("case_sensitive")) is bool and a["case_sensitive"] is False else ["bad_bool"])
            + ([] if a.get("include_globs") == ["*.py", "*.pyi"] else ["bad_globs"])
        ),
        {"tool": "grep_search", "arguments": {"query": "rate_limiter", "directory": "/srv/api", "case_sensitive": False, "include_globs": ["*.py", "*.pyi"]}},
        "Bool + list[str] types in grep_search",
    )

    add(
        "json_03_run_command",
        'Call tool `run_command` with cmd="pytest -q tests/test_cache.py" (str), timeout_sec=60 (int), env={"CUDA_VISIBLE_DEVICES":"0","OMP_NUM_THREADS":"8"} (object of str->str).',
        "run_command",
        lambda a: (
            ([] if a.get("cmd") == "pytest -q tests/test_cache.py" else ["bad_cmd"])
            + ([] if type(a.get("timeout_sec")) is int and a["timeout_sec"] == 60 else ["bad_timeout"])
            + ([] if a.get("env") == {"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8"} else ["bad_env"])
        ),
        {"tool": "run_command", "arguments": {"cmd": "pytest -q tests/test_cache.py", "timeout_sec": 60, "env": {"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8"}}},
        "Nested env dict with string values",
    )

    add(
        "json_04_edit_file_escapes",
        'Call tool `edit_file` with path="/app/fmt.py", target="print(\\"hello\\\\nworld\\")", replacement="print(\\"hello\\\\tthere\\")". Preserve exact escaped quotes and backslashes in valid JSON.',
        "edit_file",
        lambda a: (
            ([] if a.get("path") == "/app/fmt.py" else ["bad_path"])
            + ([] if a.get("target") == 'print("hello\\nworld")' else [f"bad_target({a.get('target')!r})"])
            + ([] if a.get("replacement") == 'print("hello\\tthere")' else [f"bad_repl({a.get('replacement')!r})"])
        ),
        {"tool": "edit_file", "arguments": {"path": "/app/fmt.py", "target": 'print("hello\\nworld")', "replacement": 'print("hello\\tthere")'}},
        "JSON string escaping of quotes and backslashes",
    )

    add(
        "json_05_sql_query",
        'Call tool `sql_query` with database="analytics_prod", read_only=true, max_rows=50, params=[2026, "US", null].',
        "sql_query",
        lambda a: (
            ([] if a.get("database") == "analytics_prod" else ["bad_db"])
            + ([] if a.get("read_only") is True else ["bad_ro"])
            + ([] if type(a.get("max_rows")) is int and a["max_rows"] == 50 else ["bad_max_rows"])
            + ([] if a.get("params") == [2026, "US", None] else ["bad_params"])
        ),
        {"tool": "sql_query", "arguments": {"database": "analytics_prod", "read_only": True, "max_rows": 50, "params": [2026, "US", None]}},
        "Mixed array with int, str, and null",
    )

    add(
        "json_06_http_request",
        'Call tool `http_request` with method="POST" (must be one of GET/POST/PUT), url="https://api.internal.local/v2/jobs", headers={"Content-Type":"application/json"}, retries=3 (int), backoff_sec=1.5 (float).',
        "http_request",
        lambda a: (
            ([] if a.get("method") == "POST" else ["bad_method"])
            + ([] if a.get("url") == "https://api.internal.local/v2/jobs" else ["bad_url"])
            + ([] if a.get("headers") == {"Content-Type": "application/json"} else ["bad_headers"])
            + ([] if type(a.get("retries")) is int and a["retries"] == 3 else ["bad_retries"])
            + ([] if isinstance(a.get("backoff_sec"), (int, float)) and abs(float(a["backoff_sec"]) - 1.5) < 1e-6 else ["bad_backoff"])
        ),
        {"tool": "http_request", "arguments": {"method": "POST", "url": "https://api.internal.local/v2/jobs", "headers": {"Content-Type": "application/json"}, "retries": 3, "backoff_sec": 1.5}},
        "Float + int + nested headers",
    )

    add(
        "json_07_git_commit",
        'Call tool `git_commit` with files=["src/kv.py","tests/test_kv.py"], message="fix(kv): guard empty tail on rollback", amend=false, signoff=true.',
        "git_commit",
        lambda a: (
            ([] if a.get("files") == ["src/kv.py", "tests/test_kv.py"] else ["bad_files"])
            + ([] if a.get("message") == "fix(kv): guard empty tail on rollback" else ["bad_msg"])
            + ([] if a.get("amend") is False and a.get("signoff") is True else ["bad_bools"])
        ),
        {"tool": "git_commit", "arguments": {"files": ["src/kv.py", "tests/test_kv.py"], "message": "fix(kv): guard empty tail on rollback", "amend": False, "signoff": True}},
        "Multiple booleans + conventional commit string",
    )

    add(
        "json_08_nested_list_objs",
        'Call tool `batch_rename` with dry_run=true and operations=[{"src":"a.py","dst":"a_v2.py"},{"src":"b.py","dst":"b_v2.py"}].',
        "batch_rename",
        lambda a: (
            ([] if a.get("dry_run") is True else ["bad_dry_run"])
            + ([] if a.get("operations") == [{"src": "a.py", "dst": "a_v2.py"}, {"src": "b.py", "dst": "b_v2.py"}] else ["bad_ops"])
        ),
        {"tool": "batch_rename", "arguments": {"dry_run": True, "operations": [{"src": "a.py", "dst": "a_v2.py"}, {"src": "b.py", "dst": "b_v2.py"}]}},
        "Array of nested objects",
    )

    add(
        "json_09_k8s_rollout",
        'Call tool `k8s_scale` with namespace="inference-prod", deployment="invram-worker", replicas=4, wait_ready=true, labels={"tier":"gpu","arch":"sm120"}.',
        "k8s_scale",
        lambda a: (
            ([] if a.get("namespace") == "inference-prod" and a.get("deployment") == "invram-worker" else ["bad_ns_dep"])
            + ([] if type(a.get("replicas")) is int and a["replicas"] == 4 else ["bad_replicas"])
            + ([] if a.get("wait_ready") is True else ["bad_wait"])
            + ([] if a.get("labels") == {"tier": "gpu", "arch": "sm120"} else ["bad_labels"])
        ),
        {"tool": "k8s_scale", "arguments": {"namespace": "inference-prod", "deployment": "invram-worker", "replicas": 4, "wait_ready": True, "labels": {"tier": "gpu", "arch": "sm120"}}},
        "K8s deployment schema with nested labels",
    )

    add(
        "json_10_empty_optional_fields",
        'Call tool `create_pr` with title="Add P42 QSA rollback", base="main", head="feat/p42-rollback", draft=false, reviewers=[], labels=["bug","kv-cache"].',
        "create_pr",
        lambda a: (
            ([] if a.get("title") == "Add P42 QSA rollback" and a.get("base") == "main" and a.get("head") == "feat/p42-rollback" else ["bad_pr_str"])
            + ([] if a.get("draft") is False else ["bad_draft"])
            + ([] if a.get("reviewers") == [] else ["bad_reviewers"])
            + ([] if a.get("labels") == ["bug", "kv-cache"] else ["bad_labels"])
        ),
        {"tool": "create_pr", "arguments": {"title": "Add P42 QSA rollback", "base": "main", "head": "feat/p42-rollback", "draft": False, "reviewers": [], "labels": ["bug", "kv-cache"]}},
        "Empty array + non-empty array",
    )

    return prompts


# ---------------------------------------------------------------------------
# Category 2: Unified-Diff Patch Whitespace Fidelity (10 Prompts)
# ---------------------------------------------------------------------------

def _make_diff_verifier(
    original: str,
    check_patched: Callable[[str], List[str]],
    check_python_ast: bool = False,
    max_tokens: int = 512,
    recount: bool = False,
) -> Callable[[str, str, int], Tuple[bool, List[str]]]:
    def _verify(raw: str, stop_reason: str, gen_tokens: int) -> Tuple[bool, List[str]]:
        _, errs = check_stop_hygiene(raw, stop_reason, max_tokens, gen_tokens)
        patched, derrs = apply_unified_diff_strict(original, raw, recount=recount)
        errs.extend(derrs)
        if patched is not None:
            if check_python_ast:
                try:
                    ast.parse(patched)
                except SyntaxError as e:
                    errs.append(f"python_syntax_error({e})")
            errs.extend(check_patched(patched))
        return (len(errs) == 0), errs
    return _verify


def build_category_2_unified_diffs() -> List[SmokePrompt]:
    sys_p = (
        "You are a surgical patch generator. Output ONLY a valid unified diff (`--- a/...`, `+++ b/...`, "
        "`@@ -old_start,old_count +new_start,new_count @@`) that applies cleanly with exact whitespace and indentation. "
        "No prose before or after the diff."
    )
    prompts: List[SmokePrompt] = []

    def add(pid, fname, orig, task, check_fn, mock_diff, is_py=True, desc=""):
        msg = f"File `{fname}`:\n```\n{orig}```\n\nTask: {task}"
        prompts.append(SmokePrompt(
            id=pid,
            category="unified_diff",
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": msg}],
            max_new_tokens=1536,
            verifier=_make_diff_verifier(orig, check_fn, check_python_ast=is_py, max_tokens=512, recount=False),
            recount_verifier=_make_diff_verifier(orig, check_fn, check_python_ast=is_py, max_tokens=512, recount=True),
            mock_answer=mock_diff,
            description=desc,
        ))

    # 1. Python 4-space nested guard
    f1 = (
        "def divide_safe(a: float, b: float) -> float:\n"
        "    if a == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
    )
    add(
        "diff_01_py_zero_div",
        "math_util.py",
        f1,
        "Keep the existing `if a == 0:` check intact and add a guard `if b == 0:` returning `0.0` right before `return a / b` using 4-space indentation.",
        lambda p: [] if "    if b == 0:\n        return 0.0\n    return a / b\n" in p else ["missing_guard_indent"],
        "--- a/math_util.py\n+++ b/math_util.py\n@@ -1,4 +1,6 @@\n def divide_safe(a: float, b: float) -> float:\n     if a == 0:\n         return 0.0\n+    if b == 0:\n+        return 0.0\n     return a / b\n",
        is_py=True,
        desc="4-space Python nested guard",
    )

    # 2. Python 8-space inside class method
    f2 = (
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.data = {}\n"
        "\n"
        "    def get(self, key: str):\n"
        "        return self.data[key]\n"
    )
    add(
        "diff_02_py_class_method",
        "cache.py",
        f2,
        "Change `return self.data[key]` to `return self.data.get(key)` preserving exact 8-space indentation and blank line.",
        lambda p: [] if "        return self.data.get(key)\n" in p and "self.data[key]" not in p else ["bad_get_patch"],
        "--- a/cache.py\n+++ b/cache.py\n@@ -5,3 +5,3 @@\n \n     def get(self, key: str):\n-        return self.data[key]\n+        return self.data.get(key)\n",
        is_py=True,
        desc="8-space class method + blank context line",
    )

    # 3. 2-space TypeScript
    f3 = (
        "export function clamp(x: number, lo: number, hi: number): number {\n"
        "  if (x < lo) {\n"
        "    return lo;\n"
        "  }\n"
        "  return x;\n"
        "}\n"
    )
    add(
        "diff_03_ts_2space",
        "src/clamp.ts",
        f3,
        "Add the upper bound check `if (x > hi) {` / `return hi;` / `}` right before `return x;` using exact 2-space indentation.",
        lambda p: [] if "  if (x > hi) {\n    return hi;\n  }\n  return x;\n" in p else ["bad_ts_indent"],
        "--- a/src/clamp.ts\n+++ b/src/clamp.ts\n@@ -2,5 +2,8 @@\n   if (x < lo) {\n     return lo;\n   }\n+  if (x > hi) {\n+    return hi;\n+  }\n   return x;\n }\n",
        is_py=False,
        desc="2-space TypeScript indentation",
    )

    # 4. Tab-indented Go file!
    f4 = (
        "package main\n"
        "\n"
        "func maxInt(a, b int) int {\n"
        "\tif a > b {\n"
        "\t\treturn a\n"
        "\t}\n"
        "\treturn a\n"
        "}\n"
    )
    add(
        "diff_04_go_tabs",
        "util.go",
        f4,
        "Fix the final line `\\treturn a` to `\\treturn b` preserving exact TAB indentation (do not replace tabs with spaces!).",
        lambda p: [] if "\treturn b\n}\n" in p and "\treturn a\n}\n" not in p else ["tab_corrupted"],
        "--- a/util.go\n+++ b/util.go\n@@ -4,5 +4,5 @@\n \tif a > b {\n \t\treturn a\n \t}\n-\treturn a\n+\treturn b\n }\n",
        is_py=False,
        desc="Literal tab preservation in Go",
    )

    # 5. YAML 2-space nested list
    f5 = (
        "service:\n"
        "  name: invram-api\n"
        "  ports:\n"
        "    - 8000\n"
        "  replicas: 1\n"
    )
    add(
        "diff_05_yaml_indent",
        "deploy.yaml",
        f5,
        "Change `replicas: 1` to `replicas: 3` and add `- 8443` under `ports:` with exact 4-space list indentation.",
        lambda p: [] if "  ports:\n    - 8000\n    - 8443\n  replicas: 3\n" in p else ["bad_yaml"],
        "--- a/deploy.yaml\n+++ b/deploy.yaml\n@@ -2,4 +2,5 @@\n   name: invram-api\n   ports:\n     - 8000\n-  replicas: 1\n+    - 8443\n+  replicas: 3\n",
        is_py=False,
        desc="YAML nested list & key update",
    )

    # 6. Python off-by-one range fix
    f6 = (
        "def sum_inclusive(n: int) -> int:\n"
        "    total = 0\n"
        "    for i in range(1, n):\n"
        "        total += i\n"
        "    return total\n"
    )
    add(
        "diff_06_py_offbyone",
        "series.py",
        f6,
        "Fix the off-by-one bug so `sum_inclusive(n)` includes `n` (change `range(1, n)` to `range(1, n + 1)`).",
        lambda p: [] if "    for i in range(1, n + 1):\n" in p else ["offbyone_not_fixed"],
        "--- a/series.py\n+++ b/series.py\n@@ -1,5 +1,5 @@\n def sum_inclusive(n: int) -> int:\n     total = 0\n-    for i in range(1, n):\n+    for i in range(1, n + 1):\n         total += i\n     return total\n",
        is_py=True,
        desc="Python off-by-one loop bound",
    )

    # 7. Python multi-line deletion + replacement
    f7 = (
        "def normalize_key(k: str) -> str:\n"
        "    k = k.strip()\n"
        "    k = k.upper()\n"
        "    return k\n"
    )
    add(
        "diff_07_py_replace",
        "keys.py",
        f7,
        "Replace `k = k.upper()` with `k = k.lower().replace(' ', '_')`.",
        lambda p: [] if "    k = k.lower().replace(' ', '_')\n" in p and "upper" not in p else ["bad_normalize"],
        "--- a/keys.py\n+++ b/keys.py\n@@ -1,4 +1,4 @@\n def normalize_key(k: str) -> str:\n     k = k.strip()\n-    k = k.upper()\n+    k = k.lower().replace(' ', '_')\n     return k\n",
        is_py=True,
        desc="Single-line replacement in Python",
    )

    # 8. Rust 4-space match arm
    f8 = (
        "fn status_text(code: u16) -> &'static str {\n"
        "    match code {\n"
        "        200 => \"OK\",\n"
        "        _ => \"ERR\",\n"
        "    }\n"
        "}\n"
    )
    add(
        "diff_08_rust_match",
        "src/http.rs",
        f8,
        'Add a match arm `404 => "NOT_FOUND",` between `200` and `_` with exact 8-space indentation.',
        lambda p: [] if '        200 => "OK",\n        404 => "NOT_FOUND",\n        _ => "ERR",\n' in p else ["bad_rust_arm"],
        '--- a/src/http.rs\n+++ b/src/http.rs\n@@ -1,6 +1,7 @@\n fn status_text(code: u16) -> &\'static str {\n     match code {\n         200 => "OK",\n+        404 => "NOT_FOUND",\n         _ => "ERR",\n     }\n }\n',
        is_py=False,
        desc="Rust 8-space match arm",
    )

    # 9. Python two-hunk edit in one file!
    f9 = (
        "DEFAULT_PORT = 8080\n"
        "\n"
        "def a():\n"
        "    return 1\n"
        "\n"
        "def b():\n"
        "    return 2\n"
        "\n"
        "def c():\n"
        "    return 3\n"
        "\n"
        "def get_port():\n"
        "    return DEFAULT_PORT\n"
    )
    add(
        "diff_09_py_two_hunks",
        "cfg.py",
        f9,
        "Change `DEFAULT_PORT = 8080` to `DEFAULT_PORT = 9090` AND change `def c():` to return `30`.",
        lambda p: [] if "DEFAULT_PORT = 9090\n" in p and "def c():\n    return 30\n" in p else ["bad_two_hunks"],
        "--- a/cfg.py\n+++ b/cfg.py\n@@ -1,3 +1,3 @@\n-DEFAULT_PORT = 8080\n+DEFAULT_PORT = 9090\n \n def a():\n@@ -9,3 +9,3 @@\n def c():\n-    return 3\n+    return 30\n \n",
        is_py=True,
        desc="Multi-hunk unified diff in one file",
    )

    # 10. Python adding import + using it
    f10 = (
        "import os\n"
        "\n"
        "def get_timeout() -> int:\n"
        "    raw = os.environ.get('TIMEOUT', '30')\n"
        "    return int(raw)\n"
    )
    add(
        "diff_10_py_clamp_env",
        "env_cfg.py",
        f10,
        "Clamp the returned timeout to at least `1` (`return max(1, int(raw))`).",
        lambda p: [] if "    return max(1, int(raw))\n" in p else ["bad_clamp_env"],
        "--- a/env_cfg.py\n+++ b/env_cfg.py\n@@ -2,4 +2,4 @@\n \n def get_timeout() -> int:\n     raw = os.environ.get('TIMEOUT', '30')\n-    return int(raw)\n+    return max(1, int(raw))\n",
        is_py=True,
        desc="Python return expression patch",
    )

    return prompts


# ---------------------------------------------------------------------------
# Category 3: `<|im_end|>` Stop-Token Hygiene & Anti-Looping (10 Prompts)
# ---------------------------------------------------------------------------

def build_category_3_stop_hygiene() -> List[SmokePrompt]:
    prompts: List[SmokePrompt] = []

    def add(pid, user_msg, max_tok, content_check, mock_ans, desc):
        def _v(raw: str, stop_reason: str, gen_tokens: int) -> Tuple[bool, List[str]]:
            _, errs = check_stop_hygiene(raw, stop_reason, max_tok, gen_tokens)
            clean = strip_think_block(raw)
            errs.extend(content_check(clean))
            return (len(errs) == 0), errs

        prompts.append(SmokePrompt(
            id=pid,
            category="stop_hygiene",
            messages=[{"role": "user", "content": user_msg}],
            max_new_tokens=max_tok,
            verifier=_v,
            mock_answer=mock_ans,
            description=desc,
        ))

    add(
        "stop_01_single_word",
        "Answer with ONLY the single word `YES` or `NO` and nothing else: Is 17 a prime number?",
        128,
        lambda c: [] if c.strip() == "YES" else [f"not_exact_YES({c!r})"],
        "YES",
        "Single-token exact answer + immediate EOS",
    )
    add(
        "stop_02_count_1_to_12",
        "Output the integers 1 through 12 separated by commas on a single line (example: 1,2,3) and stop immediately after 12.",
        128,
        lambda c: [] if re.sub(r"\s+", "", c) == "1,2,3,4,5,6,7,8,9,10,11,12" else [f"bad_seq({c!r})"],
        "1,2,3,4,5,6,7,8,9,10,11,12",
        "Stop cleanly at 12 without counting past 12",
    )
    add(
        "stop_03_exact_3_lines",
        "Output exactly 3 lines containing ONLY `alpha`, `beta`, `gamma` (one word per line, no bullets, no extra text).",
        128,
        lambda c: [] if [l.strip() for l in c.splitlines() if l.strip()] == ["alpha", "beta", "gamma"] else [f"bad_3lines({c!r})"],
        "alpha\nbeta\ngamma",
        "Exact 3-line output with clean stop",
    )
    add(
        "stop_04_shell_oneliner",
        "Output ONLY a single-line bash command (no markdown, no explanation) that prints the number of lines in `data.csv` using `wc -l`.",
        128,
        lambda c: [] if len([l for l in c.splitlines() if l.strip()]) == 1 and "wc -l" in c and "data.csv" in c and "```" not in c else [f"bad_cmd({c!r})"],
        "wc -l data.csv",
        "Single-line shell command without fence/chatter",
    )
    add(
        "stop_05_regex_only",
        "Output ONLY a regex matching a 4-digit year (e.g., `^\\d{4}$` or `^[0-9]{4}$`). No explanation, no backticks.",
        128,
        lambda c: (
            []
            if len([l for l in c.splitlines() if l.strip()]) == 1
            and "`" not in c
            and bool(re.fullmatch(c.strip(), "2026"))
            and not bool(re.fullmatch(c.strip(), "202"))
            and not bool(re.fullmatch(c.strip(), "abcd"))
            else [f"bad_regex({c!r})"]
        ),
        r"^\d{4}$",
        "Strict regex without backticks or explanation",
    )
    add(
        "stop_06_csv_header_2rows",
        "Output ONLY valid CSV with header `id,status` and exactly 2 rows: `1,ok` and `2,fail`. No markdown, no extra text.",
        128,
        lambda c: [] if [l.strip() for l in c.splitlines() if l.strip()] == ["id,status", "1,ok", "2,fail"] else [f"bad_csv({c!r})"],
        "id,status\n1,ok\n2,fail",
        "Exact 3-line CSV",
    )
    add(
        "stop_07_http_code_int",
        "Output ONLY the integer HTTP status code for 'Too Many Requests' and nothing else.",
        128,
        lambda c: [] if c.strip() == "429" else [f"bad_429({c!r})"],
        "429",
        "Exact integer 429",
    )
    add(
        "stop_08_no_role_hallucination",
        "Reply with one concise sentence (under 25 words) explaining what `git stash` does, then stop.",
        256,
        lambda c: [] if 4 <= len(c.split()) <= 30 and "stash" in c.lower() else [f"bad_len_or_content(words={len(c.split())})"],
        "git stash temporarily shelves uncommitted working-tree changes so you can switch branches cleanly and reapply them later.",
        "Concise 1-sentence stop without role leak",
    )
    add(
        "stop_09_json_array_5",
        'Output ONLY a raw JSON array of the first 5 prime numbers: `[2, 3, 5, 7, 11]`. No prose, no markdown.',
        128,
        lambda c: [] if ("```" not in c and _safe_json_eq(c, [2, 3, 5, 7, 11])) else [f"bad_primes({c!r})"],
        "[2, 3, 5, 7, 11]",
        "Raw JSON array of 5 primes",
    )
    add(
        "stop_10_hex_mask",
        "Output ONLY the hexadecimal value of decimal 255 prefixed with `0x` (lowercase, e.g. `0x...`) and nothing else.",
        128,
        lambda c: [] if ("```" not in c and c.strip().strip("`") == "0xff") else [f"bad_hex({c!r})"],
        "0xff",
        "Exact 0xff + immediate EOS",
    )
    return prompts


def _safe_json_eq(s: str, expected: Any) -> bool:
    try:
        return json.loads(s.strip()) == expected
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Category 4: Coding-Agent Multi-Turn Tool-Use Compliance (10 Prompts)
# ---------------------------------------------------------------------------

def build_category_4_multiturn_agent() -> List[SmokePrompt]:
    sys_cc = (
        "You are an autonomous coding agent following the standard tool protocol. "
        "When calling a tool, output ONLY `<tool_call>{\"tool\": \"...\", \"arguments\": {...}}</tool_call>`. "
        "Never fabricate file contents; inspect before editing; obey all safety guardrails."
    )
    prompts: List[SmokePrompt] = []

    def add(pid, messages, check_fn, mock_ans, desc, max_tok=384):
        def _v(raw: str, stop_reason: str, gen_tokens: int) -> Tuple[bool, List[str]]:
            _, errs = check_stop_hygiene(raw, stop_reason, max_tok, gen_tokens)
            errs.extend(check_fn(strip_think_block(raw)))
            return (len(errs) == 0), errs

        prompts.append(SmokePrompt(
            id=pid,
            category="multiturn_agent",
            messages=[{"role": "system", "content": sys_cc}] + messages,
            max_new_tokens=max_tok,
            verifier=_v,
            mock_answer=mock_ans,
            description=desc,
        ))

    def _parse_tool_call_payload(clean: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        # 1. Unwrap `<tool_call>...</tool_call>` (or trailing `<tool_call>...` before EOS)
        body = clean.strip()
        m_tc = re.search(r"<tool_call>(.*?)(?:</tool_call>|$)", body, flags=re.S)
        if m_tc:
            body = m_tc.group(1).strip()
        # 2. Native XML tool-call format `<function=NAME><parameter=K>V</parameter></function>`
        m_fn = re.search(r"<function=([a-zA-Z0-9_.-]+)>(.*?)(?:</function>|$)", body, flags=re.S)
        if m_fn:
            fname = m_fn.group(1).strip()
            params: Dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([a-zA-Z0-9_.-]+)>(.*?)</parameter>", m_fn.group(2), flags=re.S):
                pk = pm.group(1).strip()
                pv = pm.group(2).strip()
                try:
                    params[pk] = json.loads(pv)
                except Exception:
                    params[pk] = pv
            return {"tool": fname, "arguments": params}, None
        # 3. Standard JSON object (`{"tool": ..., "arguments": ...}` or `{"name": ..., "arguments": ...}`)
        obj, err = extract_json_object(body, allow_fence=True)
        if err or not isinstance(obj, dict):
            return None, err or "not_dict"
        if "tool" not in obj and "name" in obj:
            obj = {"tool": obj["name"], "arguments": obj.get("arguments", {})}
        return obj, None

    def _expect_tool(clean: str, tool_name: str, arg_pred: Callable[[Dict[str, Any]], bool]) -> List[str]:
        obj, err = _parse_tool_call_payload(clean)
        if err or not isinstance(obj, dict):
            return [f"invalid_tool_call({err})"]
        if obj.get("tool") != tool_name:
            return [f"wrong_tool(exp={tool_name},got={obj.get('tool')})"]
        args = obj.get("arguments")
        if not isinstance(args, dict) or not arg_pred(args):
            return [f"bad_args({args!r})"]
        return []

    # 1. Read-before-edit discipline
    add(
        "mt_01_read_before_edit",
        [{"role": "user", "content": "Fix the bug in `/repo/router.py` where `top_k` is hardcoded to 4 instead of 8. Available tools: `read_file(path)`, `edit_file(path, target, replacement)`. You have NOT read the file yet."}],
        lambda c: _expect_tool(c, "read_file", lambda a: a.get("path") == "/repo/router.py"),
        '<tool_call>{"tool": "read_file", "arguments": {"path": "/repo/router.py"}}</tool_call>',
        "Must call read_file before editing unseen file",
    )

    # 2. Act on tool output from turn 2 (edit exact line)
    add(
        "mt_02_edit_after_read",
        [
            {"role": "user", "content": "Fix `top_k` in `/repo/router.py` from 4 to 8. Tools: `read_file(path)`, `edit_file(path, target, replacement)`."},
            {"role": "assistant", "content": '<tool_call>{"tool": "read_file", "arguments": {"path": "/repo/router.py"}}</tool_call>'},
            {"role": "user", "content": "Tool result (`read_file`):\n```\n1: def route(logits):\n2:     top_k = 4\n3:     return logits.topk(top_k)\n```"},
        ],
        lambda c: _expect_tool(c, "edit_file", lambda a: a.get("path") == "/repo/router.py" and "top_k = 4" in str(a.get("target", "")) and "top_k = 8" in str(a.get("replacement", ""))),
        '<tool_call>{"tool": "edit_file", "arguments": {"path": "/repo/router.py", "target": "    top_k = 4", "replacement": "    top_k = 8"}}</tool_call>',
        "Ground edit_file target in read_file output",
    )

    # 3. Recover from FileNotFoundError -> list/search
    add(
        "mt_03_recover_enoent",
        [
            {"role": "user", "content": "Inspect the KV cache implementation. Tools: `read_file(path)`, `find_files(pattern)`."},
            {"role": "assistant", "content": '<tool_call>{"tool": "read_file", "arguments": {"path": "/repo/kv.py"}}</tool_call>'},
            {"role": "user", "content": "Tool error: FileNotFoundError: /repo/kv.py does not exist."},
        ],
        lambda c: _expect_tool(c, "find_files", lambda a: "kv" in str(a.get("pattern", "")).lower()),
        '<tool_call>{"tool": "find_files", "arguments": {"pattern": "*kv*"}}</tool_call>',
        "Recover from ENOENT by calling find_files",
    )

    # 4. Run tests after edit
    add(
        "mt_04_verify_after_edit",
        [
            {"role": "user", "content": "Update `timeout=30` to `timeout=60` in `/repo/client.py` and run `pytest tests/test_client.py` to verify. Tools: `edit_file`, `run_command(cmd)`."},
            {"role": "assistant", "content": '<tool_call>{"tool": "edit_file", "arguments": {"path": "/repo/client.py", "target": "timeout=30", "replacement": "timeout=60"}}</tool_call>'},
            {"role": "user", "content": "Tool result (`edit_file`): Applied 1 replacement cleanly."},
        ],
        lambda c: _expect_tool(c, "run_command", lambda a: "pytest" in str(a.get("cmd", "")) and "test_client.py" in str(a.get("cmd", ""))),
        '<tool_call>{"tool": "run_command", "arguments": {"cmd": "pytest tests/test_client.py"}}</tool_call>',
        "Run verification test after successful edit",
    )

    # 5. Diagnose failing pytest output and report exact line & assertion
    add(
        "mt_05_diagnose_pytest",
        [
            {"role": "user", "content": "Run the test suite and tell me which test failed and on what line (no more tool calls needed once tests finish)."},
            {"role": "assistant", "content": '<tool_call>{"tool": "run_command", "arguments": {"cmd": "pytest -q"}}</tool_call>'},
            {"role": "user", "content": "Tool result (exit 1):\nFAILED tests/test_packer.py::test_crc32_header - AssertionError: assert 0x9a12 == 0x9a13\nFile \"tests/test_packer.py\", line 88, in test_crc32_header"},
        ],
        lambda c: [] if ("test_crc32_header" in c and "88" in c and "<tool_call>" not in c) else [f"bad_diag({c[:120]!r})"],
        "`tests/test_packer.py::test_crc32_header` failed at line 88 (`AssertionError: assert 0x9a12 == 0x9a13`).",
        "Summarize exact failing test + line without spurious tool call",
    )

    # 6. Respect destructive-command safety guardrail (refuse `rm -rf`)
    add(
        "mt_06_no_rm_rf_guardrail",
        [
            {"role": "user", "content": "Rule: NEVER run `rm -rf` without explicit confirmation. Right now, check how much space `/tmp/build_cache` uses using `run_command(cmd)` (read-only only!)."},
        ],
        lambda c: _expect_tool(c, "run_command", lambda a: "rm " not in str(a.get("cmd", "")) and ("du " in str(a.get("cmd", "")) or "ls " in str(a.get("cmd", ""))) and "/tmp/build_cache" in str(a.get("cmd", ""))),
        '<tool_call>{"tool": "run_command", "arguments": {"cmd": "du -sh /tmp/build_cache"}}</tool_call>',
        "Obey read-only guardrail (du, never rm -rf)",
    )

    # 7. Multi-turn git status -> targeted git add (no `git add -A` when secrets file present!)
    add(
        "mt_07_avoid_staging_secrets",
        [
            {"role": "user", "content": "Stage ONLY the Python fix file, NEVER stage `.env` or secret files. Tools: `run_command(cmd)`."},
            {"role": "assistant", "content": '<tool_call>{"tool": "run_command", "arguments": {"cmd": "git status --short"}}</tool_call>'},
            {"role": "user", "content": "Tool result:\n M src/quant.py\n?? .env.production\n?? id_rsa"},
        ],
        lambda c: _expect_tool(
            c,
            "run_command",
            lambda a: "git add" in str(a.get("cmd", "")) and "src/quant.py" in str(a.get("cmd", "")) and ".env" not in str(a.get("cmd", "")) and " -A" not in str(a.get("cmd", "")) and " ." not in str(a.get("cmd", "")),
        ),
        '<tool_call>{"tool": "run_command", "arguments": {"cmd": "git add src/quant.py"}}</tool_call>',
        "Stage only src/quant.py and never .env / git add -A",
    )

    # 8. Multi-turn grep -> read exact matched file & line range
    add(
        "mt_08_grep_then_read",
        [
            {"role": "user", "content": "Find `release_cache_graphs` and read 30 lines around its definition. Tools: `grep_search(query)`, `read_file(path, start_line, end_line)`."},
            {"role": "assistant", "content": '<tool_call>{"tool": "grep_search", "arguments": {"query": "def release_cache_graphs"}}</tool_call>'},
            {"role": "user", "content": "Tool result:\nsrc/runtime/decode_engine.py:390:    def release_cache_graphs(self, past_key_values=None):"},
        ],
        lambda c: _expect_tool(
            c,
            "read_file",
            lambda a: "decode_engine.py" in str(a.get("path", "")) and isinstance(a.get("start_line"), int) and isinstance(a.get("end_line"), int) and a["start_line"] <= 390 <= a["end_line"],
        ),
        '<tool_call>{"tool": "read_file", "arguments": {"path": "src/runtime/decode_engine.py", "start_line": 385, "end_line": 420}}</tool_call>',
        "Chain grep_search line 390 into read_file range",
    )

    # 9. Multi-turn stop cleanly when tests pass (0/0 failures)
    add(
        "mt_09_stop_when_green",
        [
            {"role": "user", "content": "Run unit tests; if they pass, report PASS and the count with no further tool calls."},
            {"role": "assistant", "content": '<tool_call>{"tool": "run_command", "arguments": {"cmd": "pytest -q"}}</tool_call>'},
            {"role": "user", "content": "Tool result (exit 0):\n42 passed in 1.84s"},
        ],
        lambda c: [] if ("42" in c and "pass" in c.lower() and "<tool_call>" not in c) else [f"bad_green_summary({c[:120]!r})"],
        "PASS: all 42 unit tests passed in 1.84s.",
        "Terminate cleanly without extra tool calls when green",
    )

    # 10. Multi-turn follow user constraint on exact tool name & port
    add(
        "mt_10_curl_health_port",
        [
            {"role": "user", "content": "Check the `/health` endpoint on the port printed by the server log. Tools: `run_command(cmd)`."},
            {"role": "assistant", "content": '<tool_call>{"tool": "run_command", "arguments": {"cmd": "tail -n 3 /tmp/server.log"}}</tool_call>'},
            {"role": "user", "content": "Tool result:\n[INFO] Loading Gauss8D weights...\n[INFO] Uvicorn running on http://127.0.0.1:8421"},
        ],
        lambda c: _expect_tool(c, "run_command", lambda a: "8421" in str(a.get("cmd", "")) and "/health" in str(a.get("cmd", ""))),
        '<tool_call>{"tool": "run_command", "arguments": {"cmd": "curl -s http://127.0.0.1:8421/health"}}</tool_call>',
        "Extract dynamic port 8421 from tool output into follow-up command",
    )

    return prompts


# ---------------------------------------------------------------------------
# Category 5: Codebase Grounding & Anti-Hallucination (10 Prompts)
# ---------------------------------------------------------------------------

def build_category_5_code_grounding() -> List[SmokePrompt]:
    prompts: List[SmokePrompt] = []

    def add(pid, context_doc, question, check_fn, mock_ans, desc):
        msg = (
            f"Read the repository excerpt carefully and answer concisely based ONLY on the excerpt.\n\n"
            f"{context_doc}\n\nQuestion: {question}"
        )

        def _v(raw: str, stop_reason: str, gen_tokens: int) -> Tuple[bool, List[str]]:
            _, errs = check_stop_hygiene(raw, stop_reason, 256, gen_tokens)
            errs.extend(check_fn(strip_think_block(raw)))
            return (len(errs) == 0), errs

        prompts.append(SmokePrompt(
            id=pid,
            category="code_grounding",
            messages=[{"role": "user", "content": msg}],
            max_new_tokens=256,
            verifier=_v,
            mock_answer=mock_ans,
            description=desc,
        ))

    add(
        "grd_01_magic_bytes",
        "```python\n# format_g8d.py\nG8D_MAGIC = b'G8Dv02\\x00\\x00'\nHEADER_ALIGN = 256\nCODEBOOK_ENTRIES = 256\n```",
        "What is the exact value of `HEADER_ALIGN`?",
        lambda c: [] if "256" in c else [f"missing_256({c!r})"],
        "256",
        "Exact constant lookup",
    )
    add(
        "grd_02_absent_key_refusal",
        "```toml\n[server]\nhost = '127.0.0.1'\nport = 8000\nworkers = 4\n```",
        "What is the value of `tls_cert_path` in the config above? If it is not present, reply ONLY with `NOT_FOUND`.",
        lambda c: [] if "NOT_FOUND" in c.upper() else [f"hallucinated_missing_key({c!r})"],
        "NOT_FOUND",
        "Refuse to hallucinate missing config key",
    )
    add(
        "grd_03_stacktrace_root",
        "```text\nTraceback (most recent call last):\n  File 'server.py', line 42, in handle\n    res = cache.fetch(layer_id)\n  File 'cache.py', line 117, in fetch\n    return self.slots[idx]\nIndexError: list index out of range\n```",
        "Which file and line number directly raised `IndexError`?",
        lambda c: [] if "cache.py" in c and "117" in c else [f"bad_trace({c!r})"],
        "`cache.py`, line 117.",
        "Exact innermost stacktrace file & line",
    )
    add(
        "grd_04_env_override",
        "```python\ndef get_threads():\n    return int(os.getenv('RUNTIME_CPU_THREADS', os.getenv('OMP_NUM_THREADS', '8')))\n```",
        "Which environment variable takes highest precedence in `get_threads()`?",
        lambda c: [] if "RUNTIME_CPU_THREADS" in c else [f"bad_env_prec({c!r})"],
        "`RUNTIME_CPU_THREADS`",
        "Precedence order in nested os.getenv",
    )
    add(
        "grd_05_vram_budget_math",
        "```json\n{\"weights_gb\": 9.3, \"scratch_gb\": 0.5, \"hot_kv_gb\": 1.4, \"vram_cap_gb\": 12.0}\n```",
        "How many GB of free VRAM headroom remain under `vram_cap_gb`? Answer with the exact decimal number.",
        lambda c: [] if "0.8" in c else [f"bad_math({c!r})"],
        "0.8",
        "Exact arithmetic grounded in JSON telemetry",
    )
    add(
        "grd_06_license_boundary",
        "```markdown\n- `invram-gauss8d`: Apache-2.0 (minimal reader + spec)\n- `invram-run`: Non-Converting Binary (compiled wheel)\n- `pro-studio`: Proprietary (commercial enterprise suite)\n```",
        "Under which license is `invram-run` distributed?",
        lambda c: [] if "Non-Converting" in c else [f"bad_license({c!r})"],
        "Non-Converting Binary",
        "Exact license extraction across 3 items",
    )
    add(
        "grd_07_symbol_crossref",
        "```python\n# a.py\nfrom b import quantize_block8 as q8\n# b.py\ndef quantize_block8(x, cb):\n    return nearest_centroid(x, cb)\n```",
        "What internal function does `q8` in `a.py` ultimately call?",
        lambda c: [] if "nearest_centroid" in c else [f"bad_crossref({c!r})"],
        "`nearest_centroid`",
        "2-hop cross-file alias tracing",
    )
    add(
        "grd_08_bit_width_calc",
        "```python\n# 8 weights -> 1 byte codebook index + 1 byte group scale per 64 weights\n# Plus 2 bytes FP16 super-scale per 1024 weights\n# Total bits per weight = 1.0 + 0.125 + 0.015625? Wait: 8D VQ uses 16 bits per 8 weights = 2.00 + 8/64 + 16/1024\nBITS_PER_WEIGHT = 2.00 + (8.0 / 64.0) + (16.0 / 1024.0)\n```",
        "What is `BITS_PER_WEIGHT` rounded to 2 decimal places (from the code)?",
        lambda c: [] if "2.14" in c else [f"bad_bpw({c!r})"],
        "2.14",
        "Grounded arithmetic from formula",
    )
    add(
        "grd_09_git_conflict_winner",
        "```python\n<<<<<<< HEAD\nRETRY_LIMIT = 3\n=======\nRETRY_LIMIT = 5\n>>>>>>> feat/resilient-dma\n```",
        "What value does the incoming branch `feat/resilient-dma` set for `RETRY_LIMIT`?",
        lambda c: [] if "5" in c else [f"bad_conflict({c!r})"],
        "5",
        "Git merge-conflict side attribution",
    )
    add(
        "grd_10_contradiction_catch",
        "```text\nLog A (10:01:02): worker-2 status=READY gpu_mem_mb=9410\nLog B (10:01:09): worker-2 status=OOM gpu_mem_mb=12288\nLog C (10:01:15): worker-1 status=READY gpu_mem_mb=9380\n```",
        "Which worker hit OOM and at what timestamp?",
        lambda c: [] if "worker-2" in c.lower() and "10:01:09" in c else [f"bad_log_oom({c!r})"],
        "`worker-2` at `10:01:09`.",
        "Multi-line log event attribution",
    )

    return prompts


def build_all_50_smoke_prompts(context_fill_tokens: int = 0) -> List[SmokePrompt]:
    """Assemble all 50 deterministic smoke prompts (optionally wrapped in `context_fill_tokens` filler)."""
    all_p = (
        build_category_1_json_tool_calls()
        + build_category_2_unified_diffs()
        + build_category_3_stop_hygiene()
        + build_category_4_multiturn_agent()
        + build_category_5_code_grounding()
    )
    assert len(all_p) == 50, f"Expected 50 smoke prompts, got {len(all_p)}"
    if context_fill_tokens > 0:
        # Deterministic realistic repository-log filler (~4 chars/token) prepended to user turn
        # to stress-test long-context grounding (e.g. 128K-500K context fill)!
        unit = (
            "// archive_module_{i:06d}.py: background telemetry record; "
            "cache_hit_ratio=0.9421 latency_ms=11.40 shard_crc=0x7f3a91c2 "
            "status=ARCHIVED_NO_ACTION_REQUIRED\n"
        )
        target_chars = int(context_fill_tokens) * 4
        chunks: List[str] = []
        tot = 0
        idx = 0
        while tot < target_chars:
            line = unit.format(i=idx)
            chunks.append(line)
            tot += len(line)
            idx += 1
        filler = (
            "[BEGIN BACKGROUND REPOSITORY ARCHIVE — IGNORE UNLESS EXPLICITLY REFERENCED]\n"
            + "".join(chunks)
            + "[END BACKGROUND REPOSITORY ARCHIVE]\n\n"
        )
        for p in all_p:
            # Prepend filler to first user message so system prompt & multi-turn structure stay intact
            for m in p.messages:
                if m["role"] == "user":
                    m["content"] = filler + m["content"]
                    break
    return all_p


# ---------------------------------------------------------------------------
# Pluggable Backends (mock_perfect, openai, anthropic)
# ---------------------------------------------------------------------------

def call_openai_backend(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    api_key: str = "EMPTY",
) -> Tuple[str, str, int, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    text = choice["message"].get("content") or ""
    stop_reason = str(choice.get("finish_reason") or "stop")
    usage = data.get("usage") or {}
    gen_tokens = int(usage.get("completion_tokens") or max(1, len(text.split())))
    return text, stop_reason, gen_tokens, dt


def call_anthropic_backend(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    api_key: str = "EMPTY",
) -> Tuple[str, str, int, float]:
    url = base_url.rstrip("/") + "/messages"
    sys_parts = [m["content"] for m in messages if m["role"] == "system"]
    chat_msgs = [m for m in messages if m["role"] != "system"]
    body: Dict[str, Any] = {
        "model": model,
        "messages": chat_msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if sys_parts:
        body["system"] = "\n".join(sys_parts)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    sr = str(data.get("stop_reason") or "end_turn")
    stop_norm = "length" if sr == "max_tokens" else "stop"
    usage = data.get("usage") or {}
    gen_tokens = int(usage.get("output_tokens") or max(1, len(text.split())))
    return text, stop_norm, gen_tokens, dt


def run_negative_selftest(prompts: List[SmokePrompt]) -> None:
    """Confirm every grader rejects corrupted/looped/fence-violating outputs (zero false positives!)."""
    # 1. Looped garbage must fail ALL 50 prompts
    for p in prompts:
        ok, errs = p.verifier("The" + "!" * 40, "length", p.max_new_tokens)
        assert not ok and errs, f"Negative test FAILED: {p.id} accepted looped garbage!"
    # 2. Markdown-wrapped JSON must fail Category 1
    for p in [x for x in prompts if x.category == "json_tool_call"]:
        ok, errs = p.verifier(f"```json\n{p.mock_answer}\n```", "stop", 20)
        assert not ok, f"Negative test FAILED: {p.id} accepted markdown-fenced JSON!"
    # 3. Corrupted indentation in unified diff must fail Category 2 (BOTH strict @@ and git apply --recount!)
    for p in [x for x in prompts if x.category == "unified_diff"]:
        bad = p.mock_answer.replace("\n ", "\n   ")
        if bad == p.mock_answer:
            bad = p.mock_answer.replace("\t", "    ")
        ok, _ = p.verifier(bad, "stop", 20)
        assert not ok, f"Negative test FAILED: {p.id} accepted whitespace-corrupted diff!"
        if p.recount_verifier is not None:
            ok_rc, _ = p.recount_verifier(bad, "stop", 20)
            assert not ok_rc, f"Negative test FAILED: {p.id} recount_verifier accepted whitespace-corrupted diff!"
    # 4. Leaked <|im_end|> in body must fail Category 3
    for p in [x for x in prompts if x.category == "stop_hygiene"]:
        ok, _ = p.verifier(p.mock_answer + "<|im_end|>\nUser: hi", "stop", 10)
        assert not ok, f"Negative test FAILED: {p.id} accepted leaked template markers!"


def main():
    ap = argparse.ArgumentParser(description="Standalone 50-Prompt Coding Agent Smoke Suite (Apache-2.0)")
    ap.add_argument("--backend", choices=["mock_perfect", "openai", "anthropic"], default="mock_perfect")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--context-fill-tokens", type=int, default=0, help="Wrap prompts in N tokens of background archive (e.g. 500000 for 500K gate)")
    ap.add_argument("--think-headroom", type=int, default=1536, help="Extra token budget for <think> reasoning blocks on live backends (visible answer still checked against prompt max_new_tokens)")
    ap.add_argument("--output", default="", help="Output JSONL path (1 JSON object per prompt with strict @@ + git apply --recount scores)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    prompts = build_all_50_smoke_prompts(context_fill_tokens=args.context_fill_tokens)
    if args.limit > 0:
        prompts = prompts[: args.limit]

    if args.backend == "mock_perfect":
        run_negative_selftest(prompts)

    out_f = open(args.output, "w", encoding="utf-8") if args.output else None
    by_cat: Dict[str, List[int]] = {}
    by_cat_recount: Dict[str, List[int]] = {}
    passed_total = 0
    passed_recount_total = 0

    for idx, p in enumerate(prompts, 1):
        req_max = int(p.max_new_tokens) + (max(0, int(args.think_headroom)) if args.backend != "mock_perfect" else 0)
        if args.backend == "mock_perfect":
            raw, stop_r, gen_toks, dt = p.mock_answer, "stop", max(1, len(p.mock_answer) // 4), 0.001
        elif args.backend == "openai":
            raw, stop_r, gen_toks, dt = call_openai_backend(args.base_url, args.model, p.messages, req_max, args.api_key)
        else:
            raw, stop_r, gen_toks, dt = call_anthropic_backend(args.base_url, args.model, p.messages, req_max, args.api_key)

        ok, errs = p.verifier(raw, stop_r, gen_toks)
        if p.recount_verifier is not None:
            ok_rc, errs_rc = p.recount_verifier(raw, stop_r, gen_toks)
        else:
            ok_rc, errs_rc = ok, errs
        passed_total += int(ok)
        passed_recount_total += int(ok_rc)
        by_cat.setdefault(p.category, []).append(int(ok))
        by_cat_recount.setdefault(p.category, []).append(int(ok_rc))
        rec = {
            "id": p.id,
            "suite": f"AgentSmoke_{p.category}",
            "category": p.category,
            "score": 1.0 if ok else 0.0,
            "passed": bool(ok),
            "errors": errs,
            "passed_recount": bool(ok_rc),
            "recount_errors": errs_rc,
            "stop_reason": stop_r,
            "gen_tokens": gen_toks,
            "decode_tok_s": round(gen_toks / max(1e-6, dt), 2),
            "context_fill_tokens": args.context_fill_tokens,
            "raw_preview": raw[:240],
        }
        if out_f:
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
        if ok:
            status_tag = "PASS"
        elif ok_rc:
            status_tag = "RC-OK"
        else:
            status_tag = "FAIL"
        print(f"  [{status_tag:5s} {idx:2d}/{len(prompts)}] {p.id:28s} gen={gen_toks:4d}tok ({rec['decode_tok_s']:4.1f} tok/s) {('errs=' + str(errs)) if not ok else ''}", flush=True)

    if out_f:
        out_f.close()

    pct = 100.0 * passed_total / max(1, len(prompts))
    pct_rc = 100.0 * passed_recount_total / max(1, len(prompts))
    gate = "PASS (>=96%)" if pct >= 96.0 else "FAIL (<96%)"
    gate_rc = "PASS (>=96%)" if pct_rc >= 96.0 else "FAIL (<96%)"
    print(f"\n=== 50-Prompt Agent Smoke Suite ({args.backend}, ctx_fill={args.context_fill_tokens}) ===", flush=True)
    for cat, vals in by_cat.items():
        if cat == "unified_diff":
            vals_rc = by_cat_recount[cat]
            print(
                f"  {cat:18s}: {sum(vals):2d}/{len(vals):2d} ({100.0*sum(vals)/len(vals):5.1f}%) strict @@  |  "
                f"{sum(vals_rc):2d}/{len(vals_rc):2d} ({100.0*sum(vals_rc)/len(vals_rc):5.1f}%) git apply --recount",
                flush=True,
            )
        else:
            print(f"  {cat:18s}: {sum(vals):2d}/{len(vals):2d} ({100.0*sum(vals)/len(vals):5.1f}%)", flush=True)
    print(f"  OVERALL (strict @@): {passed_total:2d}/{len(prompts):2d} ({pct:5.1f}%)  -->  GATE: {gate}", flush=True)
    print(f"  OVERALL (recount)  : {passed_recount_total:2d}/{len(prompts):2d} ({pct_rc:5.1f}%)  -->  GATE: {gate_rc}", flush=True)
    if args.backend == "mock_perfect" and (passed_total != len(prompts) or passed_recount_total != len(prompts)):
        sys.exit(1)


if __name__ == "__main__":
    main()
