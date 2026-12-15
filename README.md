# `agent-smoke-50` — Coding Agent Smoke Suite & Mid-Run Spec-Change Stress Test

License: **Apache-2.0** | Runtime Dependencies: **None** (Python 3.9+ standard library only) | Website: **[invram.ai](https://invram.ai)**

A deterministic, zero-dependency benchmark repo with two standalone coding-agent gates:
1. **`run_smoke50.py` (`agent-smoke-50`):** 50 deterministic coding-agent prompts testing whether a quantized or local model survives real agent loops without breaking JSON schemas, corrupting unified-diff whitespace, looping on stop tokens, or hallucinating repository facts.
2. **`run_midrun_stress.py` (Mid-Run Spec-Change Coding Stress Test):** Multi-step long-context coding stress test (`32K` / `64K` / `128K`) that injects an early spec at 10% depth, a **breaking mid-run ADR override at 55%**, and an interacting late ticket at 85% — graded deterministically via live Python `exec()` against 7 behavioral assertions.

Works identically against **any OpenAI-compatible (`/v1/chat/completions`) or Anthropic-compatible (`/v1/messages`) endpoint**: `invram-run`, `llama-server`, `vLLM`, `SGLang`, `Ollama`, or hosted APIs.

---

## What This Suite Is (and Isn't) — Full Benchmark Context

`agent-smoke-50` is a **fast (~40 s) operational hygiene gate** designed to catch agent-breaking failure modes that perplexity alone misses. It is **not** a substitute for broad reasoning/coding benchmarks — on InVRAM Labs releases (e.g., [`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M)), we always pair it with full standard evaluations:
- **Reasoning & Science:** `GPQA-Diamond (198/198)` · `AIME-25 (30/30)`
- **Coding Execution:** `HumanEval / HumanEval+ (164/164, EvalPlus)` · `MBPP-Exec (60/60)` · `LiveCodeBench v6 (175/175)`
- **Long-Context Reasoning & Planning:** `LongBench-v2` · `BABILong-64K` · `run_midrun_stress.py` (`32K / 64K / 128K`)
- **Hardware & Memory Scaling:** Physical GPU 6-point `512`-token sustained decode curve (`8K → ~1M`) + verbatim `1M` needle recall

---

## Reference Scores (`Qwen4-35B-A3B`)

| Model / Build | `agent-smoke-50` Recount (`git apply --recount`) | `agent-smoke-50` Strict (`@@`) | Loop-Free | `run_midrun_stress.py` (`33K / 66K / 133K`) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B` (`BF16` Reference) | `47/50` (`94.0%`) | `46/50` (`92.0%`) | `50/50` | — |
| [`InVRAM v1.1.5 Full-Engram` (`11.98 GB` GPU + `0` VRAM Engram)](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M) | **`50/50` (`100.0%`)** | **`50/50` (`100.0%`)** | **`50/50`** (`0` loops) | — |
| [`InVRAM v1.1.5 Zero-Engram Flagship` (`11.97 GB`, 0 Engram)](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M) | **`48/50` (`96.0%`)** | `45/50` (`90.0%`) | **`50/50`** | — |
| `InVRAM v1.1` (`12.01 GB`, 0 Engram) | `47/50` (`94.0%`) | `44–45/50` (`88–90%`) | `50/50` (`56` med `<think>` tok) | **`20/21` (`95.2%`: `7/7`, `6/7`, `7/7`)** |
| `InVRAM v1.0` *(legacy `--revision v1.0`)* | `46/50` (`92.0%`) | `45/50` (`90.0%`) | `50/50` | — |

*(Raw JSON receipts live in [`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M/tree/main/receipts/v1.1`](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M/tree/main/receipts/v1.1).)*

---

## 5 Categories (`agent-smoke-50`, 50 Deterministic Prompts)

| Category | Prompts | What It Tests |
| :--- | ---: | :--- |
| `json_tool_call` | 10 | Raw JSON tool-call syntax (zero markdown fences), nested types, exact argument schemas |
| `unified_diff` | 10 | Patch whitespace fidelity, in-memory apply, AST validity — logs **both `strict @@` and `git apply --recount`** |
| `stop_hygiene` | 10 | Clean EOS termination, anti-loop detector, zero leaked chat-template markers (`<\|im_end\|>`, etc.) |
| `multiturn_agent` | 10 | Read-before-edit, ENOENT recovery, test-after-edit, secret-staging refusal, dynamic port extraction |
| `code_grounding` | 10 | Exact constant/stacktrace/conflict attribution, missing-key refusal, case-insensitive log grounding |

---

## 1-Command Usage

### Self-Test (No Server Needed)

```bash
python3 run_smoke50.py --backend mock_perfect
python3 run_midrun_stress.py --backend mock_perfect
```

### Run `agent-smoke-50` Against Any OpenAI-Compatible Endpoint (`invram-run`, `llama-server`, `vLLM`, etc.)

```bash
python3 run_smoke50.py \
  --backend openai \
  --base-url http://127.0.0.1:8088/v1 \
  --model local-model \
  --output smoke50_results.jsonl
```

### Run Against an Anthropic `/v1/messages` Endpoint

```bash
python3 run_smoke50.py \
  --backend anthropic \
  --base-url http://127.0.0.1:8088 \
  --model local-model \
  --output smoke50_anthropic.jsonl
```

### Run the Mid-Run Spec-Change Multi-Step Coding Stress Test (`32K / 64K / 128K`)

```bash
python3 run_midrun_stress.py \
  --backend openai \
  --base-url http://127.0.0.1:8088/v1 \
  --model local-model \
  --lengths 32768,65536,131072 \
  --output midrun_results.json
```

### Long-Context Stress Test (`agent-smoke-50` with Background Archive Fill)

```bash
python3 run_smoke50.py \
  --backend openai \
  --base-url http://127.0.0.1:8088/v1 \
  --model local-model \
  --context-fill-tokens 500000 \
  --output smoke50_500k.jsonl
```

### Optional Install

```bash
pip install .
agent-smoke-50 --backend openai --base-url http://127.0.0.1:8088/v1 --model local-model
```

---

## Help, CLI Flags & Troubleshooting

| Flag | Default | What It Does |
| :--- | :--- | :--- |
| `--backend` | `mock_perfect` | `openai` (`/v1/chat/completions`), `anthropic` (`/v1/messages`), or `mock_perfect` (offline self-test) |
| `--base-url` | `http://127.0.0.1:8088/v1` | Server URL (`invram-run`: `:8088/v1`, `llama-server`: `:8080/v1`, `vLLM`: `:8000/v1`; omit `/v1` for `--backend anthropic`) |
| `--think-headroom` | `0` (or set e.g. `1024`) | Extra output token headroom for `<think>...</think>` reasoning models so thinking blocks don't clip the visible JSON/diff answer |
| `--context-fill-tokens` | `0` | Prepends `N` tokens of synthetic archive context to test agent hygiene under long-context load |
| `--limit` | all (`50`) | Run only the first `N` prompts for quick sanity checks |
| `--output` | none | Write per-prompt JSONL receipts (`strict @@` + `git apply --recount` + timing) |

**Common Questions:**
- **Why do we log both `strict @@` and `git apply --recount`?** Models frequently produce 100% valid unified diffs whose hunk line-count header (`@@ -12,6 +12,7 @@`) is off by 1 line — `git apply --recount` applies those patches cleanly in real agent workflows. Reporting both prevents cherry-picking.
- **My reasoning model gets cut off inside `<think>`:** Pass `--think-headroom 1024` (or `2048`) on `run_smoke50.py`, or `--max-tokens 4096` on `run_midrun_stress.py`.
- **Connection refused / 404 on Anthropic backend:** For `--backend anthropic`, pass the root URL *without* `/v1` (e.g., `--base-url http://127.0.0.1:8088`); the client appends `/v1/messages` automatically.

## Output Format (`run_smoke50.py`)

Each line in `--output results.jsonl` records:
- `id`, `category`, `passed` (`strict @@`), `errors`, `passed_recount` (`git apply --recount`), `recount_errors`, `stop_reason`, `gen_tokens`, `decode_tok_s`, `context_fill_tokens`, and `raw_preview`.
