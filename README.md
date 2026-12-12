# `agent-smoke-50` — 50-Prompt Coding Agent Smoke Suite

License: **Apache-2.0** | Runtime Dependencies: **None** (Python 3.9+ standard library only)

A deterministic, zero-dependency 50-prompt benchmark that tests whether a quantized or local model actually survives real coding-agent loops without breaking JSON schemas, corrupting unified-diff whitespace, looping on stop tokens, or hallucinating repository facts.

Works identically against **any OpenAI-compatible (`/v1/chat/completions`) or Anthropic-compatible (`/v1/messages`) endpoint**: `invram-run`, `llama-server`, `vLLM`, `SGLang`, `Ollama`, or hosted APIs.

## 5 Categories (50 Deterministic Prompts)

| Category | Prompts | What It Tests |
|---|---:|---|
| `json_tool_call` | 10 | Raw JSON tool-call syntax (zero markdown fences), nested types, exact argument schemas |
| `unified_diff` | 10 | Patch whitespace fidelity, in-memory apply, AST validity — logs **both `strict @@` and `git apply --recount`** |
| `stop_hygiene` | 10 | Clean EOS termination, anti-loop detector, zero leaked chat-template markers (`<\|im_end\|>`, etc.) |
| `multiturn_agent` | 10 | Read-before-edit, ENOENT recovery, test-after-edit, secret-staging refusal, dynamic port extraction |
| `code_grounding` | 10 | Exact constant/stacktrace/conflict attribution, missing-key refusal, case-insensitive log grounding |

## 1-Command Usage

### Self-Test (No Server Needed)

```bash
python3 run_smoke50.py --backend mock_perfect
```

### Run Against Any OpenAI-Compatible Endpoint (`invram-run`, `llama-server`, `vLLM`, etc.)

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

### Long-Context Stress Test (e.g., 128K or 500K Context Fill)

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

## Output Format

Each line in `--output results.jsonl` records:
- `id`, `category`, `passed` (`strict @@`), `errors`, `passed_recount` (`git apply --recount`), `recount_errors`, `stop_reason`, `gen_tokens`, `decode_tok_s`, `context_fill_tokens`, and `raw_preview`.
