# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Standalone 50-Prompt Coding Agent Smoke Suite (Apache-2.0, zero external dependencies)."""
from agent_smoke_50.suite import (
    SmokePrompt,
    apply_unified_diff_strict,
    build_all_50_smoke_prompts,
    call_anthropic_backend,
    call_openai_backend,
    check_stop_hygiene,
    main,
    run_negative_selftest,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "SmokePrompt",
    "apply_unified_diff_strict",
    "build_all_50_smoke_prompts",
    "call_openai_backend",
    "call_anthropic_backend",
    "check_stop_hygiene",
    "run_negative_selftest",
    "main",
]
