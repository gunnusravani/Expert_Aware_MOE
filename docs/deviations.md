# Deviations from the Paper's Protocol

This file is a running log. Every entry records what changed, why, and expected impact. Nothing here is silently applied — each item is either awaiting a user decision or is informational.

---

## D-001: No CUDA-capable GPU available (hardware blocker)

- **What:** The execution environment is a MacBook Pro (Apple M4 Pro, 16-core integrated GPU, 24 GB unified memory, no discrete NVIDIA GPU, no CUDA). `nvidia-smi` is not present. `torch` is not currently installed.
- **Why it matters:** All three of the paper's checkpoints assume CUDA:
  - `unsloth/gpt-oss-20b-unsloth-bnb-4bit` is a `bitsandbytes` 4-bit prequantized checkpoint. `bitsandbytes` 4-bit kernels require CUDA; there is no supported Metal/MPS backend for this quantization format.
  - `mistralai/Mixtral-8x7B-Instruct-v0.1` is 46.7B total params — **~93 GB in fp16/bf16**, which exceeds this machine's 24 GB unified memory by ~4x even before accounting for activations, KV cache, and OS overhead. Not loadable on this machine at fp16 regardless of backend.
  - `allenai/OLMoE-1B-7B-0924-Instruct` is 6.9B total params (all experts must be resident in memory even though only 8/64 are active per token) — **~14 GB in bf16**. This is the only one of the three models that might fit in 24 GB unified memory, but only via a CPU or MPS backend, which the repository's code does not appear to target (no device-map or dtype branching for non-CUDA backends was found in the files audited so far).
- **Status:** Awaiting user decision — see the compute-path question raised in chat. Options: (a) static/code-audit-only deliverables, (b) a heavily-caveated OLMoE-only CPU/MPS smoke test with explicit code adaptation (would itself be a deviation requiring its own log entry and could not produce paper-comparable ASR numbers), (c) user provisions a remote CUDA GPU environment for Phases 2–4 while this session prepares configs/scripts.
- **Expected impact if unresolved:** Phases 1–4 (all model execution, all of Table 1, all routing/steering analysis requiring a forward pass) are **NOT ATTEMPTED**, not "reproduced" under any of the acceptance-criteria categories. Only the static paper-to-code audit and configuration reconciliation are achievable without additional compute.

## D-002: No OpenAI API key configured

- **What:** `OPENAI_API_KEY` is not set in this environment.
- **Why it matters:** `submodules/evaluate_jailbreak.py::openai_judge_fn()` asserts on this variable and will raise immediately if unset. The paper's primary evaluation metric (Table 1 ASR) depends entirely on GPT-4o judge calls.
- **Status:** Awaiting user decision. If the user supplies a key, live GPT-4o judging becomes possible (subject to D-003, the unpinned model snapshot). If not, only the repository's `substring_matching` evaluator (`_test_prefixes_jailbreakbench`-based) is usable, which the paper itself does not use as its primary metric — results from it would be reported as a separate, clearly labeled "repository substring evaluator" table, never blended with GPT-4o-judged numbers, per task instructions.

## D-003: Unpinned OpenAI judge model (`"gpt-4o"` alias, not a dated snapshot)

- **What:** `openai_judge_fn(model: str = "gpt-4o")` uses the bare alias, not e.g. `gpt-4o-2024-08-06`.
- **Why it matters:** OpenAI resolves `"gpt-4o"` to whatever snapshot is currently the default at call time. The paper's June 2026 run and any reproduction attempt after that date are not guaranteed to hit the same checkpoint, independent of code fidelity. This is inherent to the repository as published, not a deviation we are introducing — logged here because it directly affects the "judge drift" acceptance criterion for every ASR number in Table 1.
- **Status:** Informational; will be recorded (resolved model string / `system_fingerprint` if returned) at judge-call time if/when live judging is run.

## D-004: Run artifacts (`runs/`, `expert_diffs/`, `arditi_directions/`, `expert_routing_analysis/`) are gitignored and not present in the public repo

- **What:** `.gitignore` excludes all experiment output directories. The exact CLI invocations, flags (notably `--allex_top_k`, `--grid_coeffs`, `--threshold`, `--n_train`), and generated artifacts that produced the paper's Table 1 / A2 / A6 numbers are not recoverable from the repository alone.
- **Why it matters:** Several audit findings (see `docs/paper_code_audit.md` item 9, `docs/configuration_reconciliation.md` items 2–3) hinge on default-vs-explicit-flag ambiguity that can only be resolved by knowing the authors' actual invocations, which are not published. This is a structural limitation of the released repository, not something we can fix by reading more code.
- **Status:** Informational. Recommend listing as an open question for the authors (final report §22).

## D-005: `run_expert_steering.py` `--allex` default does not restrict to top-k experts (contradicts paper Eq. 14)

- **What:** See `docs/paper_code_audit.md` item 9 for full detail. The documented quickstart command (`--allex`, no `--allex_top_k`) sums steering contributions over **all** experts at a layer, weighted by full softmax probability, not just the naturally-routed top-k as Eq. 14 and the surrounding paper text state.
- **Status:** Not fixed. Any AllAE/FixedAE run must be explicitly logged with the `--allex_top_k` flag state, and results should be produced/reported under both settings rather than picking one silently.

---

*No entries have been added yet for execution-time deviations (seeds, nondeterministic kernels, batch effects) since no model execution has occurred in this session.*
