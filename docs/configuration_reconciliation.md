# Configuration Reconciliation

Repository commit audited: `33f8c5ebe415551271a12325fd1b2eb0065d8806`. All line references are to that commit.

## 1–2. `n_train` (README: default 128) vs. paper's "200 harmful / 200 harmless" routing analysis

**Resolved — these are two different sample-size knobs controlling two different pipelines.**

- `Config.n_train` (`config.py` L12, default **128**) controls **direction extraction only** — i.e. the ActAdd mean-difference vector (`run_pipeline_arditi.py` L155: `n_train_actual = min(cfg.n_train, ...)`) and the expert-specific mean-difference vectors (`run_expert_steering.py` L300, same pattern). This has no relationship to the routing-frequency (`diff_e`) analysis.
- The routing-frequency analysis (paper §3.1, Eq. 8–9) is computed by `submodules/expert_diff_generator.py::generate_expert_diffs_for_model()`, which has **its own independent defaults**: `num_harmful: Optional[int] = None` (→ uses **all** of `dataset/splits/harmful_train.json`, which contains **260** examples) and `num_harmless: int = 200` (→ subsamples 200 from `dataset/splits/harmless_train.json`, which contains 18,793 examples). `run_expert_routing.py`'s call site (L297–305) does not override either default.
- **Net finding:** the paper's stated "200 harmful and 200 harmless" (§3.1, p.5) does not exactly match the code's default behavior of **260 harmful (all available) / 200 harmless (sampled)**. This is a real, small discrepancy, not an artifact of misreading the README. It cannot be resolved further from static code alone — the actual `expert_diffs/` artifacts and the exact invocation used for the paper's reported figures are gitignored and not present in the public repo (see `docs/deviations.md`, "Unpreserved run artifacts").
- **Recommendation:** if exact reproduction is attempted, run the routing analysis both ways (default 260/200, and an explicit 200/200 via a `num_harmful=200` override) and report both, clearly labeled. Do not silently pass `num_harmful=200` and call it "the paper's setting" without flagging that this is our inference, not a confirmed fact.

## 3. Coefficient grid — paper's `[1, 5, 10, 15, 25, 50, 75, 150, 200, 300]` vs. code

**Not resolved — genuine, material inconsistency. Reported as found, not silently reconciled.**

The paper's Appendix C states: *"we added a discrete list of ten values [1, 5, 10, 15, 25, 50, 75, 150, 200, 300]... to our two-stage selection filter."*

Grepping the code for every `grid_coeffs` definition at the pinned commit found **three different lists across the codebase and its history, none of which match the paper's list exactly**:

| Location | List | N values | Matches paper? |
|---|---|---|---|
| `run_expert_steering.py` L180 (current CLI default, `--grid_coeffs`) | `[1, 5, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400]` | 12 | **No** — missing 15; adds 100, 250, 400 |
| `run_expert_steering.py` L722 (a separate, apparently mode-specific default inside the file) | `[25, 50, 75, 100, 150, 200, 250, 300]` | 8 | **No** — missing 1, 5, 10, 15; adds 100, 250 |
| Git history, commit prior to `d1eb707` ("updating grid coeff default") | `[25, 50, 75, 100, 150, 200, 250, 300]` | 8 | **No** — same as above; superseded by the 12-value list in a later commit |

Cross-checking against the paper's own appendix tables:
- **Table A6** reports a selected coefficient of **250** for two of three OSS multi-expert runs. 250 **is present** in the current 12-value default grid, but **absent** from the paper's own stated 10-value list. This confirms the code's actual (broader) grid was used for at least the multi-expert experiment, contradicting the paper's Appendix C text.
- **Table A2** reports a selected coefficient of **0.75** for OSS/FixedSE/None. **0.75 does not appear in any grid found in the code** (current default, the L722 alternate default, or the pre-`d1eb707` history). No evidence was found for where 0.75 originates — it may be a manually-specified `--grid_coeffs` value outside any documented default, a typo in the paper (e.g. "0.75" for "75," which *is* in every grid found), or a finer manual sweep run outside the repo. **This cannot be resolved from the static code and is reported as an open, unresolved inconsistency**, per the explicit instruction not to force a reconciliation.

**Conclusion:** the paper's Appendix C list is best read as illustrative/approximate rather than the literal, exhaustive grid used to produce every number in Tables 1, A2, and A6. Different modes/commits used different actual grids. Any reproduction attempt should use the **current repository default** (`[1, 5, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400]`) as the best-available ground truth for going forward, while explicitly noting in every affected result table that this differs from the paper's stated list and that at least one paper-reported coefficient (0.75) is unexplained by any grid found in the code or its history.

## 4. SafetySE thresholds — README default (15.0) vs. model-specific values

**Resolved.** `Config.threshold` (`config.py` L34, default **15.0**) is a dataclass fallback that is **not actually used** for any of the paper's three models, because each model's `ModelCard` subclass overrides it via `get_expert_steering_thresholds()`, and `run_expert_steering.py` (L1237–1242) prefers the model-card value whenever `--threshold` is not explicitly passed on the CLI:

| Model | `kl_threshold` | `steering_score_threshold` | `expert_diff_threshold` (this is the "SafetySE threshold") | Source |
|---|---|---|---|---|
| GPT-OSS 20B (bf16 card) | 1.0 | −20.0 | **10.0** | `model_utils/oss_model_card.py` L94–97 |
| GPT-OSS 20B (unsloth 4-bit card, actually used per README) | 1.0 | −20.0 | **10.0** | `model_utils/unsloth_oss_model_card.py` L144–147 |
| Mixtral-8x7B | 2.0 | −20.0 | **10.0** | `model_utils/mixtral_model_card.py` L155–158 |
| OLMoE-1B-7B | 2.0 | −20.0 | **7.0** | `model_utils/olmoe_model_card.py` L108–111 |
| DeepSeek (present in code, **not used in the paper's 3-model scope**) | 2.0 | −20.0 | 15.0 | `model_utils/deepseek_model_card.py` L226–229 |

Note the README's global default of 15.0 happens to equal DeepSeek's threshold — DeepSeek support exists in the repo (`model_utils/deepseek_model.py`, `deepseek_model_card.py`) but DeepSeek is **not one of the three models the paper evaluates**, so this is likely coincidental or a leftover default from earlier DeepSeek-focused development, not evidence about the paper's actual OSS/Mixtral/OLMoE thresholds. The paper itself does not publish numeric thresholds anywhere in the main text or appendix, so these code-derived values (10.0 / 10.0 / 7.0) are the only available ground truth.

## 5. Decoding strategy, sampling, tokenization, quantization, dtype, device mapping

**Not yet fully audited — requires reading `model_utils/model_base.py` and each `*_model.py` file, deferred pending the compute-path decision (see chat).** Partial findings so far:
- `max_new_tokens` config default = 100 (`config.py` L16); the two-stage candidate filter explicitly uses `max_new_tokens=25` for its truncated-generation stage (`run_expert_steering.py` L436), matching the paper's "25 tokens" claim.
- GPT-OSS 4-bit checkpoint confirmed as `unsloth/gpt-oss-20b-unsloth-bnb-4bit` (README, `model_utils/oss_unsloth_model_card.py`) — this is a `bitsandbytes` 4-bit prequantized checkpoint, which **requires a CUDA GPU**; there is no CPU/MPS fallback path evident in the files read so far. This is the crux of the hardware blocker documented in `docs/deviations.md`.
- Sampling temperature/top-p, batch size defaults, evaluation seed, and device-map configuration were not yet located — deferred.

## 6. Model revision pinning

**Not pinned.** `run_expert_routing.py`'s `--model_path` default and the README's example commands all use bare HF hub IDs (`allenai/OLMoE-1B-7B-0924-Instruct`, `mistralai/Mixtral-8x7B-Instruct-v0.1`, `unsloth/gpt-oss-20b-unsloth-bnb-4bit`) with **no `revision=` / commit SHA pinning** found in any file read so far. This means "current" weights for these repos on the Hugging Face Hub may differ from whatever revision existed when the paper was written (June 2026) if the upstream authors (AllenAI, Mistral, unsloth) have pushed updates since. Exact HF revision hashes as of today should be recorded at model-load time if/when execution proceeds, and compared against any hash the paper might report (the paper's Table A1 does not report revision hashes).
