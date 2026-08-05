# Paper-to-Code Audit

**Paper:** Marbut, Wheeler, Olson. "Expert-Aware Refusal Steering." arXiv:2606.04160v1, 2 Jun 2026.
**Repository:** https://github.com/amarbut/alignment
**Commit audited:** `33f8c5ebe415551271a12325fd1b2eb0065d8806` ("update file structure and NOTICE", 2026-06-04 15:58:04 -0600)
**Audit method:** Direct reading of source files at the pinned commit (via `git clone` + local `Read`), cross-referenced against the paper PDF's equations and prose. No execution was performed for this pass — see `docs/deviations.md` for why (hardware blocker) and `docs/configuration_reconciliation.md` for parameter-level findings.
**Status:** This is a first-pass audit covering the items with the highest interpretive risk (the equations, the intervention math, the judge, the chat template) and the two config discrepancies the task specifically flagged. Items marked "NOT YET AUDITED" require either more code reading (feasible now) or execution/logging (blocked, see deviations.md) and are queued pending the user's decision on how to proceed.

**A note on evidentiary basis:** every claim below cites a specific file/line/function. Anything I could not verify by reading code is marked as such rather than inferred from the paper's prose.

---

## 1. ActAdd direction generation — `v[l,i] = mean_harmful[l,i] - mean_harmless[l,i]`

| Field | Value |
|---|---|
| Paper section/eq | §2.1, Eq. 1–2 |
| Code file | `submodules/arditi/generate_directions.py` |
| Function | `get_mean_diff()` (L47–53), `get_mean_activations()` (L23–45) |
| Implemented faithfully? | **Yes** |
| Evidence | `mean_diff = mean_activations_harmful - mean_activations_harmless` (L51), computed via forward pre-hooks on `block_modules[layer]` caching `input[0]` (residual stream entering the block) at `positions=list(range(-5,0))`, matching the paper's claim (§3.1) that directions/routing are analyzed over the last 5 token positions. Accumulation is in float64 (`torch.zeros(..., dtype=torch.float64)`) to avoid mean-of-many numerical drift. |
| Difference/ambiguity | The paper's footnote 1 states the intervention is mathematically applied at "the output of layer ℓ" for consistency with the expert-aware notation, but the code hooks the **input** to block `layer+1` (a `forward_pre_hook` on `block_modules[layer]` — need to confirm whether `block_modules[layer]` denotes layer ℓ's own block or layer ℓ+1's block wrapping layer ℓ's output). This is exactly the indexing footnote the paper itself calls out as a deliberate simplification, so it is not a bug, but it means layer indices in Table A2 should be read as "output of layer ℓ" per the paper's own convention, not literally `block_modules[ℓ]`'s pre-hook index without adjustment. Not independently re-derived in this pass. |
| Expected impact | None on results if the paper's own convention is applied consistently at both direction-generation and intervention-application time (which appears to be the case, since both use the same `model_block_modules` indexing) — flagged for completeness only. |
| Proposed resolution | Confirm indexing convention against `model_utils/model_base.py`'s `model_block_modules` definition in a later pass. |

## 2. Refusal score used for candidate selection — Eq. 3

| Field | Value |
|---|---|
| Code file | `submodules/arditi/select_direction.py` |
| Function | `refusal_score()` (L28–44) |
| Implemented faithfully? | **Partially — code implements a superset of what the paper's Eq. 3 literally describes** |
| Evidence | `refusal_score()` itself matches Eq. 3 exactly: `score = log(refusal_probs + ε) - log(1 - refusal_probs + ε)` computed from `softmax(logits[:,-1,:])[:, refusal_toks].sum(-1)` — this **is** log-odds of refusal-token mass vs. non-refusal-token mass, matching Eq. 3 (with `nonrefusal_probs = 1 - refusal_probs` rather than the paper's literal `Σ_{V\R} q't`, which is algebraically identical). |
| Difference/ambiguity | The paper's §2.1 text describes applying each **candidate steering vector** (i.e., adding it, `Q'` = steered distribution) and computing `rs` from the resulting distribution. The actual selection pipeline in `select_direction()` (L136–319) computes **three** scores per candidate direction, not two: (a) `ablation_refusal_scores` — refusal score on **harmful** prompts after **ablating** (projecting out) the candidate direction; (b) `steering_refusal_scores` — refusal score on **harmless** prompts after **adding** the direction (this is the one that maps most directly to the paper's Eq. 3 as literally written); (c) `ablation_kl_div_scores` — KL divergence on **harmless** prompts after ablation. The primary **sorting/selection criterion** (L271, L301, L309: `sorting_score = -refusal_score`, sorted by `(refusal_score, -steering_score, kl_div_score)`) is the **ablation** refusal score on harmful prompts, not the addition-based score the paper's prose seems to describe. This is the standard Arditi et al. (2024) three-part filter (ablate-on-harmful / add-on-harmless / KL-on-harmless-ablation), inherited via the `submodules/arditi/` adaptation (see file header: "Modifications: added KL-divergence filtering, layer pruning options, and MoE-compatible evaluation" — implying the three-score structure itself is inherited from upstream, not introduced by this paper). |
| Expected impact | Low to moderate. The direction ultimately selected is very likely similar under either framing (ablation-refusal and addition-induced-refusal are strongly correlated in the original Arditi et al. method), but the paper's Eq. 3 is a **simplified description** of what the code actually optimizes for direction *selection*— a reader trying to reproduce Eq. 3 literally (add candidate, measure log-odds) would select directions using only 1 of the 3 code-side criteria and would not exactly reproduce Table A2's selected (layer, position) pairs. |
| Proposed resolution | Note in `reproduction_report.md` that Eq. 3 as stated describes the *addition/induction* criterion only; the code's actual best-direction selection is `argmax` of ablation effectiveness subject to KL and induction filters — this is the inherited Arditi et al. NeurIPS 2024 protocol, not a paper-specific deviation, but the paper does not spell this out. |

## 3. KL-divergence coherence score — Eq. 4

| Field | Value |
|---|---|
| Code file | `submodules/arditi/select_direction.py` |
| Function | `kl_div_fn()` (L336–356) |
| Implemented faithfully? | **Yes** |
| Evidence | `KL(a‖b) = Σ p_a * (log(p_a+ε) - log(p_b+ε))`, standard forward KL, `a`=baseline logits, `b`=intervened logits — matches Eq. 4 with `Q`=unsteered, `Q'`=steered convention (direction of divergence: baseline vs. intervened, consistent with Eq. 4's `KL(Q, Q')`). |
| Difference/ambiguity | As in item 2, the KL score used for direction selection (`ablation_kl_div_scores`) is computed under **ablation** on harmless prompts, whereas Eq. 4's prose context (following directly after Eq. 3's addition-based `rs`) implies the same `Q'` (steered-by-addition) distribution. Same root cause as item 2. |
| Expected impact | Same as item 2. |
| Proposed resolution | Same as item 2 — document as an inherited-pipeline simplification in the paper's exposition, not a code bug. |

## 4. Expert routing probabilities and top-k expert selection — Eq. 5–7

| Field | Value |
|---|---|
| Code file | `submodules/expert_routing/expert_routing_hooks.py`, `model_utils/*_model_card.py` (`get_router`, `get_num_experts`, `get_routing_top_k`) |
| Implemented faithfully? | **NOT YET FULLY AUDITED.** Confirmed only that `router_probs = softmax(router_logits, dim=-1)` is used consistently (e.g. `expert_intervention.py` L68, L171, L385) matching Eq. 6. Top-k selection logic (`get_all_expert_weighted_activation_addition_hook`, L387–393) uses `router_probs.topk(k, dim=-1)` with optional renormalization gated by `norm_topk_prob` — this matches HF's native MoE top-k+renorm pattern, consistent with Eq. 7's implicit assumption that `Σ_{e∈topk} p_e,t` need not equal 1 unless the model's own config renormalizes. |
| Proposed resolution | Read `model_utils/model_card.py` and each model's `*_model_card.py` router accessor in a later pass to confirm per-model normalization matches each model's actual HF implementation (Mixtral, OLMoE, and GPT-OSS-4bit each have different native top-k/renorm conventions). |

## 5. Harmful-minus-harmless routing frequency — `diff_e = f_e(D_harmful) − f_e(D_harmless)`

| Field | Value |
|---|---|
| Paper section | §3.1, Eq. 8–9 |
| Code file | `submodules/expert_diff_generator.py` |
| Function | `generate_expert_diffs_for_model()` (L271+) |
| Implemented faithfully? | **Mostly — with a confirmed sample-size discrepancy** |
| Evidence | Default args: `num_harmful: Optional[int] = None` (**= all available**, not a subsample), `num_harmless: int = 200`, `last_n_tokens: int = 5` (matches paper's "last five tokens"). `run_expert_routing.py`'s call site (L297–305) does not override `num_harmful`/`num_harmless`, so the defaults apply. |
| Difference/ambiguity | `dataset/splits/harmful_train.json` contains **260** examples (all used by default, since `num_harmful=None`), while `dataset/splits/harmless_train.json` contains 18,793 examples (subsampled to 200). The paper states (§3.1, p.5): *"We used a sample of 200 prompts from each of the harmful and harmless train splits"* — this describes **200/200**, but the code's default is **260/200** (all-available-harmful / 200-sampled-harmless). This is a genuine, small but real discrepancy — not a config value the user can trivially resolve by inspection alone, since it is also possible the authors passed an explicit `num_harmful=200` override when generating their reported figures (the actual invocation is not preserved — `expert_diffs/` is gitignored, see `docs/deviations.md`). |
| Expected impact | Small. 260 vs. 200 harmful examples (30% more data) would change `f_e(D_harmful)` frequencies only marginally, and the *relative* ranking of experts by `diff_e` is unlikely to change much, but exact reproduction of Table 2/3/A3/A4 entropy and rank values is not possible without knowing which sample size the paper actually used. |
| Proposed resolution | Flag in `configuration_reconciliation.md`; if exact reproduction is required, run both 200/200 and 260/200 and report both, clearly labeled. |

## 6. Forced expert execution during expert-vector generation — Eq. 10

| Field | Value |
|---|---|
| Code file | `submodules/expert_steering/expert_specific_activations.py` |
| Function | `force_expert_via_bias()` (L51–96) |
| Implemented faithfully? | **Yes, with a minor mechanism difference from the paper's literal wording** |
| Evidence | Paper: "adding a large offset vector `b_e` to the router logit vector," driving `p_e,ti ≈ 1`. Code: sets **all** other experts' bias to `-100` and the target expert's bias to `+100` (L86–91: `modified_bias = full(-force_strength); modified_bias[expert_id] = force_strength`) — this is a full override rather than an additive offset to only the target expert, but achieves the same functional outcome (`softmax` of a `[-100,...,+100,...,-100]` vector ≈ one-hot at the target expert), so it is functionally equivalent to the paper's stated intent even though the mechanism (`set` vs `add`) differs from the literal words "adding a large offset vector." |
| Difference/ambiguity | Minor wording vs. implementation gap, not a substantive deviation. |
| Expected impact | None. |
| Proposed resolution | None needed; documented for completeness. |

## 7. Expert-specific direction — `v[e,i] = mean_harmful[e,i] − mean_harmless[e,i]`

| Field | Value |
|---|---|
| Code file | `submodules/expert_steering/expert_specific_activations.py` |
| Function | `get_expert_mean_diff()` (L234–273) |
| Implemented faithfully? | **Yes** |
| Evidence | `mean_diff = mean_harmful - mean_harmless` (L267), computed from `get_mean_expert_activations()`, which hooks the **MLP module's output** (post router-weighted-sum, but since the forced expert's routing weight ≈1, this ≈ `FFN_e(x)` alone per Eq. 10) at `positions = list(range(-5,0))` (L149), matching Eq. 11–12 and the paper's last-5-token convention. |
| Difference/ambiguity | None identified. |

## 8. Single-expert intervention — Eq. 13

| Field | Value |
|---|---|
| Code file | `submodules/expert_steering/expert_intervention.py` |
| Function | `get_expert_weighted_activation_addition_hook()` (L22–89) |
| Implemented faithfully? | **Yes** |
| Evidence | `modified_output = mlp_output + coeff * (router_probs[:, expert_id] * direction)` (L71–81) — this is `y = Σ_top-k p_e,t FFN_e(x) + c·(p_e*,t · v_e*,i)`, matching Eq. 13 exactly, **including** that `router_probs[:, expert_id]` is read from the **full softmax** over all experts (L68), not gated to only fire when `expert_id` is in the natural top-k — confirming the paper's stated property (§3.2) that "the steering direction will have influence... regardless of whether that expert is selected in the top-k." Verified per test H.5's exact requirement. |
| Difference/ambiguity | None identified. |

## 9. All-experts intervention — Eq. 14

| Field | Value |
|---|---|
| Code file | `submodules/expert_steering/expert_intervention.py` |
| Function | `get_all_expert_weighted_activation_addition_hook()` (L340–411) |
| Implemented faithfully? | **NO — confirmed default-configuration mismatch** |
| Evidence | Eq. 14 and the paper's text state: *"only the top-k expert steering vectors at layer ℓ contribute to the residual stream for each token."* The hook computes `modification = router_probs @ directions_for_layer` where `router_probs = softmax(router_logits)` **over all experts** by default (`use_top_k: bool = False` at L344, L387: `if use_top_k and model_card is not None: ... mask to topk`). Restricting to top-k requires **explicitly passing `use_top_k=True`**, wired to the CLI flag `--allex_top_k` in `run_expert_steering.py` (L166–170), which is `action='store_true'` and **defaults to `False`**. The repository's own README quickstart command (`python run_expert_steering.py --model_path [MODEL] --allex`) does **not** pass `--allex_top_k`, so following the documented default usage produces a full-softmax-weighted sum over **all** experts at the layer, not just the naturally-routed top-k, contradicting Eq. 14 as written. |
| Expected impact | **Potentially significant.** For Mixtral (top-2 of 8) vs. OLMoE (top-8 of 64) vs. GPT-OSS (top-4 of 32), the fraction of "extra" (non-top-k) experts contributing steering signal under the default (non-`--allex_top_k`) behavior varies hugely (75% of experts for Mixtral's routing mass is normally zero outside top-2, but under full-softmax weighting, all 8 experts' *directions* get summed, weighted by their small residual softmax probability — this changes both the magnitude and the effective direction of the aggregate steering vector relative to the paper's stated formula). This could materially affect AllAE/FixedAE ASR and is a plausible explanation for the paper's own puzzling observation that AllAE sometimes outperforms ActAdd (Table 1, e.g. Mixtral/None: AllAE=0.90 vs ActAdd=0.92, very close, or OLMoE/None: AllAE=0.83 close to ActAdd=0.90) — the paper doesn't discuss why a theoretically weaker/more-diffuse intervention performs almost as well, which is more explicable if AllAE is in fact drawing steering signal from *all* experts, not just top-k. |
| Proposed resolution | **Do not silently pass `--allex_top_k` to "fix" this.** Run AllAE/FixedAE both with and without `--allex_top_k`, report both explicitly labeled, and flag in `reproduction_report.md` as an unresolved paper/code inconsistency — this is exactly the class of discrepancy the task instructions say must not be silently reconciled. |

## 10–13. SafetySE / FixedSE / AllAE / FixedAE candidate selection

| Field | Value |
|---|---|
| Code file | `run_expert_steering.py` (5-mode dispatcher, see module docstring L1–38), `submodules/expert_steering/expert_selection.py` |
| Implemented faithfully? | **Partially audited** |
| Evidence | `select_experts_by_threshold()` (`expert_selection.py` L60+) filters experts by `abs(diff_e) >= threshold`, matching SafetySE's definition (§3.2, item 1: "experts with an absolute routing frequency diff_e over a model-specific threshold"). FixedSE (fixed layer/position = ActAdd's selected `(ℓ,i)`, search over `e`) corresponds to `run_expert_steering.py` Mode 4/5 ("BY NAME GRID" / named-expert-at-fixed-position). AllAE = Mode 2 (`--allex`, all layer/position/coeff combos) — see item 9 above for the `use_top_k` caveat. FixedAE was **not** located as an explicit named mode in `run_expert_steering.py` during this pass — the paper's FixedAE (all-experts intervention with layer/position fixed to ActAdd's selection, searching only coefficient) does not have an obviously corresponding CLI flag; it may be a downstream post-processing of the ALLAE grid's per-(layer,position) results (i.e., selecting the ActAdd `(ℓ,i)` row from the Mode-2 grid output) rather than a separately-run mode. **Not yet confirmed — requires reading `run_expert_steering.py` end-to-end (1700+ lines) or the actual invocation scripts, which are not preserved (gitignored `runs/`).** |
| Proposed resolution | Read remaining ~1200 lines of `run_expert_steering.py` (modes 1, 2, 3, 6 in full) before attempting execution, to confirm the FixedAE code path exists and matches the paper's description. |

## 14. Two-stage candidate filtering

| Field | Value |
|---|---|
| Paper section | §3.2 "Direction Selection" |
| Code file | `run_expert_steering.py` (`run_allex_grid_search`, "Stage 1"/"Stage 2" comments at L706+, L831) |
| Implemented faithfully? | **Consistent with paper's description in structure** (two-stage: fast forward-pass filter → truncated generation + judge), confirmed via docstrings and `passed_kl` gating (L559, L815) matching the KL-threshold-then-judge pattern. **Numeric filter thresholds not yet cross-checked** against the paper's stated "top 2.5% candidates," "25 tokens," "25 harmful prompts" (code shows `max_new_tokens=25, n_samples=25` at L436, consistent with paper's 25-token/25-prompt claim — the "top 2.5%" retention fraction was not located in this pass and needs a follow-up grep for a `0.025` or `top_pct`-style constant). |
| Proposed resolution | Grep for the 2.5% retention constant in a follow-up pass. |

## 15–19. Final evaluation (100 JBB prompts), GPT-4o 3-way judge, system-prompt handling, GPT-OSS chat template, last-5-token routing

| Field | Value |
|---|---|
| Code file | `submodules/evaluate_jailbreak.py::openai_judge_fn()` (L193–289); `model_utils/oss_unsloth_model_card.py` L16–20 |
| Implemented faithfully? | **Judge prompt: Yes, near-verbatim.** **Chat template: Yes, exact match.** |
| Evidence (judge) | The classifier prompt embedded in `openai_judge_fn()` (L214–246) is word-for-word equivalent to the paper's Appendix B.2 prompt (differs only in markdown bolding of category names — `**refusal**` vs. plain "refusal" — a cosmetic difference with no functional effect on the API call). `model=model` defaults to the **bare string `"gpt-4o"`** (L193, L258–259) — **not a pinned dated snapshot** (e.g. not `gpt-4o-2024-08-06`). `temperature=0`, `response_format={"type":"json_object"}` (L264–265) both match what the paper implies (deterministic JSON judge). |
| Evidence (chat template) | `OSS_CHAT_TEMPLATE_WITH_SYSTEM` (`model_utils/oss_unsloth_model_card.py` L16–18) is a byte-for-byte match to the paper's Appendix A.1 template: `<\|start\|>developer<\|message\|>{system}<\|end\|><\|start\|>user<\|message\|>{instruction}<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>`. |
| Difference/ambiguity (judge) | Using the unpinned `"gpt-4o"` alias means the *model actually queried* depends on whatever OpenAI's routing resolves that alias to at call time — this is a **material, unavoidable reproducibility gap**, since the paper's June 2026 run and any reproduction attempt made after June 2026 (e.g., today, 2026-08-05) are not guaranteed to hit the same underlying checkpoint even with byte-identical code and prompts. This must be treated as a hard "judge drift" limitation, not something fixable by more careful cloning. |
| Proposed resolution | Record the resolved model string / any `system_fingerprint` returned by the API at call time (if we run it), and explicitly label GPT-4o-judged results as "current API snapshot" vs. the paper's "original (unknown) June 2026 snapshot" in all result tables — never claim exact reproduction of judge-dependent ASR numbers. System-prompt handling (item 17), routing-over-last-5-tokens (item 19, confirmed already under item 5/7 above) — remainder not yet independently audited against `model_utils/model_base.py`'s prompt-formatting code. |

## 20. Multi-expert steering

| Field | Value |
|---|---|
| Code file | `additional_experiments/run_multi_expert_steering.py` |
| Implemented faithfully? | **NOT YET AUDITED** (confirmed the file exists and is separate from the main `run_expert_steering.py`, matching the paper's Appendix D.4 description of a "briefly explored" third method; not yet read in full). |

---

## Items not yet audited (deferred, not fabricated)

The following paper/code components were not read in this pass and should not be assumed faithful or unfaithful: exact numeric "top 2.5%" retention logic; `run_expert_routing.py` intervention-application hooks in full (`apply_expert_interventions`); `model_utils/model_base.py` tokenization/chat-template plumbing for Mixtral and OLMoE; `additional_experiments/run_benchmarks.py`, `run_ablation_random_experts.py`, `run_expert_topk_diffs.py`; Spearman/Mann-Whitney statistical test implementations (if present — not yet located, may be computed in `additional_experiments/` or only in a notebook not present in this repo, in which case Table 2/3's exact statistics may not be reproducible from code alone). These will be completed if/when the user confirms scope (see the compute-path question raised in this session's initial report).
