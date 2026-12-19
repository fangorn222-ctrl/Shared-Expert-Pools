# A first experiment for Shared Expert Pools

[Project overview](README.md) · [Paper, sections 16–17](paper/Shared_Expert_Pools_v3.0.md#section-16) · [Related work](RELATED_WORK.md)

**Question.** Does placing a private FFN before routing reduce the quality penalty of sharing across depth while keeping the experts useful?

This is a proposed experiment. The [arithmetic script](tools/sep133b_audit.py) checks the full-size reference design. Training code, checkpoints and measured results have yet to be produced.

## 1. Start below reference scale

Use residual width 1,024 with eight query heads and two KV heads of width 128. Start with two dense layers, then repeat six MoE layers and one dense layer twice. Set the full FFN width to 3,840, the private width to 1,792 and expert width to 256. With top-8, the active FFN widths add to 3,840. Reserve top-16 for a separate higher-budget comparison.

| Pilot configuration | Experts available to one layer | Distinct experts per three layers | Question |
| --- | ---: | ---: | --- |
| Private, full breadth | 96 | 288 | What does sharing cost at fixed candidate breadth? |
| Shared, R = 3 | 96 | 96 | Can layers use a common bank effectively? |
| Private, equal storage | 32 | 96 | Is sharing preferable to smaller private pools? |
| Shared checkpoint, D mode | 0 routed | 96 stored | How much do experts still contribute? |

Keep private preprocessing in the first three models. Count or pad router differences. Evaluate D and E on the same shared checkpoint. At reference scale the corresponding pool sizes are 384 and 128.

## 2. Define success before training

Use held-out negative log-likelihood per token, where lower is better. Prespecify a maximum acceptable penalty ε, a minimum useful expert gain u and absolute quality criteria for both D and E. Choose thresholds on separate development data.

| Quantity | Calculation | Interpretation |
| --- | --- | --- |
| Sharing penalty | Shared E loss − full private E loss | Smaller is better |
| Expert gain | Shared D loss − shared E loss | Positive means routing helps |
| Equal-storage gain | Private 32 E loss − shared E loss | Positive favors the common pool |

Require the upper uncertainty bound on the penalty to fall below ε and the lower bound on expert gain to exceed u. A weak D path can inflate the gain. Check both absolute losses and report the comparison at equal storage before scaling.

Use matched data, tokenizer, optimizer, evaluation prompts, attention windows and multiple seeds. Report token exposure and measured compute separately. The E-mode FFN equality does not cover attention, dispatch or router overhead.

## 3. Isolate the mechanism

Compare sequential and parallel private FFNs of equal width. Cross both with private and shared expert ownership. Measure the sharing penalty separately for each ordering. A smaller penalty with sequential processing would support the proposed interaction. Repeat with explicit depth embeddings and report the extra parameters.

Keep the order fixed when comparing routing curricula. Test unconstrained access, forced exploration alone and the full Force-then-Relax schedule. Include a random mask at matched breadth. Use a development split for ranking and rollback, then evaluate without forced assignments on a fresh split.

## 4. Report how much of each pool survives

For each layer and mode, record the eligible count, the evaluation window, the traffic threshold, the fraction of experts above it, the entropy-effective count and overlap with adjacent layers. Include per-token routing overlap. Record forced and dropped assignments separately.

Only estimate sharing efficiency when a private-width calibration curve brackets the observed quality. If the curve cannot resolve an equivalent width, report that uncertainty. See [calibration](paper/Shared_Expert_Pools_v3.0.md#section-8).

## 5. Test deployment separately

On the proposed eight-GPU layout, replay a fixed mix of prefill and decode traffic. Compare 2D + 4E with 4D + 2C. Check that allocations remain resident, changed sessions drain, and cached state is never reused under an incompatible route. Report peak memory on each GPU, p50 and p95 latency, tokens per second per GPU, slot idle time and transition stalls.

A useful replication report should include the configuration, seeds, hardware, evaluation data, uncertainty and negative results. Please distinguish training measurements from sizing estimates.
