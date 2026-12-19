# Shared Expert Pools v3.0

[Download the PDF](Shared_Expert_Pools_v3.0.pdf) · [Project overview](../README.md)

Layer-specific computation, expert reuse and flexible inference on eight H100 GPUs

**Aleksei Ketslakh**     19 December 2026

### Abstract

How much expert capacity can adjacent transformer layers share while still benefiting from expert computation? Shared Expert Pools (SEP) assigns each MoE layer a private, expanding feed-forward network before routing. Adjacent layers then select corrections from a common bank. Training starts with the dense path alone. Dense-only batches continue after routing begins. We hypothesize that this combination moves depth-specific work into the private path and leaves useful transformations that several layers can reuse.

Force-then-Relax first requires each layer to explore the entire pool. Each router can then relax its coverage requirement in small steps, subject to a validation test. We distinguish measured coverage from the efficiency of shared experts relative to private ones. An equivalent parameter count requires a calibrated comparison with privately owned pools.

The SEP-133B reference design has 133.163 billion unique parameters. A fixed layout on eight H100 GPUs supports two proposed allocations of the same resident weights. The arithmetic below establishes weight and cache budgets. Model quality, routing behavior, latency and throughput remain experimental questions.

| Mode | Routed experts per layer | Active parameters | Serving path |
| --- | --- | --- | --- |
| D   Dense-like | 0 | 12.232B | Trunk only |
| E   Effective | 8 | 19.917B | Two slots per expert GPU |
| C   Capacity | 16 | 27.466B | One slot per expert GPU |

_Counts include the tied output projection and exclude small normalization terms. No model was trained or benchmarked for this proposal._

### Reading guide

Sections 1–5 specify the architecture and training procedure. Sections 6–8 define the measurements. Sections 9–15 derive the reference model and serving plan. Sections 16–17 give the experiments that could reject the proposal.

- [1 What SEP asks the model to learn](#section-1)
- [2 A private transformation before routing](#section-2)
- [3 Allocating the active FFN budget](#section-3)
- [4 Training a complete dense path](#section-4)
- [5 Routing and post-training](#section-5)
- [6 Measuring the real pool per layer](#section-6)
- [7 Equivalent nominal size](#section-7)
- [8 Estimating transfer without circularity](#section-8)
- [9 SEP-133B reference architecture](#section-9)
- [10 Parameter accounting and the v2.4 bridge](#section-10)
- [11 Sliding-window attention and the KV budget](#section-11)
- [12 Resident weights on eight H100 GPUs](#section-12)
- [13 The depth-indexed conveyor](#section-13)
- [14 Changing the node profile in place](#section-14)
- [15 Balancing trunk and expert work](#section-15)
- [16 A test that can reject useful sharing](#section-16)
- [17 Ablations and deployment criteria](#section-17)
- [18 References and reproducibility](#section-18)

<a name="section-1"></a>

## 1 What SEP asks the model to learn

A conventional mixture of experts (MoE) can store several copies of a useful transformation at different depths. Tying those weights lowers storage. It can also make one expert serve incompatible purposes. SEP asks whether training a capable private path before the expert pool can reduce this conflict.

### Three decisions that can be tested separately

**Architecture.** Every MoE layer owns attention, a dense feed-forward network (Micro-FFN) and a router. The private FFN runs after attention and before routing. The router and the expert bank see its output. A small group of adjacent layers shares a bank.

**Training.** The model must solve complete tasks with routing disabled. When routing is enabled, each router initially explores the full bank. Its final access pattern depends on the effect of relaxing that obligation on validation quality.

**Serving.** Several logical replicas keep their own trunk and key/value (KV) cache. They request expert computation from a common pair of GPUs. The same weights can support different allocations of dense and routed workloads.

### Relationship to existing designs

| Research direction | What a comparison should isolate |
| --- | --- |
| DeepSeekMoE [1] | Compare parallel always-active experts with a sequential private transformation before the router. |
| Expert Tying and MoRE [2, 3] | Both motivate adjacent-layer reuse. Compare private preprocessing with direct tying and learned depth embeddings. |
| UniPool [4] | Compare local persistent sharing with global access and with learned, disjoint assignments after early exploration. |
| Elastic MoE [5] | Test trained increases in top-k. SEP also requires an expert-free path that produces complete outputs. |
| Disaggregated serving [6, 7] | Compare weight placement and queueing under equivalent hardware, batching and latency targets. |

_Novelty is a question for controlled comparisons. Local pooling, variable top-k and disaggregated execution each have precedents._

The central failure case is easy to miss. A wide trunk may make sharing appear harmless simply because the model has stopped using experts productively. Every sharing result therefore needs an expert-off control.

<a name="section-2"></a>

## 2 A private transformation before routing

Let x be a token representation of width d at layer ℓ. The layer owns its attention A, private Micro-FFN M and router W. The pool index p(ℓ) selects the expert bank shared by its group. Each normalization below has its own layer-local parameters.

![A private Micro-FFN feeds the router. Only E and C add the routed expert correction.](../figures/layer.png)

_Figure 1. A token in an MoE layer. The requested mode determines which path runs. A dense layer instead applies global attention and one full-width FFN._

### Forward pass for one token

$$
a=x+A_\ell(\mathrm{Norm}_A(x)) \qquad m=a+M_\ell(\mathrm{Norm}_M(a))
$$

In D mode the layer returns m immediately. In E or C mode the layer normalizes m and selects k experts among the indices currently available to the layer.

$$
z=\mathrm{Norm}_E(m) \qquad s=W_\ell(z) \qquad S=\mathrm{TopK}(s|_{A_{\ell,\mathrm{allowed}}}, k)
$$

$$
y=m+\alpha_\ell\sum_{j\in S}g_jF_{p(\ell),j}(z) \qquad g=\mathrm{softmax}(s|_S)
$$

F denotes an expert FFN. The reference residual multiplier α is one. The router produces scores only. Every selected expert receives the same z, and the trunk adds the weighted correction once. The physical bank remains shared even if its eligible indices differ by layer.

### What the ordering permits

A layer can adapt its representation before a common expert sees it. The same expert may then perform a useful correction at several depths. It can also learn depth-dependent behavior from distinguishable inputs. Sharing weights alone cannot tell those outcomes apart.

For one fixed vector of router scores, top-8 is contained in top-16 under a common mask and deterministic tie breaking. Different execution modes change later hidden states and gate normalization. Their full trajectories need not be nested.

<a name="section-3"></a>

## 3 Allocating the active FFN budget

Use F for the intermediate width of a full dense FFN. This replaces the width symbol D in v2.4 so that D always names an execution mode. All widths count intermediate channels in SwiGLU. Each bias-free FFN of width h has 3dh weights.

| Symbol | Meaning | SEP-133B |
| --- | --- | --- |
| d | Residual width | 5,120 |
| F | Dense-layer FFN width | 19,200 = 3.75d |
| M | Private Micro-FFN width | 8,960 = 1.75d |
| λ | Private share of the E-mode FFN budget | 7/15 ≈ 46.67% |
| e | Width of one expert | 1,280 = 0.25d |
| k (E, C) | Experts selected per token in E and C | 8, 16 |
| N | Experts in a physical pool (E in v2.4) | 384 |
| R | Consecutive MoE layers per pool | 3 |

### Equal nominal FFN arithmetic in mode E

$$
F=M+k_E e \qquad M=\lambda F \qquad e=(1-\lambda)F/k_E
$$

Fixing F, λ and k<sub>E</sub> determines e. The design also chooses N and R. Widths must be realizable integers with appropriate kernel alignment. Mode C deliberately exceeds this budget. Attention, routing, memory traffic and dispatch are outside the equality.

### Why search near 30–50%?

An expanding private FFN requires M > d, hence λ > d/F. For F = 3.5d the threshold is 28.57%. For F = 3.75d it is 26.67%. Keeping λ at or below 50% leaves at least half the E-mode FFN arithmetic for experts. This motivates an initial interval, with controls outside it.

At fixed F and k, increasing M narrows e. If M approaches F, the routed branch loses its entire width. A small sharing penalty in that limit gives little evidence of useful reuse. The reference configuration retains 53.33% of E-mode FFN arithmetic in the routed branch.

### A wider expert as a control

With e = 0.3125d and k<sub>E</sub> = 8, holding F = 3.75d requires M = 1.25d. That puts λ at one third. Test k<sub>C</sub> = 12 and 16. Keeping N and R unchanged would raise expert storage by 25%, so a comparison at equal storage must also adjust pool size. At N = 384 and R = 3, e = 0.25d preserves the v2.4 storage budget.

<a name="section-4"></a>

## 4 Training a complete dense path

The dense path should produce a usable answer before the model learns to spend additional computation on refinement. An answer may be coarse and still complete. For example, a program may solve the requested task while missing optimizations that a higher budget can discover.

### Pretraining schedule

**1. Dense warm-up.** Disable all routers and experts. Train attention, embeddings, dense FFNs and every Micro-FFN on the language-modeling objective. Use 10–15% of pretraining tokens as an initial trial. Include zero warm-up and longer schedules in the sweep. Report consumed tokens and compute separately.

**2. Mixed D/E training.** Activate top-8 on E batches. Retain a nonzero share of D batches throughout. Introduce the coverage procedure in Section 5 on E batches only. Both paths update the trunk. No expert receives a D-mode update.

$$
L_{\mathrm{pre}}=w_D L_D+w_E L_E+\beta L_{\mathrm{coverage}}+\gamma L_{\mathrm{balance}}
$$

The weights include sampling frequencies. Coverage applies separately to each router. Balance also accounts for aggregate device load. Reserve routine top-16 execution for post-training and compare this choice with early high-k exposure at matched compute.

### Why the functions might separate

The local path processes every token at one depth, including passes with the expert branch disabled. The same expert receives updates from several depths. A transformation that helps multiple layers can receive reinforcing gradients. Conflicting requirements could instead move into private parameters.

$$
\nabla_{\theta_j} L=\sum_{\ell\,\in\,\mathrm{group}}G_{\ell,j}
$$

Here $G_{\ell,j}$ is the contribution from use at layer $\ell$.

Under the **portability hypothesis**, the correction needed at depth ℓ has a reusable part and a depth-specific remainder. As the private path widens, the remainder should shrink while the reusable part still contributes to quality. Section 16 tests both conditions.

One diagnostic follows from the gradient sum. Measure gradient cosine similarity across uses of the same expert, together with gradient norms and selection counts. Track it as M/d increases. Very small gradients make the cosine unreliable.

A successful D pass constrains the whole network. Attention and other layers can compensate for a weak local FFN. The curriculum creates an incentive for layer-specific processing, with no guarantee that each layer adopts the intended role.

<a name="section-5"></a>

## 5 Routing and post-training

### 5.1   Force-then-Relax

Every router must first use its entire pool over a training window. The procedure then permits each layer to give up its least useful experts in small steps. Validation determines where that layer stops. An expected coverage of 80–95% is an intuition to test, never a stopping rule.

### Force full exploration

Start with all N indices eligible at each layer. Keep top-k sparse on every token. Across a window of W routed tokens, require every expert to receive at least b assignments from that layer. A necessary feasibility check is Wk ≥ Nb. Count actual dispatched assignments after any capacity drops.

One implementation uses per-layer deficit counters and reserves assignments for underused experts while preserving k distinct indices per token. Check feasibility throughout the window and log forced traffic. A balancing loss can assist exploration. A loss alone cannot guarantee the quota.

### Relax one router at a time

**Rank.** At a checkpoint, estimate the cost of excluding each candidate for this layer alone. Traffic can shortlist candidates. Re-score by held-out loss after rerouting, then test the proposed group jointly because substitutes can interact.

**Propose.** Remove the usage obligation for the lowest-ranked group or, in the hard-mask implementation, block those indices locally. Other routers retain their own access. Recompute ranks after each accepted step. Keep at least k<sub>C</sub> eligible indices for C execution.

**Compare.** Give the candidate and incumbent equal recovery budgets from the same checkpoint. Disable forced assignments for scoring. Use matched data and a fixed validation metric. For loss, accept when L<sub>incumbent</sub> − L<sub>candidate</sub> exceeds a predeclared margin. Include D/E guardrails and recheck C after post-training.

**Stop.** If the next step fails, restore the incumbent and freeze relaxation for that layer. Cycle through the other layers in a recorded order. After the final sweep, revalidate the joint configuration on a separate validation split.

### A reproducible step convention

For step fraction δ, round tδN to the nearest integer at step t and subtract the previous rounded total. With N = 384 and δ = 2.5%, the eligible counts under hard masks are 384, 374, 365, 355, 346, 336 and so on. If loss improves through 355 but fails the test at 346, keep 355 for this layer. Test 1% and 5% as sensitivities. The mask policy, ranking procedure and margin are implementation choices.

<a name="section-5-2"></a>

## 5.2 Training the higher compute budgets

The reference curriculum introduces D, E and C in that order during post-training. Continue sampling earlier modes after adding the next one. Each mode generates its own output from the same prompt. The serving path never needs to run D first and pass its text to E.

| Mode | Task objective | What to verify |
| --- | --- | --- |
| D   Construct | Produce a complete answer using the local path alone. | Core utility, factual recall and valid formats with all routers disabled. |
| E   Refine | Improve the solution using top-8 corrections. | Quality relative to D at the same input and generation budget. |
| C   Extend | Train top-16 cooperation on demanding tasks. | Added value over E and over simply increasing k after E training. |

### Variable-k collaboration

Sample k = 0, 8 and 16 across matched batches. Optional intermediate probes such as 12 can test where returns diminish. A larger active set changes normalization and downstream routing. Measure how often more experts hurt individual requests. Elastic MoE [5] motivates explicit training for this change.

Keep private FFNs trainable through all student and task paths. Monitor expert demand after introducing C. Relaxed masks must have room for the largest trained k. If they exclude useful C-only experts, rerun selection with a joint E/C criterion.

### Downward self-distillation

$$
L_{\mathrm{post}}=\sum_m w_m L_{\mathrm{task},m}+\beta_{CE}\,\mathrm{KL}(\mathrm{sg}[p_C]\parallel p_E)+\beta_{ED}\,\mathrm{KL}(\mathrm{sg}[p_E]\parallel p_D)
$$

Use matched teacher-forced prefixes and a common temperature. The stop-gradient operator sg detaches only the teacher target. The same parameters still receive gradients through other paths. Compare this chain with direct C-to-D transfer, a combined objective and no distillation.

Measure knowledge access separately from answer precision. A rare fact may reside mostly in the routed bank. D can learn a complete computation without recovering that fact. Track rare-entity recall, calibration and loss in all modes, including after each distillation stage.

The reference policy keeps top-k fixed per batch. Tool permissions, context limits and generation budgets are independent service policies. Hold them fixed for model-quality comparisons.

<a name="section-6"></a>

## 6 Measuring the real pool per layer

An expert can be eligible yet receive no useful traffic. Report eligible breadth after relaxation and observed breadth on separate, unforced evaluation traffic. The second quantity supplies the C-factor. Measure E and C modes separately. D has no routed pool statistic.

### Coverage, concentration and overlap

For a fixed regime and evaluation window W, let n<sub>ℓj</sub> count assignments from layer ℓ to expert j. Normalize by the total number of dispatched assignments at the layer. Use a positive, predeclared traffic threshold τ and report sensitivity to τ and W.

$$
p_{\ell j}=\frac{n_{\ell j}}{\sum_i n_{\ell i}}\qquad j\in S_\ell \iff p_{\ell j}\ge\tau
$$

$$
C_\ell=|S_\ell|/N\qquad N_{\mathrm{eff},\ell}=\exp\left(-\sum_j p_{\ell j}\ln p_{\ell j}\right)
$$

Use 0 ln 0 = 0. High coverage with low entropy-effective count signals a long tail of lightly used experts. Report the distribution across layers, the minimum and mean coverage, pairwise Jaccard overlap, and the number of layers using each expert.

### From a mask to an observed percentage

Suppose relaxation leaves 355 eligible indices. If only 320 clear the traffic threshold on unforced data, the mask covers 92.45% of the pool and the C-factor is 83.33%. Under soft relaxation, all 384 can remain eligible. The same measurement still applies.

### Why N/R is the structural threshold

With the same expert width and storage, a private-pool baseline allocates N/R experts per layer on average. A layer with C<sub>ℓ</sub>N > N/R has more choices. If the sum of the observed set sizes exceeds N, at least one expert serves multiple layers. A high mean alone does not guarantee that every layer benefits.

$$
\text{Breadth multiplier at layer }\ell=\frac{|S_\ell|}{N/R}=R C_\ell
$$

| Three layers sharing 384 experts | Exact result |
| --- | --- |
| Observed set per layer | 320 of 384 = 83⅓% |
| Equal-storage private allocation | 128 per layer |
| Breadth multiplier | 320 / 128 = 2.5× |
| Minimum overlap of any pair | 320 + 320 − 384 = 256 |
| Minimum shared by all three | 384 − 3 × 64 = 192 |

_Each layer can omit 64 indices. Even when those omissions are disjoint, 192 experts remain common to all three. Masking an expert at one layer saves no physical weights while other layers retain access._

<a name="section-7"></a>

## 7 Equivalent nominal size

Coverage answers how many experts a layer uses. Sharing-transfer efficiency η<sub>share</sub> asks how many private experts would deliver comparable quality. Specify the evaluation task, loss, regime and baseline family whenever reporting this quantity.

### Three distinct parameter counts

Let P<sub>T</sub> include the trunk, tied vocabulary and full router allocation. Let P<sub>X</sub> count expert weights in a reference model with N private experts at every MoE layer. Hold all other dimensions fixed. With uniform bank sizes, use the arithmetic mean C̄ of layer coverage and an aggregate η<sub>share</sub>.

$$
P_{\mathrm{private}}=P_T+P_X\qquad P_{\mathrm{SEP}}=P_T+P_X/R
$$

$$
P_{\mathrm{equiv}}=P_T+\bar C\,\eta_{\mathrm{share}}P_X\qquad K_{\mathrm{expert}}=R\bar C\,\eta_{\mathrm{share}}
$$

For heterogeneous pools, weight layer contributions by private expert parameters. Use layer-specific efficiencies only if separately identified. If a baseline changes router size, include that difference explicitly or hold router storage fixed by padding.

### Worked example with assumed coefficients

Take R = 3, C̄ = 0.90 and η<sub>share</sub> = 0.75. These rounded assumptions are independent of the 320-expert example. The implied width is 384 × 0.90 × 0.75 = 259.2 private experts per layer. The expert term reaches 67.5% of the full private bank while storing one third of its weights.

| Count for SEP-133B | Trunk, B | Experts, B | Total, B |
| --- | --- | --- | --- |
| Private, 384 per layer | 12.367 | 362.388 | 374.755 |
| Physically stored | 12.367 | 120.796 | 133.163 |
| Equivalent, hypothetical | 12.367 | 244.612 | 256.979 |

_B denotes one billion parameters. The third row illustrates a calibration assumption. It is neither a measured model size nor a prediction of 67.5% of a benchmark score._

### Two thresholds

The mean structural gain requires RC̄ > 1. An estimated gain in equivalent expert parameters requires RC̄η<sub>share</sub> > 1. In this example the latter multiplier is 2.025 for the expert term alone. Break-even occurs at η<sub>share</sub> = 1/2.7 ≈ 0.3704. Multiplying all stored parameters by 2.025 would overstate the estimate.

<a name="section-8"></a>

## 8 Estimating transfer without circularity

The coefficients in Section 7 become meaningful only after training comparable models. An experiment can test useful sharing even if no unique equivalent nominal size can be estimated.

### Private-width calibration

**Choose the comparison.** Use the same private trunk structure, expert dimensions, tokenizer, data mixture, training recipe, attention windows and active k. In an otherwise matched model, replace tied banks with independent layer pools. Compare k = 8 and k = 16 separately.

**Measure a curve.** Train private widths around the expected equivalent width, including N/R and N. Record seed variation, validation loss, task scores and consumed compute. Report equal-token and equal-compute comparisons when they diverge.

**Invert locally.** Estimate the private width n* matching the shared model on a prespecified quality metric. Interpolate only within a supported, locally monotone interval. If the curve is flat, ambiguous or out of range, report bounds or leave η unidentified.

$$
\eta_{\mathrm{share}}=\frac{n^*}{N\bar C}\qquad P_{\mathrm{equiv}}=P_T+\frac{n^*}{N}P_X
$$

Values above one are admissible if the reference curve supports them. Such estimates require scrutiny for regularization effects and baseline mismatch. No weight-by-weight alignment is assumed.

### Separate estimation from prediction

Fitting η to the measured loss and reconstructing the same loss is an identity. To test predictive value, fit a mapping from training diagnostics to η on designated calibration runs. Freeze it and predict private-equivalent widths for held-out scales, sharing ratios and seeds. Report residuals and uncertainty.

### When the estimate fails

Two models can match on average loss and diverge on rare entities, coding or long context. Report separate estimates when the task curves disagree. A single scalar cannot capture all capabilities. The physical count and observed coverage remain reportable even when a quality equivalent is unavailable.

Reserve C-factor for observed coverage and C mode for capacity execution. Keep mode labels and coverage columns separate in every experiment.

<a name="section-9"></a>

## 9 SEP-133B reference architecture

The model starts with two global dense layers. MoE layers use sliding-window attention (SWA). Each of four blocks then applies twelve local MoE layers and one global dense layer. Grouped-query attention (GQA) uses 40 query heads and five key/value heads of width 128 [8].

**2 dense → 4 × [12 local MoE → 1 global dense] → tied output projection**

| Component | Specification |
| --- | --- |
| Depth and attention | 54 layers, d = 5,120. Six global layers and 48 causal local layers with a 4,096-token window. |
| Vocabulary | 131,072 entries. Input embedding and output projection share one matrix. |
| Dense layer | Global GQA followed by SwiGLU with width 19,200. |
| MoE trunk | Local GQA, then SwiGLU with width 8,960. Private MLP router with widths 5,120 → 512 → 384. |
| Expert | SwiGLU with intermediate width 1,280. Each expert holds 19,660,800 weights. |
| Sharing | 16 banks of 384 experts. Each bank covers three consecutive MoE layers. Four banks per block. |
| Execution | D bypasses routing. E selects eight experts. C selects sixteen from the same physical bank. |

### Depth map

Number MoE layers from 1 to 48, excluding dense layers. For MoE index i, the one-based pool index is 1 + floor((i − 1)/3). There are 6,144 distinct expert modules. Each keeps its own weights, referenced from three depths.

| Block | MoE indices | Pool IDs | Global layer¹ | Expert GPU |
| --- | --- | --- | --- | --- |
| 1 | 1–12 | 1–4 | 15 | A |
| 2 | 13–24 | 5–8 | 28 | A |
| 3 | 25–36 | 9–12 | 41 | B |
| 4 | 37–48 | 13–16 | 54 | B |

_¹ Absolute transformer index, starting at one. Layers 1 and 2 also use global attention. The global layer updates the residual stream before the next local block._

Combining local and global attention has established precedents [9, 10]. The proposed alignment with pool boundaries is a design choice. Window size, block length and long-range retrieval quality require separate evaluation.

<a name="section-10"></a>

## 10 Parameter accounting and the v2.4 bridge

Count each distinct weight matrix once. An active count includes every selected expert matrix once per invocation, the tied vocabulary once, and the routers in E and C. This convention counts the linear weights used by one token. It excludes context-dependent attention work, biases and normalization terms.

| Weights | Derivation | Billions |
| --- | --- | --- |
| Attention projections | 54 × 2.25d² | 3.185050 |
| Dense FFNs | 6 × 3 × 3.75d² | 1.769472 |
| Private Micro-FFNs | 48 × 3 × 1.75d² | 6.606029 |
| Tied vocabulary | 131,072 × d | 0.671089 |
| Routers | 48 × 512 × (d + 384) | 0.135266 |
| Expert weights | 16 × 384 × 0.75d² | 120.795955 |
| All unique weights | Trunk plus expert weights | 133.162861 |

_D = 12.231639B. E adds 0.135266B router and 7.549747B expert weights. C uses 15.099494B active expert weights. Counts below are rounded independently._

### What changes at fixed expert storage?

| Design variable | v2.4 reference | SEP-133B v3.0 |
| --- | --- | --- |
| Dense / private widths | 3.5d / 1.5d | 3.75d / 1.75d |
| Expert width and R | 0.4d and 2 | 0.25d and 3 |
| Banks × experts per bank | 24 × 160 | 16 × 384 |
| E and C top-k | 5 and 8 | 8 and 16 |
| Expert bank storage | 4,608d² | 4,608d² |
| Active E expert term per layer | 6d² | 6d² |
| Total / D / E / C in billions | 132.10 / 11.17 / 18.85 / 23.38 | 133.16 / 12.23 / 19.92 / 27.47 |

_Each macroblock still owns 1,152d² expert weights. A fixed expert bank budget preserves the two-GPU placement while the number of routed candidates grows._

Increasing the number of experts while reducing their width preserves E-mode arithmetic but raises the number of selected IDs from five to eight. The two designs change several variables together. Their comparison establishes storage and arithmetic invariants. Controlled ablations in Section 16 address causality.

<a name="section-11"></a>

## 11 Sliding-window attention and the KV budget

All modes reserve the same cache arena per trunk. A sequence consumes space according to the number of tokens already retained, plus any growth allowance. Global layers keep the entire prefix. Each local layer stores only the most recent 4,096 positions, including the current position.

### Capacity for a single sequence

At INT8, one key and one value for each of five 128-wide heads require 1,280 bytes per layer and position. The formula assumes a rolling cache that actually evicts old local entries. Merely masking attention leaves storage unchanged.

$$
V(L)=1280\,[6L+48\min(L,4096)]\ \text{bytes}
$$

$$
V_{\mathrm{full}}(L)=1280\times 54L\ \text{bytes}
$$

| Tokens held | Full, MiB | Hybrid, MiB | Hybrid + 25%, MiB |
| --- | --- | --- | --- |
| 4,096 | 270 | 270 | 337.5 |
| 8,192 | 540 | 300 | 375 |
| 32,768 | 2,160 | 480 | 600 |
| 65,536 | 4,320 | 720 | 900 |
| 131,072 | 8,640 | 1,200 | 1,500 |
| 262,144 | 17,280 | 2,160 | 2,700 |
| 524,288 | 34,560 | 4,080 | 5,100 |
| 1,048,576 | 69,120 | 7,920 | 9,900 |

_Binary units. The 25% margin is an illustrative planning allowance. Long rows show storage scaling only. Usable context requires positional training and evaluation._

### Admission by resident memory

$$
\sum_i (1+h)V(L_i+g_i)\le B_{\mathrm{KV}}
$$

Here h is the cache overhead allowance, g is a growth reservation and B<sub>KV</sub> is the per-trunk arena. A paged allocator can use measured block counts instead. For example, 32 sequences at 8,192 tokens and 16 at 65,536 occupy about 25.78 GiB including the allowance, before additional growth.

For L beyond the window, each new token adds 7,680 raw bytes. A constant batch-times-context product no longer describes the whole budget. Latency and compute impose further admission limits.

<a name="section-12"></a>

## 12 Resident weights on eight H100 GPUs

Use an eight-GPU NVIDIA DGX H100–class node with 80 GB per GPU and an NVSwitch fabric [11]. Six devices keep full private trunks. Two devices keep the expert banks. The placement is an inference design. Training requires a separate plan for gradients, optimizer state and activations.

### Per-device budget

| Allocation | Each trunk T1–T6 | Each expert GPU |
| --- | --- | --- |
| Attention and FFNs, FP8 | 11.561 GB | — |
| Tied vocabulary, FP8 | 0.671 GB | — |
| Routers, FP16 | 0.271 GB | — |
| Eight expert banks, FP8 | — | 60.398 GB |
| KV arena, INT8 payload | 48 GiB ≈ 51.540 GB | — |
| Uncommitted allowance | 15.958 GB | 19.602 GB |
| Planning capacity | 80.000 GB | 80.000 GB |

_1 GB = 10⁹ bytes. 1 GiB = 2³⁰ bytes. The 48 GiB arena is a proposed equal allocation. The 25% cache margin from Section 11 is inside that arena. Values use decimal GB unless marked otherwise._

### Two expert GPUs, four depth ranges

![GPU A holds banks 1–8 and B holds 9–16. Each offers two slots in E and one in C.](../figures/slots.png)

_Figure 2. Pool numbers indicate stationary weights. The E and C rows are alternative schedules on the same devices. Each slot describes a depth range and a share of execution capacity._

Six trunk copies and one set of expert banks occupy about 195.81 GB of weight payload across the node. The unique parameter count describes a single model. This physical budget includes its replicas.

Uncommitted memory must cover quantization metadata, runtime reservations, workspaces, staging buffers, allocator overhead and graph captures. Actual fit requires a measured high-water mark with both operating profiles available.

<a name="section-13"></a>

## 13 The depth-indexed conveyor

A logical replica keeps its residual stream and KV cache on one trunk GPU. Expert requests and their results travel between devices. After local attention and the Micro-FFN, the router chooses expert IDs. A separate scheduler uses the layer index to dispatch each request to the GPU holding the correct pool.

### One block, twelve round trips

For every MoE layer, the trunk sends a normalized activation and routing metadata. The expert GPU computes the selected FFNs, forms their weighted sum and returns a single correction. The trunk applies the residual update. Consecutive layers may reuse weights but still depend on the previous output.

**4 blocks × 12 MoE layers = 48 dependent round trips per routed forward pass**

A block ends with a global dense layer on the trunk. The expert device may serve another stream during this interval. D bypasses the entire remote path.

### An illustrative E-mode fill and rotation

| Phase | A / slot 1 | A / slot 2 | B / slot 3 | B / slot 4 |
| --- | --- | --- | --- | --- |
| Depth range | Block 1 | Block 2 | Block 3 | Block 4 |
| 1 | T1 | — | — | — |
| 2 | T2 | T1 | — | — |
| 3 | T3 | T2 | T1 | — |
| 4 | T4 | T3 | T2 | T1 |
| 5 | T1′ | T4 | T3 | T2 |
| 6 | T2′ | T1′ | T4 | T3 |
| 7 | T3′ | T2′ | T1′ | T4 |

_Figure 3. In phase 4, GPU A serves T4 and T3 in different slots, while GPU B serves T2 and T1. A prime marks the next eligible batch or decode step on that trunk._

Two slots on one GPU can receive work concurrently. They share compute, bandwidth and buffers. Each row shows logical occupancy. It does not impose equal phase duration or require alternating service. The next decode step waits for the output head, sampling and the input layers.

In C, T1 and T2 each traverse A then B. Each GPU offers one larger slot. The scheduler must bound queues, handle prefill and decode separately, and record stalls at block boundaries.

<a name="section-14"></a>

## 14 Changing the node profile in place

Mode is a scheduler setting. Each trunk keeps all local weights, including the dormant router in D. The runtime may prepare three execution graphs over the same allocations. Homogeneous batches avoid making dense requests wait at every remote expert barrier.

![T1 and T2 move to C, T3 and T4 move to D, and T5 and T6 stay in D.](../figures/config.png)

_Figure 4. Six trunks and two expert GPUs. A mode switch changes top-k, request placement and slot boundaries. No model weights need to move between devices._

| Profile | D replicas | E replicas | C replicas | Routed GPUs¹ |
| --- | --- | --- | --- | --- |
| Effective | 2 | 4 | 0 | 6 / 4 = 1.5 |
| Capacity | 4 | 0 | 2 | 4 / 2 = 2.0 |

_¹ GPUs per routed logical replica, including the two expert GPUs and only the trunks serving routed traffic. Each additional D replica uses one GPU._

### Transition from E to C

**Drain.** Stop admitting new routed sessions to the affected trunks. Finish outstanding work and retire pending slot requests. T5 and T6 can continue serving D traffic.

**Rebind.** Change the routing tables for A and B to one slot each. Bind T1 and T2 to top-16 execution. Disable routing on T3 and T4. Keep every weight buffer and KV arena in place.

**Resume.** Verify the new schedule epoch, pool ownership and top-k, then admit new requests. Reverse these steps to restore E. A live mode change within a session may require replaying its prefix because its cached representations depend on earlier routing.

The transition conserves resident weights. It can still involve queueing, cache reconstruction or graph warm-up. Measure transition time and verify that no weight reload occurs.

<a name="section-15"></a>

## 15 Balancing trunk and expert work

For a decode token with L visible positions, a first-order multiply–accumulate (MAC) count for attention over cached positions is 2Ld. Grouped-query attention reduces stored keys and values. Each query head still computes its own attention scores and value mixture.

### A 65,536-token example

For SEP-133B the linear terms in d² units are 7.5 per local trunk layer and 13.5 per global layer. Each routed layer adds 6 in E or 12 in C. The following estimates omit the router, vocabulary head, softmax, norms, dispatch and sampling.

$$
T(L)/d^2=48\times 7.5+6\times 13.5+\frac{2[48\min(L,4096)+6L]}{d}
$$

| Device and work | Calculation in d² units | MACs / d² |
| --- | --- | --- |
| One trunk, linear weights | 48 × 7.5 + 6 × 13.5 | 441.0 |
| One trunk, local attention | 2 × 48 × 4,096 / 5,120 | 76.8 |
| One trunk, global attention | 2 × 6 × 65,536 / 5,120 | 153.6 |
| One trunk, subtotal | 441 + 76.8 + 153.6 | 671.4 |
| Each expert GPU in E | 4 trunks × 24 layers × 6 | 576.0 |
| Each expert GPU in C | 2 trunks × 24 layers × 12 | 576.0 |

_Each routed trunk contributes one decode token over a full pass. Multiply by the batch per trunk for uniform batches. The E and C profiles have different numbers of routed trunks._

### Why equal work can take different time

The C profile doubles the expert arithmetic per routed token while halving the number of routed replicas. Equal aggregate expert MACs at equal batch size say little about the actual time spent reading weights. Measure distinct selected experts per bank, grouped matrix sizes, activation traffic and synchronization waits.

If each dispatch sends one d-wide vector and returns one vector at two bytes per element, the activation payload is 48 × 2 × 5,120 × 2 = 983,040 bytes per routed token before metadata. Small transfers and their dependencies may dominate even when bandwidth is available.

In a fully occupied pipeline with J stages of q devices and s slots per stage, J × s routed replicas share J × q expert GPUs. With one trunk each, that gives 1 + q/s devices per routed replica. For J = 2 and q = 1, s = 2 gives 1.5 in E and s = 1 gives 2 in C.

<a name="section-16"></a>

## 16 A test that can reject useful sharing

Start below reference scale. Use identical sequences, tokenizer, attention pattern, optimizer and evaluation prompts within each comparison. Report data exposure, optimizer steps, measured training compute and variation across independent seeds.

### Two primary measurements

Let L denote held-out negative log-likelihood per token. Compare E execution of a shared model with a private model of the same per-layer candidate width N. Also compare with private width N/R at equal expert storage. D is the same trained shared checkpoint with routing off.

$$
\Delta_{\mathrm{share}}=L_{\mathrm{shared},E}-L_{\mathrm{private}\ N,E}\qquad U_{\mathrm{expert}}=L_{\mathrm{shared},D}-L_{\mathrm{shared},E}
$$

Specify a maximum tolerable sharing penalty ε and a minimum useful expert gain u before testing. Require the upper uncertainty bound for Δ<sub>share</sub> to fall below ε and the lower bound for U<sub>expert</sub> to exceed u. Check absolute performance too. A weak D path can inflate U<sub>expert</sub>.

| Observed outcome | Interpretation |
| --- | --- |
| Small penalty and useful gain | Candidate for useful sharing. Compare against the equal-storage baseline and measure memory savings. |
| Small penalty and negligible gain | The denser path may have made experts dispensable. |
| Large penalty and useful gain | Experts help, but sharing may interfere across layers. |
| Large penalty and negligible gain | Reassess the trunk, routing and training recipe before scaling. |

### A practical pilot

Use d = 1,024, 8 query and 2 KV heads of width 128, two input dense layers and two blocks of six MoE layers plus one global dense layer. Try F = 3,840, M = 1,792, e = 256, k = 8 or 16 and N = 96. Use R = 1, 2 and 3. This is a smaller test geometry with a different GQA ratio.

At R = 3 compare 96 shared experts against 32 and 96 private experts per layer. Keep the sequential private FFN in both controls. A vanilla architecture without that FFN answers a separate question. Evaluate the selected configuration once on held-out data.

### Testing the portability hypothesis

At each M/d, report the largest tested sharing ratio R<sub>max</sub> that meets both thresholds and a minimum absolute quality target. SEP predicts that R<sub>max</sub> can rise and then saturate as M/d grows. Report all tested ratios, including intermediate failures. A shrinking routed branch could mimic the trend if the expert gain were ignored.

<a name="section-17"></a>

## 17 Ablations and deployment criteria

A first positive result would justify isolating the source of the gain. Change one intervention at a time where possible. Run targeted factorial comparisons where interactions are central.

| Question | Comparison and readout |
| --- | --- |
| Does order matter? | Compare sequential, parallel and bypassed private computation. Add an adjacent-pool baseline with depth embeddings [3]. Match FFN arithmetic and report any router differences. |
| Does warm-up matter? | Start D/E together, warm up D then retire it, or warm up D and retain D batches. Compare D utility and the cost of tying. |
| How wide should M be? | Sweep F/d and λ separately. Vary k at fixed e, then vary e at fixed k. Report width, granularity and stored parameters for each run. |
| Does selection help? | Compare fixed access, direct relaxation, forced exploration only and the full curriculum. Test disjoint assignment [4] and random masks of the same size. |
| Do modes improve? | Compare trained C with top-16 extrapolation. Compare staged, direct and absent distillation. Track regressions from C into D and E. |
| Does the timing work? | Benchmark private and shared serving with matched latency targets. Replay short, long and mixed traffic. Profile prefill and decode separately. |

### System acceptance tests

Trace each round trip with replica, layer, pool and schedule epoch. Verify the same pool IDs and outputs as a single-device reference within a stated numerical tolerance. Verify the weight allocation across a profile change and test for stale KV reuse.

Report peak memory, useful tokens/s/GPU, queue time, time to first token, inter-token latency at p50 and p95, slot idle time and transition stalls. A placement advantage matters only if the system meets its service targets.

### Decision to scale

Proceed when experts contribute measurable utility, the shared configuration compares favorably with the equal-storage control, and the scheduler sustains the target workload. A failure of one component leaves the others independently testable. The equivalent nominal estimate remains optional until calibrated.

<a name="section-18"></a>

## 18 References and reproducibility

[1] Dai et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)

[2] Jaggi. Tying the Loop — Tied Expert Layers in Mixture-of-Experts Language Models. [arXiv:2606.16825](https://arxiv.org/abs/2606.16825)

[3] Qiu et al. MoRE: Mixture of Reused Experts. [arXiv:2609.18176](https://arxiv.org/abs/2609.18176)

[4] Huang et al. UniPool: Learning Expert-to-Layer Ownership from Brief Global Access. [arXiv:2605.06665v2](https://arxiv.org/abs/2605.06665v2)

[5] Gu et al. Elastic MoE: Unlocking the Inference-Time Scalability of Mixture-of-Experts. [arXiv:2509.21892](https://arxiv.org/abs/2509.21892)

[6] Zhu et al. MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism. [arXiv:2504.02263](https://arxiv.org/abs/2504.02263)

[7] Pan et al. Efficient MoE Inference with Fine-Grained Scheduling of Disaggregated Expert Parallelism. [arXiv:2512.21487](https://arxiv.org/abs/2512.21487)

[8] Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)

[9] Jiang et al. Mistral 7B. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)

[10] Gemma Team. Gemma 2: Improving Open Language Models at a Practical Size. [arXiv:2408.00118](https://arxiv.org/abs/2408.00118)

[11] NVIDIA. Introduction to NVIDIA DGX H100/H200 Systems. User Guide, system components. [DGX H100 specifications](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

### Version record and acknowledgements

Aleksei Ketslakh developed the architecture, made the final design decisions and takes responsibility for the claims, assumptions and errors. The archived v2.4 proposal (September 2026) records the earlier reference model. No experimental validation of SEP has been performed.

**Claude Opus 4.6** contributed architectural and deployment analysis, identified UniPool and helped structure the manuscript. **ChatGPT 5.6 sol** contributed the parametric design space, the expert decomposition, the portability hypothesis, storage and compute analysis, and the D/E/C training design including hierarchical self-distillation.

**Grok, Gemini, Copilot, Kimi and DeepSeek** provided additional review and arithmetic checks. For **v3.0**, ChatGPT assisted with SEP-133B, the coverage and calibration protocol, the serving schedules, figures, calculations and manuscript preparation. The repository documents the collaboration in [CONTRIBUTIONS.md](../CONTRIBUTIONS.md).

### Reproducing the calculations

From the repository root, run `python tools/sep133b_audit.py --json` with Python 3.9 or later. Use **--coverage** and **--eta** to vary the illustrative assumptions. The script checks storage, cache arithmetic, relaxation steps and placement. It does not train or benchmark the model.
