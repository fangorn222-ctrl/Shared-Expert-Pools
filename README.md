# Shared Expert Pools (SEP)

**Can adjacent transformer layers share experts while retaining the benefit of expert computation?**

[Read the paper](paper/Shared_Expert_Pools_v3.0.md) · [PDF, 20 pages](paper/Shared_Expert_Pools_v3.0.pdf) · [Test the hypothesis](EXPERIMENTS.md) · [Version history](CHANGELOG.md)

**v3.0 · 19 December 2026 · Aleksei Ketslakh**  
Research proposal. The repository provides an architecture, a training protocol and reproducible sizing calculations. Model training and hardware benchmarks are still open.

## One layer, two kinds of work

In a conventional mixture-of-experts (MoE) transformer, each layer can own a separate set of experts. SEP gives adjacent layers access to the same expert weights. Each layer keeps its own attention, a dense feed-forward network (Micro-FFN) and a router.

The order matters. The Micro-FFN transforms the token **before routing**. Both the router and the experts see the resulting representation. The hypothesis is that the private path can handle much of the work specific to one depth, leaving corrections that an expert can reuse at several depths.

![Local attention feeds a private Micro-FFN. The dense path continues directly. Routed modes add a weighted correction from the shared pool.](figures/layer.png)

Training starts with the private path alone and retains dense-only batches after routing begins. **Force-then-Relax** first requires each router to explore its full pool across many tokens. It then lets each layer drop obligations in small steps while validation improves. [Training protocol](paper/Shared_Expert_Pools_v3.0.md#section-5)

## What would count as evidence?

Suppose three layers share 384 experts. With the same expert storage, three private pools could have 128 experts each. If every layer actually uses 320 experts over a held-out evaluation window, it has access to **2.5 times as many distinct experts across that window**. Its per-token budget stays fixed.

That arithmetic establishes breadth. The quality question requires two comparisons.

1. **Cost of sharing.** How much quality is lost against a model with 384 private experts at every layer?
2. **Usefulness of experts.** How much quality is lost when the shared model runs with experts disabled?

If both losses are tiny, the private path may already do almost all the work. A third comparison uses 128 private experts per layer at equal expert storage. The [smaller pilot](EXPERIMENTS.md) scales these pool sizes down to 96 and 32.

## SEP-133B reference design

The design has **133.163B unique parameters**, 48 sliding-window MoE layers, six global dense layers and 16 pools of 384 experts. Each pool serves three adjacent MoE layers. All three modes use the same weights.

| Mode | Experts per token per MoE layer | Active parameters | Execution |
| --- | ---: | ---: | --- |
| D · Dense-like | 0 | 12.232B | Local trunk only |
| E · Effective | 8 | 19.917B | Matches the dense FFN arithmetic budget |
| C · Capacity | 16 | 27.466B | Tests additional expert computation |

The proposed eight-H100 node holds six trunk copies and two GPUs of expert weights. Switching from **2D + 4E** to **4D + 2C** changes the schedule while keeping weights resident. The design drains affected requests first. Throughput, peak memory and transition time require measurement.

[Model dimensions](paper/Shared_Expert_Pools_v3.0.md#section-9) · [KV cache](paper/Shared_Expert_Pools_v3.0.md#section-11) · [Pipeline](paper/Shared_Expert_Pools_v3.0.md#section-13) · [Node reconfiguration](paper/Shared_Expert_Pools_v3.0.md#section-14)

## Reproduce the arithmetic

Run from the repository root with Python 3.9 or later. The [script](tools/sep133b_audit.py) uses only the standard library.

```bash
python3 tools/sep133b_audit.py --json
```

Look for `v30.unique` = `133162860544` and `v30.bank` = `120795955200`. The optional `--coverage` and `--eta` arguments set hypothetical values. The resulting equivalent parameter count depends on an [empirical calibration](paper/Shared_Expert_Pools_v3.0.md#section-8) that has yet to be performed.

## Earlier editions

| Edition | First recorded on GitHub | Main change |
| --- | --- | --- |
| [v1.0](archive/v1.0/shared_expert_pools.md) | 1 June 2026 | Local pools, private FFNs and split GPU placement |
| [v2.2](archive/v2.2/shared_expert_pools_v2_2.md) | 11 August 2026 | Sequential routing and Force-then-Relax |
| [v2.4](archive/v2.4/shared_expert_pools_v2_4.md) | 3 September 2026 | Portability hypothesis and D/E/C training |
| [v3.0](paper/Shared_Expert_Pools_v3.0.md) | 19 December 2026 | Coverage, calibration, SEP-133B and node scheduling |

[Original dated commits](CHANGELOG.md) · [Related work](RELATED_WORK.md) · [Author and AI collaborators](CONTRIBUTIONS.md)

## Research discussion

One useful comparison would keep active computation fixed and test whether a private Micro-FFN before routing changes the benefit of explicit depth embeddings. Reports of negative results, missing controls and prior implementations are welcome through GitHub Issues.
