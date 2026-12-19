# Related work and open comparisons

[Project overview](README.md) · [Experimental protocol](EXPERIMENTS.md) · [Paper references](paper/Shared_Expert_Pools_v3.0.md#section-18)

Several components of SEP have close precedents. The question is whether training a private transformation before routing changes the cost of sharing experts across depth. The following comparisons would help distinguish that effect from other explanations.

## What information about depth does an expert need?

- [Expert Tying](https://arxiv.org/abs/2606.16825) shares expert weights across consecutive layers with separate attention and routing. It offers a baseline for measuring the incremental effect of placing a private FFN before routing.
- [MoRE](https://arxiv.org/abs/2609.18176) uses adjacent pools and learned depth embeddings. Compare combinations with and without the embeddings under sequential and parallel private processing. If both mechanisms help together, they may supply complementary information.

## Does a common pool stay shared?

The original [UniPool preprint](https://arxiv.org/abs/2605.06665v1) studied a global expert pool. The [revised paper](https://arxiv.org/abs/2605.06665) studies UniPool-Lock, which learns an allocation during brief global access and then assigns experts to individual layers. The June and August SEP texts predate that revision. Their references to UniPool describe the earlier work.

SEP keeps local pools shared after training. Compare continued reuse against locked ownership at equal total expert storage and active expert computation. A useful report would include the overlap of the experts actually selected after the training constraints are removed.

[DuoMI](https://arxiv.org/abs/2611.33952) distinguishes aggregate routing preferences between rounds from changes in the experts chosen for a particular token. Even identical aggregate usage can hide different token-level routes. Measure both when testing Force-then-Relax.

## What changes at inference time?

[Elastic MoE](https://arxiv.org/abs/2509.21892) examines the effects of changing the number of activated experts. In SEP, compare trained top-16 collaboration with a direct increase from top-8 at inference. Also measure whether higher-budget training affects the dense-only path.

[MegaScale-Infer](https://arxiv.org/abs/2504.02263) studies disaggregated expert serving. The SEP placement proposal keeps private FFNs with attention and distributes shared pools by depth. A useful comparison would match the hardware, request lengths, batch policy and latency targets, then measure throughput and time spent waiting for expert responses.

The linked studies test their own designs. Experimental results for the combined SEP architecture remain open.
