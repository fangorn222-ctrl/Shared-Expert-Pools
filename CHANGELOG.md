# Publication history

[Project overview](README.md) · [Current paper](paper/Shared_Expert_Pools_v3.0.md)

Each historical link opens the paper as committed in its original repository. The dates below come from the first commits containing those files, in UTC. The archive copies preserve the original bytes. The history documents when these texts were recorded on GitHub. It does not establish research priority.

| Edition | Original paper | First file commit | Local copy |
| --- | --- | --- | --- |
| v1.0 | [1 June 2026](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model/blob/ada42ea2daba4e9c745f0ffb516661360409d7c4/shared_expert_pools-1.md) | [`ada42ea`](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model/commit/ada42ea2daba4e9c745f0ffb516661360409d7c4) | [Markdown](archive/v1.0/shared_expert_pools.md) |
| v2.2 | [11 August 2026](https://github.com/fangorn222-ctrl/New-architecture-idea-of-LLM-with-dense-core-and-shared-pools-of-experts-/blob/fb6dcc2a6a66f8c274b82efc75276e89542d9872/shared_expert_pools_v2_2.md) | [`fb6dcc2`](https://github.com/fangorn222-ctrl/New-architecture-idea-of-LLM-with-dense-core-and-shared-pools-of-experts-/commit/fb6dcc2a6a66f8c274b82efc75276e89542d9872) | [Markdown](archive/v2.2/shared_expert_pools_v2_2.md) |
| v2.4 | [3 September 2026](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model-v2.-2/blob/9588a9307d0eb843045823cb22ff33cb78de1125/shared_expert_pools_v2_4.md) | [`9588a93`](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model-v2.-2/commit/9588a9307d0eb843045823cb22ff33cb78de1125) | [Markdown](archive/v2.4/shared_expert_pools_v2_4.md) |

## v3.0 · 19 December 2026

[Read online](paper/Shared_Expert_Pools_v3.0.md) · [PDF](paper/Shared_Expert_Pools_v3.0.pdf) · [Sizing script](tools/sep133b_audit.py)

- Separates the indices a layer may access from the experts it actually uses after exploration.
- Defines a validation rule for Force-then-Relax and a calibration method for equivalent nominal size.
- Revises the demonstration model to SEP-133B with hybrid attention, finer experts and three layers per pool.
- Specifies two eight-GPU schedules and the checks needed before a change of profile.
- Adds a smaller pilot and controls for a private path that could make experts dispensable.

## v2.4 · 3 September 2026

Formalizes the design space, the portability hypothesis and the training of three operating modes with hierarchical self-distillation. [Original README and contributor record](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model-v2.-2/blob/8b4fa37606500c40daf97674deb9697b52d0e511/README.md)

## v2.2 · 11 August 2026

Makes the sequence of private processing and routing explicit, introduces Force-then-Relax and describes a 132B reference configuration on eight H100 GPUs. [Original README](https://github.com/fangorn222-ctrl/New-architecture-idea-of-LLM-with-dense-core-and-shared-pools-of-experts-/blob/62370c99a254af6412aa226ea06d1b78953bee5f/README.md)

## v1.0 · 1 June 2026

Introduces local expert pooling, dedicated layer-specific computation and separate trunk and expert devices in a 1.15T reference proposal. [Original README](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model/blob/55470c8f22a515ad07eb80244ce1ae9e4e21619b/README.md) · [Contemporaneous note on UniPool](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model/blob/55470c8f22a515ad07eb80244ce1ae9e4e21619b/Update)

The original root files `shared_expert_pools-1.md` and `Update` remain available for older links. The distinction between the two versions of UniPool is discussed in [Related work](RELATED_WORK.md).
