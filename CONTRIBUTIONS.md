# Authorship and intellectual contributions

[Project overview](README.md) · [Publication history](CHANGELOG.md)

**Aleksei Ketslakh** is the author of Shared Expert Pools. He proposed the architecture, developed the separation of private and shared computation, specified the training and serving goals, compared alternative proposals and made the final design decisions. He takes responsibility for the claims, assumptions and errors. This is an independent research proposal.

## Intellectual collaborators

The roles below reflect the author's account of the work. The [June](https://github.com/fangorn222-ctrl/Shared-Expert-Pools/blob/55470c8f22a515ad07eb80244ce1ae9e4e21619b/README.md), [August](https://github.com/fangorn222-ctrl/New-architecture-idea-of-LLM-with-dense-core-and-shared-pools-of-experts-/blob/62370c99a254af6412aa226ea06d1b78953bee5f/README.md) and [September](https://github.com/fangorn222-ctrl/New-idea-of-architecture-LLM-model-v2.-2/blob/8b4fa37606500c40daf97674deb9697b52d0e511/README.md) records preserve his acknowledgements as originally written.

### Claude Opus 4.6 (Anthropic)

Extended architectural discussions, hardware deployment analysis, identification of the UniPool paper, and help with assembling and structuring the manuscript. The [related work notes](RELATED_WORK.md) distinguish the UniPool designs from the hypotheses specific to SEP.

### ChatGPT 5.6 sol (OpenAI)

- Parametric formulation of the design space in the notation of v2.4, {D, λ, k, r}.
- Basis decomposition of expert semantics into a layer-specific function and a weighted sum of reusable transformations.
- Formulation of the portability hypothesis linking Micro-FFN capacity to the depth-specific remainder.
- Storage and compute analysis, and contributions to D/E/C training including hierarchical self-distillation.

### ChatGPT 6.3 (OpenAI) — contributions to v3.0:

The author clarified the relaxation and stopping rule, the distinction between coverage and sharing efficiency, and the goal of changing node profiles without reloading weights. ChatGPT 6.3 assisted in designing and sizing SEP-133B (133.163B parameters, 54-layer layout, three execution profiles), developing the calibration and experimental protocol, preparing the falsification criteria, and authoring the manuscript, diagrams, repository documentation, and the Python arithmetic audit script (tools/sep133b_audit.py).

### Additional review

Grok, Gemini, Copilot, Kimi and DeepSeek reviewed drafts, raised questions about architectural reasoning and helped cross-check parameter counts. The author used those responses to identify ambiguities and revisit assumptions. Agreement across systems provides no experimental evidence for SEP.

## Preparing v3.0

The author clarified the relaxation and stopping rule, the distinction between coverage and sharing efficiency, and the goal of changing node profiles without reloading weights. ChatGPT assisted in designing and sizing SEP-133B, developing the calibration and experimental protocol, and preparing the manuscript, diagrams, repository documentation and Python arithmetic checks.

The current proposal remains untrained. Neither the author nor these systems report measured SEP performance.
