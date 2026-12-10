# GRC model development and evaluation handoff

Reproducible Q&A + tool-trace QLoRA training, pinned inference tools, and the
model-development record for Qoherent. The full GRC benchmark is a separate
teammate-owned repository; this repository does not replace it.

Send teammates the [handoff checklist](docs/teammate-handoff.md) to distinguish the
pipeline pilot from final-model evaluation and arrange the required access.

## Start here

| Your task | Entry point |
| --- | --- |
| Run the teammate pilot with synthetic data | [Install and two-step quickstart](docs/quickstart.md) |
| Fine-tune on approved Q&A and traces | [Data policy](docs/data.md) and [pipeline reference](finetune/README.md) |
| Use the guided notebook | [finetune_models.ipynb](colab/finetune_models.ipynb) |
| Evaluate the final Nanbeige candidate | [Evaluation handoff](docs/evaluation-handoff.md) and [artifact manifest](models/final-nanbeige/manifest.json) |
| Understand results and model selection | [Model-development report](reports/model-development/README.md) |
| Check what the software has actually passed | [Qualification matrix](reports/pipeline-validation/README.md) |
| Reproduce earlier experiments | [Reproduction](docs/reproduction.md) and [historical workflows](docs/historical-workflows.md) |
| Contribute or check an installation | [Testing](docs/testing.md) |

## Current status â€” December 10, 2026

**Final quality candidate:** Nanbeige trained for 308 updates on 2,461 eligible
core Q&A + trace conversations; optional recovery training remained separate.
DEV task passes improved from 0/10 to 3/10 for targeted flowgraph edits and
0/6 to 3/6 for agent workflows. These are small selection checks, not independent
full-benchmark scores. Knowledge grading and the full teammate evaluation remain
pending. NMC pilots did not meet the expansion gate; base NMC remains a reference.

**Reusable pipeline:** experimental, with measured short-run A100 engineering
checks for Nanbeige-3B and Qwen3-4B. Five profiles exist; North-Mini-Code,
Qwen3-8B and Llama-3.1-8B have not passed this reusable pipeline's GPU qualification.
A fresh teammate GPU/Colab walkthrough remains pending. CLI labels deliberately
remain conservative; see the scoped qualification matrix.

## What belongs where

`finetune/` owns the reusable engine; `examples/finetune/` contains public synthetic
fixtures. `serve/` and `convert/` provide pinned model serving/conversion.
`models/` contains artifact metadata, and `reports/` contains aggregate results.
Historical code stays in its original paths to preserve imports and experiment
identities; use the [workflow map](docs/historical-workflows.md) before running it.

Private datasets, benchmark answers/episodes, weights, credentials and complete
run snapshots stay in private Drive/storage. Access links do not grant access.
The optional frozen teammate ZIP is linked in the quickstart; it is not required
when using a complete checkout of this repository. Git excludes generated builds,
local caches and model weights.

This handoff does not assign a new software license. Repository ownership,
license terms and a versioned release remain maintainer decisions; model licenses
and gated model access apply separately.
