# Workflow map and historical code

Use `finetune/` and `colab/finetune_models.ipynb` for new teammate pilots. Existing
paths are retained to preserve imports, provenance and frozen run identities.
Their embedded dates, budgets, remote paths and machine assumptions describe
past runs, not current default instructions.

| Path | Role and boundary |
| --- | --- |
| `finetune/` | Reusable, self-contained training engine; does not import historical training/data code |
| `serve/`, `convert/` | Shared pinned infrastructure; final-model handoff must explicitly select the final GGUF |
| `data/` | Canonical private release preparation; optional for users supplying approved inputs |
| `training/` | Historical Nanbeige fixed recipes; imports `data/` |
| `experiments/` | Historical recipe campaign controller; imports `training/` |
| `north/` | Historical NMC pilots; imports `data/`, requires private `north/cohort.json` |
| `cloud/` | Historical Hyperstack launch/control helpers; not the reusable pipeline default |
| `colab/evaluate_finetuned.ipynb`, `execution_*.py` | Historical fixed DEV comparison; not the independent full benchmark |
| `colab/finetune.ipynb`, `finetune_a100.ipynb` | Historical fixed training notebooks |
| `trial_eval/`, `colab/eval.ipynb` | Legacy Q&A similarity demo, not agent execution accuracy |
| `northMiniCode/` | Hosted Cohere API trial baseline, distinct from local NMC fine-tuning |
| `modal/` | Historical provider-specific launch path |
| `grc-agent-adapter/` | Optional macOS integration/trace capture; not the pinned Linux full benchmark |

The already-public `trial_eval/trial_eval_100.jsonl` remains a legacy demonstration
fixture. Its embedding cache is derived locally and no longer tracked. Do not
use that similarity workflow as evidence of full-agent performance.

Historical `data/rebuild.py` expects a checkout named `nanbeige-modal` and the four
original private source folders. A normal `grc-model-eval` clone does not satisfy
that historical builder. Follow the original release instructions in a separate
checkout if rebuilding the frozen release. The reusable pipeline accepts a
prepared release and does not have this directory-name dependency.

The private NMC cohort selection is intentionally excluded from Git. Obtain
`north/cohort.json` from the approved historical experiment bundle to reproduce
those pilots; do not generate a substitute and call it the same experiment.

## Environment boundary found during handoff checks

Running the historical `training/tests` and `experiments/tests` under the reusable
pipeline's modern Transformers 5.28 environment is unsupported: the older
`BalancedTrainer` sampler signature and old template fixtures are incompatible.
The exploratory cross-environment check produced three training-test errors and
one dependent campaign-test failure. Historical Nanbeige code targets its own
`training/requirements.txt` (Transformers 4.45.1 / PEFT 0.13.2 / Torch 2.4.1),
not `requirements/test-cpu.txt`. Do not combine the two runtime families. Those
historical pinned environments were not freshly requalified in this cleanup.
