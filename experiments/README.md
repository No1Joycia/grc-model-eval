> Historical workflow. For new teammate runs use the [current quickstart](../docs/quickstart.md); see the [workflow map](../docs/historical-workflows.md) for this directory's role. Original run instructions and assumptions are retained below.

# Nanbeige recipe experiments

Runtime update (29 November): deployed shell scripts use LF endings; llama.cpp
checks use its adjacent shared libraries. Reopen the updated notebook and restart
the Python session after changing ZIP versions. Existing frozen campaigns retain
their original code identity and require a new campaign name for updated code.

This workflow selects a **Nanbeige fine-tuning recipe**, then trains a final model
from the original base and exports it for the existing GRC-Bench pipeline. It
does not launch final test-split runs. The completed `nanbeige-sft-a100-v3` run
and its original upload/evaluation bundles remain separate.

## Colab handoff

Use `deliverables/experiments/nanbeige_recipe_experiments.ipynb` and its accompanying
ZIP from the Qoherent workspace. Upload the ZIP to `My Drive/grc-finetune/`, select
an A100 in Colab Pro, authorize Drive, and run the setup cell. You need the original
`nanbeige-sft-a100-v3` folder there, including `train/run.json`, `prepared/`, and
the two Q8_0 model/checksum pairs. GRC-Agent repository access is also needed.

Setup installs the pinned Python 3.11 training environment. GNU Radio/headless-agent
setup runs in the notebook's Python 3.12+ in its own cell because its Ubuntu
namespace helper requires that version. They communicate through the same local
llama.cpp server; agent evaluation uses the pinned agent's own Python environment.

The notebook defaults to `plan`; even Run all does not start training. Keep the
same campaign name and upload bundle when reconnecting. Edit `settings.json`
before `prepare` if needed. After preparation, data, code, settings and evaluation
IDs are frozen; changes require a new campaign directory.

## Named stages

In the notebook, use `campaign.run(python, settings, COMMAND, RUN, *EXTRA)`.
Equivalent terminal commands, using the installed training Python:

```bash
python -m experiments.run plan --campaign /path/to/settings.json
python -m experiments.run prepare --campaign /path/to/settings.json
python -m experiments.run preflight --campaign /path/to/settings.json --run mixed_control
python -m experiments.run train --campaign /path/to/settings.json --run mixed_control --smoke
python -m experiments.run train --campaign /path/to/settings.json --run mixed_control
python -m experiments.run export --campaign /path/to/settings.json --run mixed_control
```

Repeat the last four commands for `mixed_gentle`, `qna_only` and `traces_only`.
Every recipe starts from the original pinned base. Training uses 307 optimizer
steps, batch size 1 and accumulation 8. Single-category subsets are reshuffled
deterministically when exhausted; they do not silently receive shorter budgets.
The report records actual draws, unique conversations, effective epochs and token
exposure, since equal steps are not equal tokens. Both categories retain the same
64-example loss-validation subsets. Checkpoints at 150, 300, 307, latest and best
are retained when those steps are reached.

Before evaluating, run `campaign.setup_harness(settings)` in the notebook.

```bash
python -m experiments.run evaluate --campaign /path/to/settings.json --run mixed_control --mode smoke
python -m experiments.run evaluate --campaign /path/to/settings.json --run mixed_control --mode pilot
python -m experiments.run evaluate --campaign /path/to/settings.json --run mixed_gentle --mode pilot
python -m experiments.run evaluate --campaign /path/to/settings.json --run qna_only --mode screen
python -m experiments.run evaluate --campaign /path/to/settings.json --run traces_only --mode screen
python -m experiments.run report --campaign /path/to/settings.json
```

Smoke runs one F and one A task. Screen runs two F and two A tasks plus the 20
independent Q&A questions. Pilot expands to ten F and six A tasks and the same
Q&A questions, reusing valid completed attempts. Diagnostic arms need at least
screen results; mixed-data contenders need the full pilot before selection.
Both levels use one attempt per selected task and model. They are development
evidence, not uncertainty estimates from repeated samples.

Evaluate `--run base` and `--run current` to compare the original saved Q8_0
models under this campaign's identical settings. These are useful reference arms;
the fresh mixed control anchors recipe selection. Existing 20-question pilot
scores are not imported as matched evidence: this campaign excludes loss-validation
questions and uses approved tasks from its own frozen benchmark snapshot.

To test a retained checkpoint, first export it and then evaluate it with the same
`--checkpoint 150` flag. Its results get a separate label such as
`mixed_control__step150`. Optional recipes `mixed_recovery`, `mixed_trace_heavy`
and `mixed_rank32` are supported but never scheduled automatically. Set their
learning rate to the chosen value **before prepare** in a separate follow-up
campaign if the initial results justify a different recipe.

## Correctness and selection

`report` writes `report.md`, `comparison.json` and `review/blinded.csv` in the
campaign's Drive folder. Supported numeric answers use the benchmark's actual
rule cascade. Open-ended/undecidable answers stay blank for human review. Fill
`correct` with 1 for a fully correct answer or 0 otherwise, checking the explanation
as well as the final number against the supplied rubric; edit only `correct` and
`notes`. Numeric labels can also be corrected by the reviewer. Rerun report to
include grades. No judge API or similarity-based correctness score is used.

All initial runs must have their required results and completed Q&A grading.
Single-category arms diagnose data effects and cannot be the final recipe.
Mixed candidates are ordered by A successes, F successes, then Q&A correctness.
They must lose no more than one F pass or one correct Q&A answer relative to the
mixed control. Exact ties keep the control. Incomplete mixed candidates block a
recommendation. Screen and pilot results remain clearly labeled.

Preparation holds out K questions from gradient training, the fixed loss-validation
subsets, and the completed experiment's recorded training/validation IDs, checking
question groups as well. Too few independent approved questions is an error, not
permission to reuse contaminated questions. Rejected F/A tasks are excluded.

## Budgets, interruption and failures

The campaign target is 25 active-stage hours. Each stage prints its estimate and
remaining budget, and refuses to start if its estimate exceeds the remainder.
This ledger is an estimate of command wall time, not Colab billing: initial
dependency bootstrap and idle notebook time are not included. Tasks approaching
their time caps can exceed ordinary estimates. The four initial training arms,
exports and evaluations may require staging across several Colab sessions.

Training checks its budget at optimizer boundaries and saves a complete checkpoint
before pausing. Evaluations only start another episode if the remaining stage
budget can accommodate its cap and teardown. Completed tasks resume; infrastructure
errors retain artifacts and stop, while model errors and cap failures remain results.

After a dead runtime leaves `active-stage.lock`, run the `recover` command only
once the old stage has stopped. Its interrupted reserved budget remains charged.
Use `recover --run final` for the final-stage ledger. A failed smoke/preflight is
evidence to inspect, not something silently overwritten by rerunning commands.

## Final model and benchmark

```bash
python -m experiments.run finalize --campaign /path/to/settings.json
python -m experiments.run preflight --campaign /path/to/settings.json --run final
python -m experiments.run train --campaign /path/to/settings.json --run final --smoke
python -m experiments.run train --campaign /path/to/settings.json --run final
python -m experiments.run export --campaign /path/to/settings.json --run final
```

Finalize freezes the recommendation, seed, selected checkpoint's optimizer-step
duration, data and provenance. It does not train. Final training starts from the
original base, includes both categories using the chosen mixture, and preserves
validation/test boundaries. Its separate active-stage budget defaults to 6 hours;
set `--final-budget-hours` when freezing it to choose another amount.

Final export preserves the merged reference in runtime scratch and copies BF16,
Q8_0, Q5_K_M and Q4_K_M GGUF artifacts to Drive. `final/benchmark-handoff.json`
contains checksums, declared configuration IDs, sample counts and command templates
for the **existing full benchmark checkout**. Supply that benchmark machine's URL,
fresh output paths and approved test-task directory list there. The development
bundle intentionally contains no benchmark test tasks. BFCL, calibrated final
grading and efficiency measurement follow the existing benchmark workflow.

Allow at least 6 GiB free Drive space per active training run and 20 GiB for final
exports; exported pilot models additionally take about 4.4 GB each. Merge/conversion
needs at least 25 GiB free runtime disk. The runner checks these minima.

## Verification and rebuild

```bash
python -m unittest discover -s experiments/tests -v
python -m unittest discover -s training/tests -v
python -m experiments.build --bench ../grc-bench --release dataset/releases/qoherent_v3_2026-11-01.zip --output ../deliverables/experiments/nanbeige-recipe-experiments-v1.zip
```

The CPU suite covers masks/gradients, deterministic sampling, exact resume,
checkpoint retention, identity checks, budget stops, headless-runner orchestration,
review integrity and final recipe freezing. Real NF4 GPU training, model conversion
and headless task execution must still pass their Colab preflight/smoke stages.
