# Data and training policy

The [pipeline reference](../finetune/README.md#inputs-and-isolation) and
[record schema](../finetune/schemas/record.json) define accepted inputs.
The [synthetic examples](../examples/finetune/) are for installation checks only.

Use a new run directory for each reviewed recipe. Supply Q&A CSV/JSONL with
`question` and `answer`, and structured JSONL traces with `messages`, OpenAI-style
`tools` and explicit `assistant_loss_mask`. Trace masks supervise positive
assistant turns, including tool names/arguments. User, system and tool messages
remain context. This is QLoRA adapter training, not full-parameter training.

For the approved private release, use `--dataset /path/to/release --preset qoherent`.
Keep its train/validation/test files and paired metadata together. Supplied
splits and reserved benchmark IDs remain held out. The Qoherent preset preserves
benchmark exclusions and the cl100k 4,096-token tool-output policy. Optional
recovery training stays separate from core data; do not concatenate it silently.
All eligible core data means the approved training split, never held-out data.

Without supplied splits, connected duplicate/group components are assigned
reproducibly to train/validation. Curate `group_id` and benchmark reservations:
exact duplicate checking cannot establish semantic independence. Review every
quarantine, exclusion, duplicate, capped output and over-context record. Whole
conversations over context are excluded rather than silently truncated.

Review `config.yaml` before `prepare`, then inspect `prepared/report.json` and
`prepared/review.jsonl`. Acknowledge with `accept --reviewed` after inspection.
Create a new project when input/model/template/context changes. For actual
training omit the two-step helper and review epoch/update, budget and validation
settings explicitly. More data or lower loss does not by itself imply better
benchmark performance.

Private releases, raw answers, recovery traces and snapshots are not distributed
through this public repository. Obtain authorized access from the data owner.
The older canonical release-building workflow is in [data/](../data/README.md);
its directory assumptions are described in [historical workflows](historical-workflows.md).
