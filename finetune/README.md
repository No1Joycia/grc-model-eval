# Reusable Q&A + trace fine-tuning

**Experimental preview.** CPU acceptance tests are separate from real GPU
qualification. See the validation record and handoff report for tested paths and
remaining limitations; a short functionality test does not establish model quality. Existing
Nanbeige/North experiments continue to use their frozen scripts.

Use a prepared Qoherent release or your own Q&A and structured tool traces. The
same engine drives the [guided notebook](../colab/finetune_models.ipynb) and CLI.
Training supports one Linux NVIDIA GPU; Windows/macOS support preparation and
inspection. No VM provisioning, automatic hibernation or benchmark installation.

For a complete checkout-based synthetic pilot, use the [teammate quickstart](../docs/quickstart.md).
See the [qualification matrix](../reports/pipeline-validation/README.md) for measured GPU coverage.

## First run

From a copy of this repository, Python 3.11 or later:

```bash
python -m pip install . uv==0.9.17
qoherent-ft doctor
qoherent-ft models
qoherent-ft init --model qwen3-4b --qna questions.csv --traces traces.jsonl --out runs/demo
qoherent-ft plan runs/demo
qoherent-ft setup --model qwen3-4b
qoherent-ft prepare runs/demo
```

Review `runs/demo/prepared/report.json` and `review.jsonl`. They show quarantined
rows, policy exclusions, duplicates, capped tool outputs and over-context whole
conversations. A serializer/template mismatch blocks preparation. If any data was
excluded or transformed, explicitly acknowledge the reviewed report:

```bash
qoherent-ft accept runs/demo --reviewed
```

Review `config.yaml` **before preparation**: context, system prompt, exclusions,
validation grouping. Training defaults are one epoch, microbatch 1, accumulation 8,
rank 16/alpha 32/dropout .05. All eligible records appear once per epoch by default;
the final partial accumulation group uses its actual size. `trace_fraction` is an
optional explicit resampling override. Choose `epochs` OR `max_steps`.

On the intended NVIDIA host, after approving GPU use:

```bash
qoherent-ft setup --model qwen3-4b --gpu
qoherent-ft check runs/demo
qoherent-ft train runs/demo
qoherent-ft status runs/demo
qoherent-ft export runs/demo --format hf
qoherent-ft probe runs/demo
```

`check` loads the actual pinned 4-bit model and tests a backward/optimizer update at
the requested full context, finite gradients, adapter changes, and adapter
save/reload. It consumes GPU time. It never starts training. A passing check must
match data, recipe, hardware and software and be under 24 hours old. Insufficient
memory stops with an explanation; settings are never reduced silently.

The notebook defaults GPU checks, full training and export **off**. Review and
enable each action deliberately. A profile is a reproducible starting recipe,
not evidence of the best model or good benchmark performance.

## Inputs and isolation

Q&A CSV/JSONL accepts `id` (optional), `question`, `answer`, plus optional
`group_id`, `split`, `question_id`. Structured JSONL accepts `id`, `messages`,
`tools`, `group_id`, `split`, and `assistant_loss_mask` (required for traces).
See [record schema](schemas/record.json). Tools use OpenAI function schemas;
tool-call arguments may be objects or JSON object strings. Every call must have
one paired result before the next user/assistant turn.

Only positive assistant turns contribute loss. User/system/tool messages and
masked failed attempts remain context. Tool names and arguments are supervised
when their assistant turn is positive. North preserves visible tool plans in its
native `tool_plan` field. Native template rendering and token offsets determine
labels; separately tokenized prefixes are never used.

With an existing release:

```bash
qoherent-ft init --model nanbeige-3b --dataset /data/qoherent_v3 --preset qoherent --out runs/nano
```

Release folders contain `{train,validation,test}.jsonl` and paired
`metadata/{split}.jsonl`. Optional recovery folders are not imported. The Qoherent
preset freezes benchmark exclusions/canary and the benchmark's cl100k 4096-token
tool-output policy. Reserved question IDs are loaded from the release. Recovery
training rows in custom inputs are excluded unless their provenance is explicitly
curated as a separate core dataset/experiment. Supplied heldout recovery examples
remain validation/test diagnostics with their original masks.

Supplied splits are preserved. Without splits, connected duplicate/group
components are assigned deterministically to approximately 90/10 train/validation
using seed 42. Explicit test/reserved data never trains. Conflicting groups,
IDs, duplicate masks or benchmark canaries block preparation. Exact matching
does not establish semantic independence: curate `group_id` and reservations.
Whole over-context conversations are excluded, not silently truncated/chunked.

Preparation streams records into SQLite and stores encoded rows plus byte offsets
on disk. Scheduling keeps IDs in memory, not the full corpus. Originals stay at
their source; prepared records and backups contain private training content.

## Profiles and runtime setup

| Profile | Adapter targets | Compute | Notes |
|---|---|---|---|
| `nanbeige-3b` | attention + MLP | FP16 | audited native template/loop config |
| `north-mini-code` | attention only | BF16 | explicit NF4 packed MoE experts; 80 GB class GPU |
| `qwen3-4b` | attention + MLP | BF16 | native tools, thinking disabled |
| `qwen3-8b` | attention + MLP | BF16 | native tools, thinking disabled |
| `llama31-8b` | attention + MLP | BF16 | gated HF access; native JSON tools |

All are **experimental**. `models` prints exact checkpoint revisions and resource
estimates. Minimum VRAM is a screening floor; the measured check determines fit.
Host RAM and disk must also fit the original base during export, especially North.
Accept model licenses and configure `HF_TOKEN`/`hf auth login` on the machine for
gated/private access. Never place tokens in configuration, notebook or exports.

Core installation has no Torch dependency. `setup` uses uv and Python 3.11 for
Nanbeige or 3.12 for modern profiles, with separate CPU/tokenizer and GPU runtime
locks. CUDA dependencies are Linux x86_64. Set `QOHERENT_FT_CACHE` for runtime disk
and `HF_HOME` for model downloads. Keep those caches off slow mounted Drive.

## Checkpoints, backups and interrupted machines

An initial step-0 checkpoint is saved before updates. Subsequent checkpoints
commit atomically every 25 optimizer steps or 15 minutes, at epoch boundaries
and completion. They include adapter, optimizer, scheduler, scaler,
RNG and epoch/cursor. Latest two plus best validation checkpoint are retained.
Validation samples up to 64 records per present category; selection uses the mean
of category losses. Without validation, export selects the last checkpoint. This
is a training diagnostic, not a quality benchmark.

Set `storage.remote` before the run to a dedicated configured rclone destination,
e.g. `qoherent-drive:grc-finetune/pipeline-backups/run-name` or an S3 remote. A
remote name is not a credential. For an already mounted Colab Drive,
`:local:/content/drive/MyDrive/grc-finetune/pipeline-backups/run-name` also works;
install the rclone executable first. The pipeline verifies copied bytes before
publishing each immutable snapshot's completion marker. Backups include the
exact pipeline source for fresh-machine recovery and completed HF/GGUF exports,
not rclone/HF credentials. Export automatically backs up when a remote is configured.
Backup staging uses the run's filesystem, so allow disk space for a full copy.

`execution.interruptible: true` requires a working verified remote before training.
Backup failure stops the loop. Work since the latest verified snapshot can be
lost on sudden instance termination. Remote snapshots accumulate; prune them
manually after confirming a final handoff. Use a private destination.

```bash
qoherent-ft backup runs/demo
# Save the exact snapshot path printed above.
qoherent-ft restore --remote 'remote:path/snapshots/<snapshot>' --out runs/restored
python -m pip install runs/restored/pipeline-code
qoherent-ft setup --model qwen3-4b --gpu
qoherent-ft check runs/restored
qoherent-ft train runs/restored --resume
```

Restore only your own trusted backups: optimizer checkpoints use Torch's Python
serialization. File hashes detect corruption, not a maliciously replaced backup.
Changed data/model/template/recipe/code/software requires a new run. A hardware
change requires `execution.allow_hardware_change: true` plus fresh preflight.
The original start timestamp and runtime allowance carry forward across attempts,
including downtime; resume never resets the clock. `max_hours` is a process
allowance, not a billing limit. The VM keeps charging until you manage it yourself.
No automatic hibernation is configured.

## Export and evaluation handoff

HF export merges the selected adapter into the **original unquantized base** and
includes the native tokenizer/template, inference settings, provenance and hashes.
Nanbeige's original physical-layer config is restored to prevent double expansion.
No raw dataset, answer mappings or credentials are included in the handoff.

GGUF export uses the same fresh-base merge, then a pinned llama.cpp source checkout
and matching quantizer (b12020 / `0ec4027a2`):

```bash
qoherent-ft export runs/demo --format gguf --quant Q8_0 \
  --llama-source /opt/llama.cpp --quantizer /opt/llama.cpp/build/bin/llama-quantize
```

Install its separate pinned CPU converter runtime first with
`qoherent-ft setup --model qwen3-4b --converter`. This keeps converter
dependencies out of training. The pipeline does not download an arbitrary
converter or silently change versions.
Q4_K_M is also available. GGUF generation/reload and native tool parsing must be
qualified with the teammate's pinned llama-server environment.

`probe` reloads an HF export and generates a synthetic tool-use response without
executing tools. It parses native call syntax and validates arguments against the
tool schema, failing on incomplete or invalid calls. It is not an accuracy score;
still qualify the target server's parser. Hand the model plus inference/provenance files to the
existing teammate evaluation pipeline for full Q&A/functional/agent evaluation.

For a recipient who has only the HF export directory, use
`qoherent-ft verify-export /path/to/export-hf` after installing the appropriate
GPU runtime. It verifies artifact hashes and pinned profile settings, reloads
the weights and checks a synthetic `echo(text="READY")` call. The private
training project is not needed. Incorrect arguments and malformed calls fail.
This domain-neutral check is separate from knowledge or agent performance.

## Qualification before stable support

Run CPU tests with `python -m unittest discover -s finetune/tests -v`.
Set `QOHERENT_FT_SCALE_TEST=1` for the 100,000-record ingestion check. Native tokenizer
tests use local pinned tokenizer folders and never download weights.

Before marking each profile supported: authorize a separate GPU session, run its
full preflight and short train, interrupt/resume on a fresh host, compare adapters,
merge/export/reload, inspect valid tool calls in the target runtime, then have a
teammate follow the notebook without assistance. Llama additionally needs licensed
checkpoint access. This work is not charged to the current NMC experiment by
default. See [approved scope](SPEC.md) and [validation record](VALIDATION.md).

## Audited source provenance

`assets/nanbeige42.jinja`, `backends/north.py`, runtime dependency locks, schema and
`toolcap.py` are isolated copies of the existing repository/frozen final-round-v1.1
primitives. No historical worker or bundle is imported or changed. Extending to a
new architecture requires a pinned profile, native mask/serialization tests,
quantization/loss/export review and separate GPU qualification.
