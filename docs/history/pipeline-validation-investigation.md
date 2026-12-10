# Validation record â€” 9 December 2026

Status: **CPU-tested experimental preview. No real GPU qualification claimed.**

## GPU recovery investigation and correction

The first GPU qualification stopped at the trajectory comparison. The reference
and interrupted runs already had different LoRA B weights before interruption,
despite equal first-step scalar losses and equal saved RNG/scheduler/scaler state.
Controlled diagnostics on the pinned A100 runtime produced bitwise-equal
independent updates and bitwise-equal four-step uninterrupted/resumed adapters
when deterministic algorithms were enabled. Disabling that flag reproduced
the initial divergence while holding other diagnostic settings fixed.

The pipeline now enforces strict deterministic algorithms in preflight and
training and supplies the CUDA workspace policy before worker startup. That
policy is fingerprinted through code identity and recorded/checked in preflight,
run, checkpoint and export evidence. Unsupported nondeterministic operations
fail explicitly. Existing preview runs require their backed-up original code;
the corrected package requires a new preparation/qualification namespace.
The full Drive recovery passed a bitwise adapter comparison. The completed
Nanbeige export was also verified by the updated standalone HF echo checker and
the pinned GGUF server; final backup and Qwen qualification are recorded in the
separate handoff report. The original free-generation frequency-query probe
produced a malformed call; its failure is retained. A simple echo diagnostic
passed. The new domain-neutral checker validates functionality and exact
arguments rather than requiring domain knowledge from a tiny engineering run.
It does not convert that earlier model-output failure into a benchmark pass.

## Second review

**39 local tests pass together**, including 100,000-record ingestion (about 37
seconds for the full suite). The revised wheel was installed into a clean
controller environment outside the repository. Its actual CLI prepared ten
synthetic examples using the isolated tokenizer runtime, then completed a real
rclone **local-backend** backup/restore with matching prepared-manifest identity.
The Windows sandbox could not launch the rclone shim, so that local integration
check ran outside the sandbox. No Drive connection, model-weight download or GPU
was used. This does not qualify remote-provider or GPU behavior.

The local regression suite now covers the defects found during review:

- Installed-wheel backups use packaged build metadata; they no longer depend on
  a repository-level pyproject.toml being present beside site-packages.
- Workers load only the pipeline package through isolated Python startup. The
  controller's Colab site-packages/PYTHONPATH can no longer override the pinned
  runtime's Torch/Transformers. A poisoned-dependency regression checks isolation.
- Complete HF/GGUF exports are checked and included in remote backups. Export
  triggers backup when configured, with staging on the run filesystem.
- The probe explicitly handles Transformers' native BatchEncoding and passes its
  input IDs and attention mask to generation. A CPU tokenizer/model-double test
  exercises that call and validates the generated native tool response.
- The pinned quantizer does not support `--version`. Export now uses its supported
  dry-run path against an intentionally missing input to inspect build identity,
  and records the quantizer checksum. Real conversion remains unqualified.
- Initial step-0 checkpoints protect the first update interval. CPU training with
  a real optimizer, scheduler and RNG is interrupted after checkpoint 2, resumed,
  and compared against an uninterrupted run: final adapter tensors match exactly.
  CUDA/model loading are replaced in that test; it does not qualify GPU training.
- Resume removes metrics for uncommitted updates. Scheduling is reused within
  each epoch rather than rebuilding the full shuffled ID list for every step.
- A configured interruptible backup destination is checked again before loading
  the training model. Worker timeout/cancellation terminates its Linux process
  group, including child tools. Process-group behavior has a mocked regression
  test here; a live Linux interruption test is still required.
- Malformed message/call shapes are quarantined. Tool traces cannot bypass loss
  masks by arriving through the Q&A input. Empty positive assistant messages and
  boolean numeric overrides are rejected. Metadata row numbers count records,
  independently of blank lines.
- Native tool parsing rejects partial blocks and missing North call IDs, and
  preserves numeric-looking string arguments in Nanbeige's XML syntax.
- GGUF handoffs retain separate native tokenizer/template files. North merge
  explicitly selects its audited eager expert implementation without hub kernels.

Real Qoherent ingestion was repeated: 3,250 records, zero quarantined, 78 training
exclusions, 2,524 eligible training records, and all validation/test records retained.

Code fingerprints deliberately change with these fixes. Earlier preview prepared
runs need a new project/preparation; the independent frozen NMC job is unaffected.

## Original implementation checks

- 24 acceptance tests pass together, including the 100,000-record ingestion case
  (`QOHERENT_FT_SCALE_TEST=1 python -m unittest discover -s finetune/tests -v`).
  Combined run: about 33 seconds. Earlier isolated 100k run: about 23 seconds.
- Native Q&A/tool serialization and failed-attempt mask checks pass with pinned
  local Nanbeige, North, Qwen3-4B and Qwen3-8B tokenizers. North labels/input IDs
  match the existing audited encoder exactly.
- Fresh isolated tokenizer-only Python 3.11 / Transformers 4.45.1 environment
  successfully exercises Nanbeige. Fresh Python 3.12 / pinned Transformers 5.28
  environment exercises North and Qwen native serializers and complete preparation.
  Neither CPU runtime has Torch installed. Nanbeige's protobuf dependency is pinned.
- Chunked supervised CE matches full-logit CE and parameter gradients on a small
  deterministic CPU model. This is a mathematical check, not model GPU qualification.
- Split/group/duplicate conflicts, same-ID changes, reserved items, canaries,
  malformed records, tool pairing, native call parsing and schema validation,
  exact once-per-epoch sampling, context exclusion, exclusion acknowledgment,
  corrupted/incomplete checkpoints and carried-forward execution budgets are tested.
- Backup tests simulate successful rclone copies and byte checks, a failed check
  with no published completion marker, and restore into a fresh project directory.
  Live provider recovery has not been tested. Restore requires fresh preflight.
- The real Qoherent release ingests 3,250 records in about 7 seconds with no
  quarantined rows and exactly 78 benchmark-related **training** exclusions.
  Remaining: 1,324 Q&A + 1,200 traces in train, all 379 validation and 269 test
  records preserved. Context-length filtering happens later per model. Recovery
  training remains separate; heldout recovery examples retain original masks.
- Actual CLI init/preparation with synthetic questions succeeds through the
  isolated CPU worker. The lightweight `doctor` path does not import Torch.
- All Python files and notebook code cells compile. GPU/preflight/train/export
  notebook switches default false. Package wheel builds and repository whitespace
  checks pass.
- Separate CPU converter lock resolves at exact llama.cpp commit
  `0ec4027a2a0183de87c007069adddc06e665f7de`, with the audited modern North tokenizer
  override. Converter installation/execution still needs Linux qualification.

Local evidence and synthetic demo artifacts are under
`E:/Qoherent/analysis/pipeline-validation-2026-12-09/`; private dataset ingestion
indices stay local. No existing VM service, historical worker or frozen bundle
was changed for this implementation.

## Required before stable/team release

For each of the five profiles, in a separately authorized GPU session:

1. Install the isolated Linux CUDA environment; verify license/HF access.
2. Run native serialization checks and full-context optimizer preflight.
3. Short real training; verify finite loss, adapter changes and complete checkpoints.
4. Interrupt, back up, restore on a fresh host and compare continuation behavior.
5. Fresh-base merge; HF reload/generation; native synthetic tool-call validation.
6. GGUF conversion and reload with pinned llama-server; verify tool parsing.
7. Teammate follows notebook from a fresh environment, then runs the existing full
   evaluation benchmark to assess quality.

Llama's gated tokenizer/model has not been accessed or CPU-tested here. All five
training profiles, GPU optimizer/reload behavior, live remote recovery, full-model
merge, generated tool responses and GGUF artifacts remain unqualified by this
new pipeline. Tests do not establish best model quality or guarantee GPU fit.

The independent running NMC experiment's credit is not used for these tests.
