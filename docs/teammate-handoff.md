# What to send a teammate

Send the repository branch link and identify which task they are doing. The
training-pipeline pilot and final-model benchmark are separate handoffs.
The code is pushed to **`handoff/qoherent-v1`**, with review in
[PR #1](https://github.com/No1Joycia/grc-model-eval/pull/1); it is not merged to main.
Have the teammate record `git rev-parse HEAD` before starting.

## A. Reusable training-pipeline pilot

Send:

1. The [handoff branch](https://github.com/No1Joycia/grc-model-eval/tree/handoff/qoherent-v1).
2. The [two-step quickstart](quickstart.md), with Qwen3-4B as its default smoke profile.
3. The [qualification matrix](../reports/pipeline-validation/README.md), so the
   pilot's tested scope and remaining limits are explicit.

No separate notebook, ZIP, model weight folder or private training dataset is
needed for this synthetic pilot. The repository contains the example Q&A,
traces, recipe helper and notebook. Setup downloads the pinned public base model
and runtimes. The optional old ZIP is an alternative distribution with its own
instructions; do not mix its paths with the repository quickstart.

They need Linux x86_64, Python 3.11+, internet access, a compatible NVIDIA driver,
an approved GPU and local SSD. Engineering GPU coverage used an A100 80 GB.
Allow approximately 100 GB free scratch disk. The Qwen HF export check requires
20 GiB available host RAM. Backups are optional for a non-interruptible pilot;
if enabled, the teammate must configure their own private remote/credentials.

Ask them to return the Git commit, OS/GPU/driver, executed commands and any errors,
plus `prepared/report.json`, `check.json`, `result.json`,
`export-hf/checksums.json` and `export-hf/probe.json`. For the synthetic pilot these
reports contain no proprietary training examples. A successful probe reports
`valid_native_tool_call: true`. This is installation/functionality validation,
not evidence of model quality. They should stop/hibernate rental compute after
completion or when no further work is needed.

## B. Full evaluation of final Nanbeige

Send:

1. The same branch link and [evaluation handoff](evaluation-handoff.md).
2. The [final model folder](https://drive.google.com/drive/folders/1rzlRsBJUPHpE8hT54pe0__cS1CxhUd2c),
   with Viewer access for that teammate. The starting file is **`Nanbeige-Q8_0.gguf`**.
3. The [artifact manifest](../models/final-nanbeige/manifest.json), which contains
   exact filenames, sizes, checksums and provenance.

They also need their existing full benchmark/agent/sandbox setup and its approved
baseline protocol. Run the repository's checksum verifier before starting the
pinned CUDA server. The merged GGUF needs no training adapter, private dataset
or original base weights. Q4 is optional and must be reported as a separate
quantization comparison. Do not send a synthetic smoke model as the final model.

Ask for aggregate task results, graded knowledge results, failures and the
complete declared protocol: model hash, repo/benchmark/agent revisions, settings,
caps and hardware. Raw benchmark answers/episodes remain in approved private
storage. Full evaluation and knowledge grading are still pending.

## C. Later training with the actual Qoherent release

In addition to the repository, arrange authorized access to the approved private
release and its paired split metadata. Follow the [data policy](data.md); keep
held-out data and optional recovery training separate. That release is not needed
for either the synthetic pilot or evaluation of the merged final model.
