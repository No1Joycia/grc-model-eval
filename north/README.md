> Historical workflow. For new teammate runs use the [current quickstart](../docs/quickstart.md); see the [workflow map](../docs/historical-workflows.md) for this directory's role. Original run instructions and assumptions are retained below.

# North-Mini-Code pilot â€” preparation, then a measured GPU check

Prepared 8 December 2026. This is a new development campaign. Existing Nanbeige
weights, results, source ZIPs, installed benchmark and review worksheets remain
unchanged. No command creates/resumes cloud resources or runs test-split tasks.

## What we are testing

One mixed Q&A + tool-trace pilot: 307 optimizer steps, accumulation 8, seed 42,
learning rate 5e-5, rank 16, alpha 32, dropout .05, 16,384-token training context.
The source conversation cohort/order and 20 K / 10 F / 6 A development tasks are
frozen from Nanbeige's mixed-gentle experiment. North is retokenized with its own
native template. Existing visible plans accompanying tool calls are preserved
in North's native tool-plan field. Whole conversations over context are reported and excluded;
the runner refuses excessive exclusions or inadequate loss-validation coverage.
Input/supervised token exposure is recorded, so equal steps are not presented as
equal compute or token exposure.

Full CPU preparation passed with all 2,456 training conversations and all 128
loss-validation conversations retained: 11,842,195 input tokens and 1,542,197
supervised tokens over the training schedule. The validated encoded inputs and
tokenizer are included in the upload package to save paid setup time. Periodic
loss validation chooses the best saved checkpoint; all step checkpoints remain
available for audit/resumption.

**Adapter placement is an explicit difference:** this first North pilot uses
attention-only LoRA. Nanbeige adapted attention and MLP projections. North's
packed MoE experts are frozen and explicitly NF4-quantized, including a routed
output check against their BF16 implementation. Generic bitsandbytes loading
alone leaves those 3D expert tensors unquantized. Adapters do not train experts
or routers. This is a bounded feasibility/benefit experiment, not a conclusion
about North's best possible adapter placement.

Within North, base and SFT use the SAME settings: original revision pinned in
config.json; Q8_0; llama.cpp b12020; native template with reasoning enabled;
temperature 1, top_p .95; 64K serving context; one slot; K answer cap 16K. F/A
retain the existing benchmark's caps, tools, sandbox, grader and agent commit.
K uses the benchmark's frozen Tier-K answer prompt and rule cascade; open
answers await human rubric grading rather than an uncalibrated judge.
These scores cannot be pooled directly with the earlier short-answer,
no-thinking Nanbeige development campaign. Final selection requires a common
declared evaluation configuration and the existing final benchmark process.

The previous Nanbeige Q&A worksheet still has 101 human labels pending. Complete
that separately before declaring a winning recipe or selecting final models.

## Local validation versus GPU validation

The package is prepared and CPU-tested. Real A100 NF4 loading, the 16K backward
and optimizer step, adapter reload, BF16 merge, Q8 conversion and GRC-Agent model
smokes must still pass on the actual VM. `checks` runs these checks and STOPS.
It never launches the 307-step pilot. Review its timings, memory, disk and credit
before giving the separate `pilot --execute` command.

The complete Linux Python 3.12 / CUDA 12.8 dependency resolution is recorded in
`requirements-linux.lock`. Local numerical checks use PyTorch 2.9.1's CPU build;
the VM installs that release's CUDA 12.8 build in a separate environment.

## Disk layout â€” check this immediately after resuming

North needs a much larger working disk than Nanbeige. Use the existing mounted
large VM disk, not the 100 GB root disk. This package never formats or resizes a
disk. Check `df -hT / /content /ephemeral` and `findmnt /ephemeral` first.

For a shared results/scratch disk the runner requires 560 GiB free initially.
With separate disks, it requires 100 GiB results and 360 GiB scratch initially,
then checks space before each export. If insufficient, stop before downloads;
review reclaimable caches or a larger volume. Do not delete original results.

If `/ephemeral` is the existing correctly mounted large disk, the following
creates a NEW campaign directory and exposes results under `/content` so the
headless harness sees them. Inspect paths/mounts before running:

```bash
sudo mkdir -p /ephemeral/qoherent-north-results /ephemeral/qoherent-north-v1 /content/north-results
sudo mount --bind /ephemeral/qoherent-north-results /content/north-results
```

Results in this example are on EPHEMERAL storage. They survive only through the
verified Drive backup, not through a promise that hibernation preserves disks.
Every top-level stage attempts `rclone copy` and `rclone check --one-way`, including
failed stages. Never hibernate/delete while the backup is failing. A persistent
data volume may instead be bound to `/content/north-results`.

## Deployment after the VM is resumed

Copy the ZIP from your laptop to `ubuntu@PUBLIC_IP`, inspect its SHA256 against
the adjacent JSON receipt, then unpack to `/content/north-pilot-v1.5`. Do not unpack
over the Nanbeige source tree. The ZIP contains the frozen v3 dataset, repaired
benchmark snapshot with dev review decisions, source cohort/selection, pinned
template, launcher, workers and tests; credentials and weights are excluded.

```bash
sudo mkdir -p /content/north-pilot-v1.5
sudo python3 -m zipfile -e ~/north-mini-code-pilot-v1.5.zip /content/north-pilot-v1.5
cd /content/north-pilot-v1.5
sudo chmod 755 benchmark/grc-bench-colab/gb
qnorth() { sudo env PYTHONPATH=/content/north-pilot-v1.5 /opt/qoherent/bootstrap/bin/python -u -m north.runner "$@"; }
qnorth plan
```

The existing VM must retain its completed repaired Nanbeige campaign, installed
Ubuntu 26.04 GRC harness, authorized rclone configuration and bootstrap Python/uv.
The launcher verifies the parent campaign and installed snapshot. It installs
North training in `/opt/qoherent/north-training-v1`, preserving Nanbeige's venv.

Start a NEW allowance for this resumed rental interval using the balance now
shown by Hyperstack (reported approximately US$80), its actual combined hourly
rate, and elapsed hours since the VM resumed. The US$15 reserve leaves at most
US$65 for this session. The default elapsed ceiling is 36h, with a 40h maximum.

```bash
qnorth session --balance 80 --rate ACTUAL_USD_PER_HOUR --elapsed-hours HOURS_SINCE_RESUME
qnorth setup
tmux new -s north-checks
# Repeat the qnorth function definition inside this shell, then:
qnorth checks
```

Disconnect tmux with Ctrl+B then D. Reconnect with `tmux attach -t north-checks`.
Inspect `qnorth status`, result logs, `checks-passed.json`, `feasibility/complete.json`
and `backup-ok.json`. Do not reset the timer by rerunning `session`. It counts
idle time too and is an estimate, not Hyperstack's authoritative balance.

## Full pilot â€” only after reviewing the checks

```bash
qnorth pilot            # plan only
qnorth pilot --execute  # separate, explicit full-run command
```

This evaluates the unchanged North baseline on the frozen dev set, trains the
single mixed pilot, exports its Q8 model, evaluates SFT on the same dev set, and
writes the comparison plus a new blinded Q&A worksheet. Partial evaluation
resumes per task. Training resumes from verified optimizer/RNG checkpoints.
Incomplete/corrupted checkpoints or changed source/settings stop the runner.
No recipe grid, optional training, preference optimization, final benchmark or
final model training is automatically added.

Outputs in Drive:
`grc-finetune/hyperstack-runs/north-hs-pilot-01/campaign/`

Important outputs: `RESULTS.txt`, `comparison.json`, `review/blinded.csv`,
per-task episodes/answers, loss/exposure/memory/timing records, attention adapter,
and `models/sft/North-Q8_0.gguf` with its checksum manifest. Base/smoke Q8 artifacts
are retained locally; their checksum/rebuild manifests are backed up, and their
rebuildable Q8 bytes are explicitly excluded in backup-ok.json. Unique adapters,
results and the SFT Q8 export are included. BF16 merged and intermediate conversion files are scratch;
they can be reconstructed from the pinned base and verified adapter.

The process stops on an error or time allowance. It does NOT hibernate, and GPU
billing continues after completion/failure. After verified backup, hibernate
manually in Hyperstack, as agreed. Closing your laptop is safe only while the
process is running remotely inside tmux.
