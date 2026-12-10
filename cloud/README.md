> Historical workflow. For new teammate runs use the [current quickstart](../docs/quickstart.md); see the [workflow map](../docs/historical-workflows.md) for this directory's role. Original run instructions and assumptions are retained below.

# Hyperstack runner for the existing Nanbeige campaign

This is an external Linux launcher around the **unchanged** recipe package used
for the completed November 30 training runs. It creates no cloud resources and
never writes into the original Drive campaign. North Mini Code and optional
recipes are not launched by this package.

Local tests cover transfers, source integrity, command routing and budget math.
Actual Hyperstack setup, A100 training and private-repository authentication still
require the VM smoke check. This package has not completed a live Hyperstack run.

## Before deploying (no GPU charges yet)

1. Keep the funded Hyperstack account; the reported balance is **US$120**.
2. Configure an SSH key for the VM on your laptop. Keep the private key locally;
   import only its public key into Hyperstack.
3. Install rclone and configure a Google Drive remote named `qoherent-drive` for
   the professional account containing `grc-finetune`. Use your own OAuth client
   ID as recommended by current rclone documentation. Its headless authorization
   procedure lets you authenticate in your laptop's browser. Never paste tokens
   into chat. See https://rclone.org/drive/ and https://rclone.org/remote_setup/.
4. Confirm you can clone the private `qoherent/grc-agent` repository, and that
   commit `6c98128` is present. Authenticate through your normal GitHub SSH/HTTPS
   setup. We will copy this authorized checkout into the pinned environment;
   credentials are not copied into the benchmark's root filesystem.
5. Upload the runner ZIP and arrange secure transfer of your rclone configuration
   and authorized agent checkout once the VM exists. No models need uploading
   from your laptop; they will be copied from Drive.

## VM selection

Use on-demand **1x A100 80GB PCIe**, `CANADA-1` if in stock, with **Ubuntu Server
24.04 LTS R570 CUDA 12.8**. The advertised configuration includes 120 GB host RAM,
100 GB root disk and 750 GB ephemeral disk. Enable SSH and a public IP.

Use the root disk for campaign checkpoints/results. Ephemeral storage is suitable
only for replaceable caches and scratch conversion data. No automatic mount or
disk reformatting is performed. Check free space before starting, especially
before any later North Mini Code work. Root disk capacity may need revisiting.

The current planning rate is US$1.40/h plus approximately US$0.00672/h public IP.
Enter the actual total rate shown by Hyperstack when starting the timer. The
runner permits at most 70 elapsed rental hours and US$100 estimated resource cost,
leaving at least US$20 of reported credit for other charges. This is an estimate,
not a provider-enforced spending limit. It cannot see other VMs or volumes.

## First session

Connect as `ubuntu`, unpack the runner ZIP into `~/qoherent-hyperstack`, and enter
that directory. A laptop command such as `scp -i KEY runner.zip ubuntu@VM_IP:~/`
can transfer it. The commands below are for the **remote Ubuntu terminal**.

Start the timer immediately; account for time already spent since VM activation:

```bash
sudo python3 runner.py rental-start --elapsed-hours 0.1
sudo bash bootstrap.sh
```

Do not rerun `rental-start` to reset the clock. For a replacement VM use a new
`--session` value and include previous spending in the new remaining allowance.
The initial defaults are for the first rental only, not a fresh US$100 per VM.

Put your authorized rclone configuration on the VM at a private location such as
`/home/ubuntu/.config/rclone/rclone.conf`, mode 600. Confirm Drive access as the
Ubuntu user. Place your authorized GRC-Agent checkout at `/home/ubuntu/grc-agent`.
Do not add either credential file or private key to this package or Drive outputs.

Define a convenience function (repeat it after reconnecting):

```bash
QO_RUNNER_DIR="$PWD"
qrun() {
  sudo /opt/qoherent/bootstrap/bin/python "$QO_RUNNER_DIR/runner.py" \
    --session nanbeige-hs-01 \
    --rclone-config /home/ubuntu/.config/rclone/rclone.conf "$@"
}
qrun fetch
sudo bash install_training.sh
qrun doctor
qrun harness --agent-source /home/ubuntu/grc-agent
qrun backup
```

`fetch` can retry an interrupted initial download in the same session. After a
successful import it refuses to overwrite local results. For a **replacement VM**,
use a new session and `qrun fetch --restore-session PREVIOUS_SESSION` to restore
its verified backup after copying the original inputs. Keep the original logical
`/content` paths as real directories/bind mounts, not symlinks: frozen identities
and recorded checkpoint paths depend on them.

The bootstrap creates Python 3.12 for the host/namespace helper and Python 3.11
for training. Do not activate the training venv in the host shell. Every stage
selects its interpreter explicitly. The GRC harness retains its own pinned
Python/environment inside Ubuntu 26.04. Setup fails if that environment cannot
pass its pins, catalog, golden-fixture and sandbox checks. No compatibility
fallback or benchmark-setting changes are allowed.

## Run one stage at a time

Use `tmux new -s qoherent` before a long stage; define `qrun` in that shell.
Disconnect with Ctrl+B then D; reconnect using `tmux attach -t qoherent`.
The stage prints a heartbeat and a path for `tail -f` detailed progress.

```bash
qrun status
qrun stage export --run mixed_gentle

qrun stage preflight --run qna_only
qrun stage train --run qna_only --smoke
qrun stage train --run qna_only
qrun stage export --run qna_only

qrun stage preflight --run traces_only
qrun stage train --run traces_only --smoke
qrun stage train --run traces_only
qrun stage export --run traces_only

qrun stage evaluate --run mixed_control --mode smoke
qrun stage evaluate --run mixed_control --mode pilot
qrun stage evaluate --run mixed_gentle --mode smoke
qrun stage evaluate --run mixed_gentle --mode pilot
qrun stage evaluate --run qna_only --mode screen
qrun stage evaluate --run traces_only --mode screen
qrun stage evaluate --run base --mode pilot
qrun stage evaluate --run current --mode pilot
qrun stage report
```

These are examples to execute individually, not a script to paste as one block.
Do not retrain the completed control/gentle runs. SHA256 checks must pass before
reusing them. The older execution pilot uses a different benchmark snapshot;
its scores cannot replace matched base/current evaluations in this campaign.
The pinned invalid-graph behavior (D13) remains unchanged.

All stage output goes to the existing local campaign tree. Each stage, including
a failed one, attempts a checksum-checked backup to a **new** Drive location:
`grc-finetune/hyperstack-runs/nanbeige-hs-01/`. Transfer uses `rclone copy`, never
`sync`; it does not delete Drive files. Backup failure is an error, and means the
VM/disks must remain available until data is recovered. Do not run manual training
commands concurrently with the runner. A global runner lock prevents parallel
runner stages but cannot lock commands launched outside it.

Interrupted training resumes through the existing verified-checkpoint logic.
After a dead session leaves a campaign stage lock, inspect it and verify the old
process is gone, then explicitly use `qrun stage recover`. Recovery is never
automatic. An initial training failure before any verified checkpoint needs
inspection; the runner does not delete partial experiments or rewrite provenance.

The frozen original campaign retains its own 25-hour active-stage ledger; about
18.74 hours remained at the Drive audit. It is separate from the rental clock.
If that ledger refuses another stage, stop and plan an explicit derived follow-up
campaign; do not change frozen settings to bypass it.

## Reviewing and ending the paid session

### Overnight queue

After doctor, harness, and the first model smoke checks have passed in the live
VM, run this inside tmux:

```bash
qrun overnight
qrun overnight --execute
```

The first command prints the plan. The second exports gentle, smoke-checks both
completed candidates, trains/exports the two missing diagnostic recipes, runs
matched base/current/control/gentle pilots and diagnostic screens, and writes the
report. It stops on errors or a budget pause, preserving verified progress.
Existing completed stages are retained. Restarting the same queue reuses those
results. It does not launch optional experiments, North, finalize, or final
training, and cannot replace human Q&A grading. The GPU remains billable after
completion or failure; plan a dashboard check the next morning. Closing your
laptop is fine when the command is running inside tmux.

After `report`, verify the backup, then review/grade the blinded Q&A CSV locally
while the GPU is not billed. Upload only the reviewed CSV into the session backup
and restore it to the VM campaign on the next session before rerunning `report`.
Never edit the recorded answers, IDs or hashes. Finalize/train/export commands
are available only after the existing report recommends a recipe:

```bash
qrun stage finalize
qrun stage preflight --run final
qrun stage train --run final --smoke
qrun stage train --run final
qrun stage export --run final
qrun backup
```

Check `backup-ok.json`, then hibernate or delete the VM in the dashboard. Hyperstack
**SHUTOFF/Stop still incurs GPU charges**. Hibernation/deletion can discard
ephemeral data. Keep required checkpoints on the root disk and in verified Drive
backups. Storage/public IP may continue billing independently.

No command here creates cloud resources, purchases credits, changes account
settings, or automatically hibernates/deletes anything. Rental time estimates
include idle time since `rental-start`; the provider billing screen is the source
of truth. Reconcile actual spend before adding any optional experiment.

Official references: https://docs.hyperstack.cloud/docs/virtual-machines/images/
and https://docs.hyperstack.cloud/docs/billing/pricebook/.

## Evaluation repair v1 (December 7)

The original offline package omitted development review decisions. Approved
replacement tasks were consequently refused as unsettled. The separately built
`nanbeige-evaluation-repair-v1.zip` adds minimal dev-only eligibility records and
a CPU check of every frozen K/F/A selection. Existing benchmark runtime files,
task contents, model weights, training source and the original ZIP are retained.

On the same restored VM, unpack the repair into a new directory, then run:

```bash
sudo /opt/qoherent/bootstrap/bin/python evaluation_repair.py initialize
sudo /opt/qoherent/bootstrap/bin/python evaluation_repair.py preflight
sudo /opt/qoherent/bootstrap/bin/python evaluation_repair.py backup
```

Initialization creates `nanbeige-recipes-v1-eval-repair-v1` beside the original
campaign, links the immutable weights, copies metadata independently, records the
parent campaign and repaired snapshot, and inherits the existing active-stage
ledger and rental timer without resetting either. It preserves the installed old
benchmark as `/opt/u2604/root/grc-bench-colab-pre-eval-repair-v1`. Do not initialize
twice or retry after a partial initialization without inspecting its state.

Preflight checks all 20 K, 10 F and 6 A selected dev items on the host and in the
installed headless environment. It also checks the pins and golden replays once
for the repaired snapshot. Missing decisions, rejected/reserve/unsettled tasks,
or failed runtime checks stop execution before model inference.

After preflight passes, run inside tmux:

```bash
sudo /opt/qoherent/bootstrap/bin/python -u evaluation_repair.py execute
```

This queue only evaluates base/current/control/gentle pilots and Q&A-only/trace-only
screens, then generates the report and blinded grading CSV. It cannot retrain,
export, finalize, or hibernate. The fresh campaign identity and result tree keep
old smoke scores separate. Backups go to the new Drive location
`grc-finetune/hyperstack-runs/nanbeige-hs-eval-repair-01/`. Hibernation stays manual.

The original 25-hour ledger had approximately 11.84 active-stage hours remaining
at review; the queue retains that limit. Human Q&A grading and the final benchmark
remain separate. Restoring after hibernation recreates only reproducible scratch
on the ephemeral disk, never the sole copy of a checkpoint or exported model.
