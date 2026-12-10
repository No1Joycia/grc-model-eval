# Approved implementation specification

Approved in chat on 9 December 2026. This is the stable implementation reference.

The product is a guided notebook and CLI for curated Q&A and tool traces. It is
reusable across domains, with a Qoherent preset and five pinned experimental
profiles: Nanbeige4.2-3B, North-Mini-Code, Qwen3-4B, Qwen3-8B, Llama-3.1-8B-Instruct.
The existing NMC experiment and historical scripts/bundles remain isolated.

## Agreed boundaries

- Single NVIDIA GPU, 4-bit QLoRA SFT; Colab and Linux training. Windows/macOS data
  preparation and inspection. No multi-GPU, DPO/RL, automatic recipe search or VM API.
- Existing Qoherent folders, Q&A CSV/JSONL and structured trace JSONL. No arbitrary
  logs, factual answer repair, or generated training answers.
- Quarantine unusable records with reasons, retain originals and require review
  acknowledgment for exclusions. Split/provenance conflicts block execution.
- Preserve supplied splits; otherwise seed-42 group-aware 90/10 train/validation.
  Protect reserved/test sets; apply frozen Qoherent exclusions/canary policy.
- Preserve positive-assistant masks, including tool names/arguments. All other
  roles and explicitly rejected attempts are context only. Preserve visible tool
  plans in native format. Never silently truncate conversations.
- All eligible training conversations once per epoch by default; explicit mixture
  and recipe overrides recorded. Preflight stops on insufficient memory and
  suggests options rather than changing settings automatically.
- One shared engine; isolated pinned model runtimes. Model-specific loaders,
  serialization, quantization, adapter targets, loss and export live behind adapters.
- Preflight must perform real backward/optimizer, save and reload tests. Full
  training requires a passing exact-input preflight and an explicit start action.
- Atomic optimizer/scheduler/RNG/data-cursor checkpoints every 25 steps or 15 min;
  latest two plus best validation checkpoint retained. Verified rclone backups
  optional normally and required in interruptible mode. Restore onto a compatible
  fresh machine; fresh preflight required for hardware changes. No time-limit reset
  on retry; attempt identity separate from immutable experiment identity.
- Stage-specific progress, heartbeats and GPU telemetry; distinguish training ETA
  from setup/export. Execution caps and optional quoted-rate estimates do not
  control provider billing. No automatic hibernation.
- Merge into the original unquantized base. Export merged HF or GGUF, with checksums,
  exact template/reasoning/tool settings and provenance. Synthetic tool probe and
  inference checks are functionality tests. Full benchmark and quality selection
  stay with the teammate's evaluation pipeline. No fabricated accuracy scores.
- Raw data, credentials and answer-to-model mappings excluded from export packages.
- CPU-tested preview first. Each checkpoint needs separately authorized GPU
  qualification, and a teammate fresh-machine walkthrough, before validated status.

## User flow

`init -> prepare -> accept exclusions (if any) -> check -> train/resume -> export`.
Also expose models, doctor, setup, plan, status, backup and restore. The notebook
calls these same interfaces, defaults full training off, and separates CPU and GPU
actions. New data/settings fork a run; no overwrite or silent incompatible resume.

## Acceptance

Test schema/masks/tool pairing, duplicate/group split conflicts, protected data,
context exclusions, complete deterministic sampling, corruption/incomplete writes,
budget carry-forward, native render equivalence, backup failure and fresh-machine
restore. Exercise 100,000-record streaming ingestion. GPU qualification covers
every profile's real preflight, short training, reload, export and tool probe.
Existing experiment GPU credit is not spent on pipeline qualification automatically.
