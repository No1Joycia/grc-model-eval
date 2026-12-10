# Reusable-pipeline qualification â€” December 10, 2026

The pipeline is an experimental teammate pilot, with scoped engineering checks.
These results establish selected software paths, not model quality or support
for arbitrary architectures. The CLI's broad experimental labels are retained.

| Profile | Measured reusable-pipeline GPU coverage | 16K preflight peak |
| --- | --- | --- |
| Nanbeige-3B | Four updates, interrupted Drive restore, exact resume, HF + Q8 native echo | 20.35 GiB |
| Qwen3-4B | Four updates, interrupted Drive restore, exact resume, HF + Q8 native echo | 14.64 GiB |
| North-Mini-Code | Profile present; no GPU qualification of this reusable pipeline | â€” |
| Qwen3-8B | Profile present; not GPU-qualified | â€” |
| Llama-3.1-8B | Profile present; not GPU-qualified; gated model access required | â€” |

Hardware was one Linux A100 80 GB PCIe, NVIDIA driver 570.195.03. Preflight
performed full 16,384-token backward/optimizer/save/reload checks. Fresh-controller
restores preserved the execution timer; resumed and uninterrupted adapters were
bitwise equal (maximum absolute difference zero) for the measured four-update
recipes. This is not a promise of bitwise portability across different hardware.

The exact shipped synthetic two-step CLI recipe passed preparation, GPU check,
training, HF export and standalone verification in a new controller/project on
the existing VM. Pinned runtimes and public model caches were reused; this was
not a fresh OS. A fresh Windows Python 3.12.13 controller/cache CPU walkthrough
serialized six conversations: four train, two validation, no quarantines,
exclusions, duplicates, capped outputs or over-context records.

A native echo probe checks that a reloaded model emits the expected tool call
with `text: READY`; it executes no tool and reports no accuracy. Nanbeige's
original domain frequency-query probe generated malformed XML. That failure is
retained in the evidence rather than replaced with a quality claim.

[qualification.json](qualification.json) preserves the original frozen bundle
and runtime identities. Nanbeige engineering training used an earlier wheel;
nine critical training/data/recovery modules were byte-identical to the shipped
wheel, and the shipped standalone verifier was tested on its actual HF export.
Qwen and the exact two-step walkthrough used the shipped v1 wheel.

**Pending:** independent teammate setup on a fresh GPU OS, fresh Colab walkthrough,
longer quality runs and GPU qualification of the other three profiles. The
optional fresh-OS GGUF build helper has syntax checks only. Handoff source/docs
integration receives CPU checks; no additional paid GPU run is claimed.

Private raw evidence: `grc-finetune/hyperstack-runs/validation-v1/` under
`deterministic-v1`, `qwen-smoke-v1` and `teammate-exact-v1`. The
[private qualification report](https://drive.google.com/file/d/10unyEWHlqq1X7IpheGV5G6FruR1nCnAC/view)
is available to authorized reviewers. Follow the [quickstart](../../docs/quickstart.md)
to produce a new teammate record.

See [handoff integration checks](handoff-checks.md) for clean-source installation, CPU suites and notebook validation performed during repository integration.
