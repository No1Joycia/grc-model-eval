# Handoff integration checks — December 10, 2026

No VM or paid GPU was used for repository integration. The qualified runtime
fingerprint remains `8b58d962bae886de43479f7748b1231a59c22ba08820e5e8efd1275bc4fcb262`.
Git attributes preserve the original bytes of fingerprinted code/assets and the
final native template across Windows/Linux checkouts and source archives.

| Check | Observed result |
| --- | --- |
| Lightweight pipeline suite | 41 discovered; 30 passed, 11 optional skips |
| Extended CPU pipeline suite | 41 discovered; 40 passed, 1 optional scale skip |
| Staged-source archive installed in a fresh Python 3.12.13 controller | Passed; installed package fingerprint matches source |
| Actual public Qwen example CPU preparation + review acceptance | Six serialized, four train/two validation, zero exclusions/quarantines/duplicates/caps/over-context |
| Handoff consistency | Provenance, template hash, entry-document links, notebook syntax and default GPU gates passed |
| Notebook reuse guards | Changed context/update/checkpoint/validation settings rejected before setup |
| GGUF verifier | Synthetic acceptance and wrong-same-size checksum rejection passed; no model loaded |
| Wheel from staged source | Built successfully; runtime code identity preserved |
| Data suite | 6 passed |
| North historical unit suite | 11 passed, 1 optional skip |
| Cloud helper suite | 29 passed, 8 platform skips; mocked API/storage, no VM calls |
| Historical Colab helpers | 5 passed |
| Serving runtime helpers | 4 passed, 5 platform skips |
| Public-content review | Changed paths checked for common token/private-key patterns; no matches; private cohort, datasets, weights and generated builds excluded |

An exploratory run of historical training/campaign tests in the modern extended
CPU environment failed (three training errors, one dependent campaign failure).
That environment is not their pinned Transformers 4.45.1 runtime. See the
[historical environment boundary](../../docs/historical-workflows.md#environment-boundary-found-during-handoff-checks).
Those frozen scripts were preserved, not silently ported to a new runtime.

The clean-source check used a separate controller and staged Git source archive;
public model/tokenizer caches and the pinned CPU runtime were reused. It was not
a fresh OS or Colab session. Native tokenizer tests in the extended suite used
existing local pinned fixtures. CI is configured for fresh lightweight source
installs on Ubuntu/Windows and Python 3.11/3.12; its remote status is separate
from these local results. No full-history secret scan or license audit is claimed.

Before broad delivery, the teammate should complete the explicit short GPU pilot
on their host and record the exact commit, hardware, check/train/export/probe
artifacts. Model quality still requires the independent full benchmark.
