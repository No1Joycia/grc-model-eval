# Contributor checks

Run from the repository root with Python 3.11+. The default controller stays
Torch-free. Linux and Windows lightweight CI use the same commands:

```bash
python -m pip install . uv==0.9.17
python -m unittest discover -s finetune/tests -v
python tools/check_handoff.py
```

Optional Torch/native-tokenizer tests explicitly skip when their dependencies or
local fixtures are absent. A passing lightweight suite is not a GPU test. To
exercise the optional CPU model lifecycle, use a separate environment:

```bash
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements/test-cpu.txt
python -m unittest discover -s finetune/tests -v
```

On Windows use `.venv/Scripts/python.exe`. Activate that environment for the
second command. Native serializer checks additionally require pinned tokenizer
fixtures via `QOHERENT_FT_TOKENIZERS`; see `finetune/tests/test_pipeline.py` for the
expected profile/path mapping. The optional 100,000-record ingestion check runs
with `QOHERENT_FT_SCALE_TEST=1` (set it in your shell before the test command).
It is CPU-only and intentionally excluded from routine quick checks.

CI validates source installation, lightweight tests, manifests, notebook syntax
and default GPU gates. It never provisions a VM, trains a model, downloads private
data or starts the independent benchmark. Follow the explicit quickstart GPU
steps for a teammate pilot, retain `check.json`, `result.json`, export checksums
and `probe.json`, then report the exact commit and environment.
