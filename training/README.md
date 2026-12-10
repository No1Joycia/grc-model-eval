> Historical workflow. For new teammate runs use the [current quickstart](../docs/quickstart.md); see the [workflow map](../docs/historical-workflows.md) for this directory's role. Original run instructions and assumptions are retained below.

# Nanbeige fine-tuning

Open `colab/finetune.ipynb` in Google Colab and select a GPU runtime. The notebook uses a private package of the current local code, the v3 data archive, and development benchmark fixtures. It creates a separate Python 3.11 environment and saves resumable training checkpoints to your Drive.

## Prepare the private package

From this repository on Windows, run these commands. The package contains private dataset content.

```powershell
python -m training.package --bench ../grc-bench --release dataset/releases/qoherent_v3_2026-11-01.zip --output ../.grc-bench-runtime/nanbeige-finetune-colab.zip
```

Put the zip in `My Drive/grc-finetune/` and upload `colab/finetune.ipynb` through Colab's Open notebook dialog. Enter a unique experiment name, then run the cells in order. Drive authorization and connecting the GPU happen in your browser. The notebook prints progress, selected context, coverage, estimated training time, and checkpoint locations.

The updated notebook defaults to `nanbeige-finetune-colab-v2.zip` and a new `nanbeige-sft-first-v2` experiment. Use that name for `--output` when building its package and copy the resulting SHA-256 into the notebook. This updated code requires new prepared manifests; keep old experiment backups separate.

Notebook subprocess stdout and stderr are explicitly streamed and flushed. Each action writes a timestamped file under `logs/`, with a heartbeat every 30 seconds when quiet. Smoke and training also write small atomic status files under `status/` with phases, optimizer-step progress, training ETA, loss and the last completed checkpoint. The notebook updates a status card while the action runs. ETA measures the current training session and excludes final validation and optional export. A heartbeat means the process is alive; it does not establish GPU utilization. Status files retain their last timestamp after a runtime dies.

`RUN_EXPORTS = False` makes **Run all** train and save the adapter without automatically merging, converting or evaluating. Budget 3 GB free in Drive for training, or 15 GB with exports. Enable the optional cells after checking that `train/result.json` and `train/adapter/` exist. Both Q8 files together use approximately 6â€“7 GB. The full base download and merged Hugging Face weights remain on temporary runtime disk.

To inspect saved status from Colab Terminal while its notebook kernel is busy:

```bash
python /content/grc-finetune/code/training/runtime.py --drive /content/drive/MyDrive/grc-finetune/nanbeige-sft-first-v2
```

## A100 preparation

`colab/finetune_a100.ipynb` uses the separate `a100` profile and experiment `nanbeige-sft-a100-v3`. It preserves the model, NF4 QLoRA settings, exclusions, split policy and 8K/12K/16K candidate contexts. Its memory budget is 35 GiB, capped below the connected GPU's physical memory, and preflight requires an A100. A larger passing context retains more complete tool conversations; it is a new experiment, not a resume of the T4 run. Profile files are included in code checksums and frozen in the prepared configuration.

From a terminal, add `--profile a100` when preparing data. The A100 notebook forwards that profile through the dispatcher automatically. Train and evaluation read the frozen prepared configuration.

The local Colab readiness controller stops before `step("train")`. Full training starts manually after preflight and the 12-step smoke check pass. The notebook itself also supports user-initiated Run all.

## Training behavior

The experiment excludes every question in GRC-Bench's twin and neighbor list. On the supplied release this removes 78 Q&A conversations and leaves 2,524 candidate training conversations. It caps each tool result with the benchmark's own function, then tokenizes complete conversations with the pinned Nanbeige tokenizer. Context filtering and every excluded ID are recorded. Recovery examples and multiple-answer variants are separate future experiments.

Assistant spans are instrumented in a copy of the serving template. Every rendered conversation must exactly match the original template. Labels cover positive assistant bodies and endings, including XML tool actions. Other roles, padding and context-only failed attempts receive `-100`. The training loss uses the same causal shift and cross entropy as Nanbeige, computed on positive positions in small chunks to limit vocabulary-logit memory.

The preflight tests 8K, 12K and 16K contexts on real training examples, selects the largest meeting the 14 GiB memory ceiling, and requires at least 100 conversations with positive tool calls. The selected context's coverage is recorded by source and task family. It does not shorten a conversation to make it fit.

The first run uses NF4 QLoRA, rank 16, alpha 32, dropout 0.05, FP16, learning rate `1e-4`, batch size 1, gradient accumulation 8, seed 42 and one epoch. Validation averages the Q&A and trace losses with equal category weight. Checkpoints include the optimizer, scheduler and random-number state. A checksum marker distinguishes complete checkpoints from interrupted writes. Resume verifies code, data, settings and checkpoint identity.

The 12-step smoke run uses two training conversations and a small validation sample. Its adapter is separate from the main experiment. Run it before the full training cell and inspect its losses.

## Run from a Linux terminal

Install `training/requirements.txt` in a Python 3.11 environment. From the repository root, the individual commands are:

```bash
python -m training.data --dataset dataset/qoherent_v3 --bench ../grc-bench --output dataset/sft_first/prepared
python -m training.preflight --prepared dataset/sft_first/prepared --output dataset/sft_first/preflight.json
python -m training.train --prepared dataset/sft_first/prepared --preflight dataset/sft_first/preflight.json --output dataset/sft_first/smoke --smoke-steps 12
python -m training.train --prepared dataset/sft_first/prepared --preflight dataset/sft_first/preflight.json --output dataset/sft_first/train
```

Add `--resume` to the training command after an interruption. Keep the same code, data and GPU type. A changed environment requires a new preflight and run directory.

## Export and compare

The notebook merges the chosen adapter into a fresh unquantized copy of the original model, converts base and SFT models to Q8_0, and runs the 20-question knowledge comparison. The merged HF checkpoint stays in the Colab scratch disk and the Q8_0 files persist in Drive. To run conversion independently, install the pinned llama.cpp tools and run:

```bash
python -m training.export --prepared PREPARED --run TRAIN_RUN --output MERGED
QUANTS=Q8_0 bash convert/to_gguf.sh MERGED GGUF_OUTPUT Nanbeige-SFT
```

Make a Q8_0 base model with the same converter. Serve each arm in turn using the existing Nanbeige serving template, a 65,536-token context, q8_0 KV cache, thinking disabled, and the same server sampling settings. `training.evaluate` checks that both arms report identical server settings. Its matched selection is frozen before training and contains 20 dev Q&A questions, 10 dev flowgraph tasks and 6 dev agent tasks.

```bash
python -m training.evaluate run --prepared PREPARED --output COMPARISON --arm base --tier K --base-url http://127.0.0.1:8181/v1 --model MODEL_ALIAS
python -m training.evaluate run --prepared PREPARED --output COMPARISON --arm sft --tier K --base-url http://127.0.0.1:8181/v1 --model MODEL_ALIAS
```

Run F and A through the pinned Linux GRC-Bench environment, with `--tier F` or `--tier A` and `--bench /home/grcbench/project/grc-bench`. Use its Python with the benchmark's `src` on `PYTHONPATH`. Copy the prepared directory and comparison results from Drive so they are accessible to that host. Agent working files automatically go under GRC-Bench's Linux work directory. Run `python -m training.evaluate report --output COMPARISON --training-run TRAIN_RUN --preflight PREFLIGHT_JSON` after all six arm/tier results exist.

Knowledge evaluation invokes the existing `trial_eval/score_trial.py` against each arm's answers and frozen question references. Outside the notebook, install `training/evaluation-requirements.txt` with `training/requirements.txt` as constraints first. Similarity remains a proxy. Rubric or calibrated-judge correctness grading is recorded as pending. Flowgraph and agent results report actual acceptance checks and cap failures.

The code and numerical regression checks can run locally. A successful local check does not establish that the T4 preflight, full training or model comparison has completed. Those outcomes are recorded by the actual Colab and evaluation runs.
