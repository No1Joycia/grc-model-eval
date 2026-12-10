"""Merge an adapter into the original checkpoint for the existing GGUF converter."""
import argparse
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.common import read_json, sha256, write_json
from training.data import load_prepared


def export(prepared, run, output, checkpoint=None):
    prepared, run, output = Path(prepared), Path(run), Path(output)
    manifest = load_prepared(prepared)
    record = read_json(run / "run.json")
    if record["experiment"] != manifest["identity"] or not (run / "result.json").exists():
        raise ValueError("A completed training run for this experiment is required")
    if output.exists():
        raise FileExistsError(f"Use a new merged-checkpoint directory: {output}")
    destination = output
    adapter = run / "adapter"
    result = read_json(run / "result.json")
    if result["run"] != record["identity"]:
        raise ValueError("Training result belongs to a different run")
    if checkpoint is None:
        if manifest["config"].get("campaign") and not result.get("adapter_files"):
            raise ValueError("Completed campaign adapter has no integrity record")
        for filename, digest in result.get("adapter_files", {}).items():
            if sha256(adapter / filename) != digest:
                raise ValueError("Completed adapter changed before export")
    if checkpoint is not None:
        from training.train import completed_checkpoint
        adapter = run / f"checkpoint-{int(checkpoint)}"
        if not completed_checkpoint(adapter, record["identity"]):
            raise ValueError("Requested checkpoint is incomplete or belongs to another training run")
    source = manifest["config"]["model"]
    snapshot = Path(snapshot_download(source["hf_repo"], revision=source["revision"]))
    # A fresh unquantized base avoids merging into NF4-rounded weights.
    base = AutoModelForCausalLM.from_pretrained(snapshot, trust_remote_code=True,
                                               torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload(safe_merge=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    model.save_pretrained(output, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer")
    tokenizer.chat_template = (Path(__file__).resolve().parents[1] / "serve/templates/nanbeige42.jinja").read_text(
        encoding="utf-8")
    tokenizer.save_pretrained(output)
    # Nanbeige expands logical loop/cache depth during construction. Export its original
    # physical-layer configuration so reloading does not expand the architecture twice.
    shutil.copy2(snapshot / "config.json", output / "config.json")
    for path in snapshot.glob("*.py"):
        shutil.copy2(path, output / path.name)
    if (snapshot / "generation_config.json").exists():
        shutil.copy2(snapshot / "generation_config.json", output / "generation_config.json")
    write_json(output / "training_provenance.json", dict(
        experiment=manifest["identity"], run=record["identity"], source=source,
        adapter=str(adapter), adapter_sha256=sha256(adapter / "adapter_model.safetensors"),
        files={path.name: sha256(path) for path in sorted(output.iterdir()) if path.is_file()}))
    output.rename(destination)
    print(f"Merged model: {destination}")
    print(f"Convert with: QUANTS=Q8_0 bash convert/to_gguf.sh '{destination}' '<GGUF output>' Nanbeige-SFT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=int)
    args = parser.parse_args()
    export(args.prepared, args.run, args.output, args.checkpoint)
