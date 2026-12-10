"""Merge into the ORIGINAL BF16 base on CPU and export at pinned llama.cpp b12020."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess

from north.common import ROOT, check_files, config, files, read, seal, sha, verified, write


def export(output, scratch, label):
    from huggingface_hub import snapshot_download
    output, scratch = Path(output), Path(scratch)
    cfg = config()
    destination = output / "models" / label
    if (destination / "artifact.json").exists():
        record = verified(destination / "artifact.json")
        check_files(destination, record["files"])
        return record
    if shutil.disk_usage(scratch).free < 170 * 2**30:
        raise RuntimeError("Need 170 GiB free scratch for North base/merge/BF16/Q8 conversion")
    if shutil.disk_usage(output).free < 34 * 2**30:
        raise RuntimeError("Need 34 GiB free on the results disk for each Q8 artifact")
    base = Path(snapshot_download(cfg["model"], revision=cfg["revision"],
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.model", "*.py"]))
    source = base
    training = None
    if label != "base":
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        training = verified(output / ("smoke" if label == "smoke" else "train") / "complete.json")
        adapter = output / ("smoke" if label == "smoke" else "train") / "adapter"
        check_files(adapter.parent, training["files"])
        source = scratch / label / "merged"
        merge_record = source.parent / "merged.json"
        expected = dict(training=training["identity"], base_revision=cfg["revision"])
        if source.exists():
            if not merge_record.exists() or read(merge_record) != expected:
                raise RuntimeError("Partial or unrelated merged model exists; inspect before retrying")
        else:
            # Attention-only adapters attach to the native architecture; the
            # training-only NF4 expert wrapper is never serialized or merged.
            model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                device_map={"": "cpu"}, attn_implementation="sdpa", experts_implementation="eager", use_kernels=False)
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
            if model.config.architectures != ["Cohere2MoeForCausalLM"]:
                raise ValueError("Native North export architecture changed")
            model.save_pretrained(source, safe_serialization=True, max_shard_size="4GB")
            AutoTokenizer.from_pretrained(output / "prepared/tokenizer").save_pretrained(source)
            write(merge_record, expected)
            del model
            gc.collect()
    converted = scratch / label / "converted"
    converted.mkdir(parents=True, exist_ok=True)
    llama = scratch / "llama"
    env = dict(os.environ, LLAMA_CPP_DIR=str(llama), VARIANT="cuda", QUANTS="Q8_0",
               LD_LIBRARY_PATH=str(llama) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    subprocess.run(["bash", str(ROOT / "serve/install_llamacpp.sh")], check=True, env=env)
    subprocess.run(["bash", str(ROOT / "convert/setup.sh")], check=True, env=env)
    # llama.cpp b12020's generic converter requirements install Transformers 4.x.
    # North's native TokenizersBackend serialization needs the same pinned 5.x
    # tokenizer implementation used during preparation. Upgrade ONLY the separate
    # converter venv; the training and benchmark environments stay unchanged.
    converter_python = ROOT / "convert/.venv/bin/python"
    subprocess.run(["/opt/qoherent/bootstrap/bin/uv", "pip", "install", "--python", str(converter_python),
        "transformers @ git+https://github.com/huggingface/transformers.git@" + cfg["transformers_commit"]],
        check=True, env=env)
    version_probe = ("import importlib.metadata as m,json; "
        "print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()},sort_keys=True))")
    converter_packages = json.loads(subprocess.check_output([str(converter_python), "-c", version_probe], env=env, text=True))
    converter_record = output / "conversion-environment.json"
    if converter_record.exists() and read(converter_record) != converter_packages:
        raise ValueError("Converter dependencies changed between base and adapter exports")
    write(converter_record, converter_packages)
    bf16, q8 = converted / "North-BF16.gguf", converted / "North-Q8_0.gguf"
    # Atomic conversion: an interrupted tool cannot leave a file that a retry
    # would incorrectly treat as complete.
    if not bf16.exists():
        temporary = bf16.with_suffix(".partial.gguf")
        subprocess.run([str(converter_python),
            str(ROOT / "convert/vendor/llama.cpp/convert_hf_to_gguf.py"), str(source),
            "--outtype", "bf16", "--outfile", str(temporary)], check=True, env=env)
        temporary.replace(bf16)
    if not q8.exists():
        temporary = q8.with_suffix(".partial.gguf")
        subprocess.run([str(llama / "llama-quantize"), str(bf16), str(temporary), "Q8_0"], check=True, env=env)
        temporary.replace(q8)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "North-Q8_0.gguf"
    temporary = target.with_suffix(".partial")
    shutil.copy2(q8, temporary)
    digest = sha(q8)
    if sha(temporary) != digest:
        raise ValueError("Q8 artifact copy checksum mismatch")
    temporary.replace(target)
    record = seal(dict(label=label, base_revision=cfg["revision"],
        prepared=verified(output / "prepared/manifest.json")["identity"],
        training=training["identity"] if training else None,
        llama_build=cfg["evaluation"]["llama_build"], converter_environment_sha256=sha(converter_record),
        files={target.name: digest}))
    write(destination / "artifact.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--label", required=True, choices=("base", "smoke", "sft"))
    args = parser.parse_args()
    export(args.output, args.scratch, args.label)
