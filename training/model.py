"""Nanbeige QLoRA loading and memory-bounded supervised cross entropy."""
import types

import torch
import torch.nn.functional as functional
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def supervised_loss(hidden, labels, head, chunk_tokens=64):
    """Compute the native shifted CE, retaining vocabulary logits only for target chunks."""
    shifted = labels[..., 1:]
    selected = shifted != -100
    states = hidden[..., :-1, :][selected]
    targets = shifted[selected]
    if targets.numel() == 0:
        raise ValueError("Batch contains no supervised next-token targets")

    def chunk_loss(values, expected):
        return functional.cross_entropy(head(values).float(), expected, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, len(targets), chunk_tokens):
        values = states[start:start + chunk_tokens]
        expected = targets[start:start + chunk_tokens]
        if torch.is_grad_enabled() and values.requires_grad:
            total = total + checkpoint(chunk_loss, values, expected, use_reentrant=False)
        else:
            total = total + chunk_loss(values, expected)
    return total / len(targets)


def install_training_loss(model, chunk_tokens):
    """Keep the standard inference forward and standard serialized model architecture."""
    original_forward = model.forward

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if labels is None:
            return original_forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        kwargs.pop("use_cache", None)
        kwargs.pop("return_dict", None)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                             use_cache=False, return_dict=True, **kwargs)
        loss = supervised_loss(outputs.last_hidden_state, labels, self.lm_head, chunk_tokens)
        return CausalLMOutputWithPast(loss=loss)

    model.forward = types.MethodType(forward, model)


def load_training_model(config):
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires a CUDA GPU")
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["hf_repo"], revision=config["model"]["revision"],
        trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True,
                                               bnb_4bit_compute_dtype=torch.float16),
        device_map={"": torch.cuda.current_device()})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    missing = set(TARGET_MODULES) - present
    if missing:
        raise ValueError(f"Expected Nanbeige projection layers missing: {sorted(missing)}")
    install_training_loss(model, config["loss_chunk_tokens"])
    model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=config["alpha"],
                                            lora_dropout=config["dropout"], bias="none",
                                            task_type="CAUSAL_LM", target_modules=TARGET_MODULES))
    model.print_trainable_parameters()
    return model


class Collator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        length = max(len(example["input_ids"]) for example in examples)
        ids, labels, attention = [], [], []
        for example in examples:
            padding = length - len(example["input_ids"])
            ids.append(example["input_ids"] + [self.pad_token_id] * padding)
            labels.append(example["labels"] + [-100] * padding)
            attention.append([1] * len(example["input_ids"]) + [0] * padding)
        return {name: torch.tensor(value, dtype=torch.long)
                for name, value in [("input_ids", ids), ("labels", labels), ("attention_mask", attention)]}
