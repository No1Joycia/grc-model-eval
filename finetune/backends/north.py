"""Explicit NF4 experts: generic BnB only quantizes Linear, not packed 3D weights.

Adapters target attention projections only. Inference/export use the original
Cohere architecture, so this training-only expert layout never enters a GGUF.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class Experts(nn.Module):
    def __init__(self, gate_up, down, act_fn):
        super().__init__()
        self.gate_up = nn.ModuleList(gate_up)
        self.down = nn.ModuleList(down)
        self.act_fn = act_fn

    def forward(self, hidden, indices, weights):
        result = torch.zeros_like(hidden)
        # Same routed sum as the pinned Cohere eager implementation. A token can
        # visit multiple experts; index_add is differentiable with respect to input.
        for expert in indices.unique().tolist():
            tokens, positions = torch.where(indices == expert)
            gate, up = self.gate_up[expert](hidden[tokens]).chunk(2, dim=-1)
            values = self.down[expert](self.act_fn(gate) * up)
            result.index_add_(0, tokens, (values * weights[tokens, positions, None]).to(result.dtype))
        return result


def quant_linear(weight):
    import bitsandbytes as bnb
    layer = bnb.nn.Linear4bit(weight.shape[1], weight.shape[0], bias=False,
                             compute_dtype=torch.bfloat16, compress_statistics=True, quant_type="nf4")
    layer.weight = bnb.nn.Params4bit(weight.detach().cpu().contiguous(), requires_grad=False,
                                   compress_statistics=True, quant_type="nf4")
    return layer.to("cuda")


def expected_experts(cfg):
    layout = getattr(cfg, "mlp_layer_types", None)
    if (not isinstance(layout, list) or len(layout) != cfg.num_hidden_layers
            or set(layout) - {"dense", "sparse"} or "sparse" not in layout):
        raise ValueError("Unrecognized North dense/sparse layer layout")
    return layout.count("sparse") * cfg.num_experts


def quantize_experts(model):
    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeExperts
    expected_count = expected_experts(model.config)
    count, errors = 0, []
    for module in model.modules():
        old = getattr(module, "experts", None)
        if not isinstance(old, Cohere2MoeExperts):
            continue
        gate, down = [], []
        for i in range(old.num_experts):
            gate.append(quant_linear(old.gate_up_proj[i]))
            down.append(quant_linear(old.down_proj[i]))
        replacement = Experts(gate, down, old.act_fn)
        # Check routed output and an input gradient before discarding each original.
        with torch.no_grad():
            device = old.gate_up_proj.device
            probe_count = min(8, old.num_experts)
            x = torch.randn(probe_count, old.hidden_dim, device=device, dtype=torch.bfloat16)
            indices = torch.arange(probe_count, device=device)[:, None].expand(-1, 2)
            weights = torch.full((probe_count, 2), .5, device=device, dtype=torch.bfloat16)
            expected_output, actual = old(x, indices, weights), replacement(x, indices, weights)
            relative = ((actual.float() - expected_output.float()).square().mean().sqrt() /
                        expected_output.float().square().mean().sqrt().clamp_min(1e-8)).item()
            if not torch.isfinite(actual).all() or relative > .35:
                raise RuntimeError(f"NF4 routed-expert check failed: {relative}")
            errors.append(relative)
        module.experts = replacement
        count += old.num_experts
        del old
        torch.cuda.empty_cache()
        print(f"NF4 experts converted: {count}", flush=True)
    if count != expected_count or any(isinstance(m, Cohere2MoeExperts) for m in model.modules()):
        raise ValueError("Incomplete NF4 expert coverage")
    return dict(experts=count, max_routed_relative_rmse=max(errors))


def load(cfg):
    import bitsandbytes as bnb
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("North pilot requires a BF16-capable CUDA GPU")
    if "A100" not in torch.cuda.get_device_name() or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30:
        raise RuntimeError("Use the existing A100 80 GB VM")
    # Packed experts initially load in BF16. They are converted layer by layer
    # BEFORE prepare_model_for_kbit_training can upcast non-quantized parameters.
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, attn_implementation="sdpa", experts_implementation="eager",
        use_kernels=False, local_files_only=True)
    coverage = quantize_experts(model)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"],
        lora_dropout=cfg["dropout"], bias="none", task_type="CAUSAL_LM",
        target_modules=cfg["target_modules"]))
    targets = [name for name, _ in model.named_modules() if name.endswith(".lora_A")]
    if len(targets) != model.config.num_hidden_layers * 4:
        raise ValueError("Attention adapter coverage differs from the declared pilot")
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise ValueError("Unexpected trainable base weights")
    if any(p.ndim == 3 and p.numel() > 1_000_000 for p in model.parameters()):
        raise ValueError("Packed experts were left at full precision")
    coverage.update(adapter_modules=targets,
                    linear4bit=sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model, coverage


def loss(model, batch):
    # Avoid materializing 16K x 262K logits. Preserve Cohere's native logit scale.
    native = model.get_base_model()
    outputs = native.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    states, targets = outputs.last_hidden_state[:, :-1][mask], labels[mask]
    if not len(targets):
        raise ValueError("No supervised targets")
    total = states.new_zeros((), dtype=torch.float32)

    def ce(hidden, expected):
        return nn.functional.cross_entropy((native.lm_head(hidden) * native.logit_scale).float(),
                                           expected, reduction="sum")
    for start in range(0, len(targets), 64):
        args = states[start:start + 64], targets[start:start + 64]
        total = total + (checkpoint(ce, *args, use_reentrant=False)
                         if torch.is_grad_enabled() and states.requires_grad else ce(*args))
    return total / len(targets)


def batch(row):
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                labels=torch.tensor([row["labels"]], dtype=torch.long, device="cuda"))
