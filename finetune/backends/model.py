"""Profile loaders and target-only chunked native CE. No model-family guessing."""
import torch
from torch.utils.checkpoint import checkpoint


def hardware(p):
    import platform
    if platform.system() != 'Linux' or not torch.cuda.is_available():
        raise RuntimeError('A Linux NVIDIA CUDA runtime is required')
    props = torch.cuda.get_device_properties(0)
    result = dict(name=props.name, vram=props.total_memory, capability=list(torch.cuda.get_device_capability(0)),
                  cuda=torch.version.cuda, torch=torch.__version__)
    import subprocess
    result['driver'] = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    if props.total_memory < p['min_vram_gib'] * 2**30:
        raise RuntimeError(f"Profile needs at least {p['min_vram_gib']} GiB VRAM; do not silently shorten context")
    if p['dtype'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Selected profile needs BF16 support')
    return result


def load(p, recipe):
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    hardware(p)
    dtype = getattr(torch, p['dtype'])
    kwargs = dict(revision=p['revision'], trust_remote_code=p['trust_remote_code'], device_map={'': 0},
                  attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                  bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    kwargs['torch_dtype' if p['backend'] == 'nanbeige' else 'dtype'] = dtype
    if p['backend'] == 'north':
        kwargs.update(experts_implementation='eager', use_kernels=False)
    base = AutoModelForCausalLM.from_pretrained(p['repo'], **kwargs)
    if p['architecture'] not in base.config.architectures:
        raise ValueError('Pinned architecture changed; profile review needed')
    coverage = {}
    if p['backend'] == 'north':
        from .north import quantize_experts
        coverage = quantize_experts(base)
    present = {n.rsplit('.', 1)[-1] for n, _ in base.named_modules()}
    if set(p['targets']) - present:
        raise ValueError('Declared adapter target absent from native model')
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(base, LoraConfig(r=recipe['rank'], lora_alpha=recipe['alpha'], lora_dropout=recipe['dropout'],
                          target_modules=p['targets'], bias='none', task_type='CAUSAL_LM'))
    if any(v.requires_grad and 'lora_' not in n for n, v in model.named_parameters()):
        raise ValueError('Unexpected trainable base weights')
    coverage.update(trainable=sum(v.numel() for v in model.parameters() if v.requires_grad),
                    linear4bit=sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()),
                    adapter_modules=[n for n, _ in model.named_modules() if n.endswith('.lora_A')])
    if not coverage['trainable'] or not coverage['linear4bit']:
        raise ValueError('Missing adapters or quantized layers')
    return model, coverage


def batch(row):
    ids = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda')
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=torch.tensor([row['labels']], dtype=torch.long, device='cuda'))


def loss(model, row, p):
    native = model.get_base_model()
    inputs = batch(row)
    outputs = native.model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], use_cache=False, return_dict=True)
    labels = inputs['labels'][:, 1:]
    mask = labels != -100
    states, targets = outputs.last_hidden_state[:, :-1][mask], labels[mask]
    if not len(targets):
        raise ValueError('No supervised tokens')
    scale = native.logit_scale if p['backend'] == 'north' else 1.
    def ce(hidden, expected):
        return torch.nn.functional.cross_entropy((native.lm_head(hidden) * scale).float(), expected, reduction='sum')
    total = states.new_zeros((), dtype=torch.float32)
    for start in range(0, len(targets), 64):
        args = states[start:start + 64], targets[start:start + 64]
        total = total + (checkpoint(ce, *args, use_reentrant=False) if torch.is_grad_enabled() else ce(*args))
    return total / len(targets)
