"""Optional pinned custom-architecture check using a tiny model and no model weights."""
import copy
import os
import tempfile
import unittest

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

from training.common import configuration
from training.model import TARGET_MODULES, install_training_loss, load_training_model


@unittest.skipUnless(os.environ.get("NANBEIGE_REMOTE_TEST") == "1", "Set NANBEIGE_REMOTE_TEST=1 for pinned-source integration")
class NanbeigeTests(unittest.TestCase):
    def test_native_loss_adapter_gradients_and_reload(self):
        source = configuration()["model"]
        config = AutoConfig.from_pretrained(source["hf_repo"], revision=source["revision"], trust_remote_code=True)
        for key, value in dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                               kv_channels=8, vocab_size=128, max_position_embeddings=128,
                               bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_dropout=0.0).items():
            setattr(config, key, value)
        config.use_cache = False
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True,
                                                code_revision=source["revision"], attn_implementation="sdpa")
        model.eval()
        original_state = copy.deepcopy(model.state_dict())
        ids = torch.randint(3, 128, (1, 12))
        labels = ids.clone()
        labels[:, :5] = -100
        native = model(input_ids=ids, labels=labels).loss
        native.backward()
        expected_gradient = model.model.layers[0].self_attn.q_proj.weight.grad.detach().clone()
        model.zero_grad()
        install_training_loss(model, chunk_tokens=3)
        efficient = model(input_ids=ids, labels=labels).loss
        efficient.backward()
        torch.testing.assert_close(efficient, native, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(model.model.layers[0].self_attn.q_proj.weight.grad, expected_gradient, rtol=1e-4, atol=1e-6)
        model.zero_grad()
        adapter = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0,
                                                  task_type="CAUSAL_LM", target_modules=TARGET_MODULES))
        optimizer = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=0.01)
        initial = float(adapter(input_ids=ids, labels=labels).loss)
        for _ in range(5):
            optimizer.zero_grad()
            adapter(input_ids=ids, labels=labels).loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for p in adapter.parameters() if p.requires_grad))
            optimizer.step()
        adapter.eval()
        self.assertLess(float(adapter(input_ids=ids, labels=labels).loss), initial)
        prediction = adapter(input_ids=ids).logits.detach()
        with tempfile.TemporaryDirectory() as directory:
            adapter.save_pretrained(directory)
            fresh_config = copy.deepcopy(config)
            fresh = AutoModelForCausalLM.from_config(fresh_config, trust_remote_code=True,
                                                    code_revision=source["revision"], attn_implementation="sdpa")
            fresh.load_state_dict(original_state)
            restored = PeftModel.from_pretrained(fresh, directory)
            restored.eval()
            torch.testing.assert_close(restored(input_ids=ids).logits, prediction)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA quantization smoke requires a GPU")
    def test_four_bit_loader_checkpointing_and_fp16_gradients(self):
        from torch.amp import GradScaler
        source = configuration()["model"]
        config = AutoConfig.from_pretrained(source["hf_repo"], revision=source["revision"], trust_remote_code=True)
        for key, value in dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=8, kv_channels=8,
                               vocab_size=128, max_position_embeddings=128, bos_token_id=1,
                               eos_token_id=2, pad_token_id=0).items():
            setattr(config, key, value)
        original_config = copy.deepcopy(config)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True,
                                                code_revision=source["revision"], attn_implementation="sdpa")
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            original_config.save_pretrained(directory)
            settings = configuration()
            settings["model"] = dict(hf_repo=directory, revision=source["revision"])
            quantized = load_training_model(settings)
            quantized.train()
            ids = torch.randint(3, 128, (1, 16), device="cuda")
            labels = ids.clone()
            labels[:, :8] = -100
            with torch.autocast("cuda", dtype=torch.float16):
                loss = quantized(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
            self.assertTrue(torch.isfinite(loss))
            GradScaler("cuda").scale(loss).backward()
            gradients = [p.grad for p in quantized.parameters() if p.requires_grad and p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertTrue(any(gradient.abs().sum() > 0 for gradient in gradients))


if __name__ == "__main__":
    unittest.main()
