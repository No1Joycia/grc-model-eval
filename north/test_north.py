"""CPU regressions for provenance, budget, native labels, expert routing and loss."""
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from north.common import ROOT, check_files, config, identity, read, seal, sha, verified, write
from north.encode import encode, normalise
from north.runner import remaining, valid_budget


class SafetyTests(unittest.TestCase):
    def test_completed_smoke_reuses_only_verified_matching_artifact(self):
        from types import SimpleNamespace
        from north.runner import evaluate
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "north").mkdir()
            (root / "north/chat_template.jinja").write_text("template")
            bench = root / "bench"
            bench.mkdir()
            (bench / "SNAPSHOT.json").write_text("snapshot")
            out = root / "out"
            prepared = seal(dict(benchmark_snapshot_sha256=sha(bench / "SNAPSHOT.json")))
            write(out / "prepared/manifest.json", prepared)
            weight = out / "models/base/North-Q8_0.gguf"
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"verified model")
            artifact = seal(dict(files={weight.name: sha(weight)}))
            write(weight.parent / "artifact.json", artifact)
            destination = out / "evaluation/smoke-base"
            previous = seal(dict(prepared=prepared["identity"], artifact=artifact["identity"],
                serving=dict(settings=config()["evaluation"], template_sha256=sha(root / "north/chat_template.jinja"))))
            write(destination / "identity.json", previous)
            write(destination / "F.smoke.json", {"passed": 0})
            write(destination / "A.smoke.json", {"passed": 0})
            write(destination / "smoke-complete.json", seal(dict(evaluation=previous["identity"],
                files={n: sha(destination / n) for n in ("F.smoke.json", "A.smoke.json")})))
            with patch("north.runner.ROOT", root), patch("north.runner.BENCH", bench), patch("north.runner.server") as serve:
                evaluate(SimpleNamespace(output=out), "base", "smoke")
                serve.assert_not_called()
                weight.write_bytes(b"changed model")
                with self.assertRaises(ValueError):
                    evaluate(SimpleNamespace(output=out), "base", "smoke")

    def test_budget_counts_idle_and_preserves_reserve(self):
        record = dict(started_epoch=100, max_hours=36, remaining_usd=80, reserve_usd=15, hourly_usd=2)
        self.assertEqual(remaining(record, 3700), 31.5 * 3600)
        record["hourly_usd"] = 1
        self.assertEqual(remaining(record, 3700), 35 * 3600)

    def test_invalid_or_excess_budget_rejected(self):
        for balance, rate, hours, elapsed in [(81, 1, 36, 0), (15, 1, 36, 0),
                (80, 0, 36, 0), (80, 1, 41, 0), (80, 1, 36, 36), (80, math.nan, 36, 0)]:
            with self.assertRaises(ValueError):
                valid_budget(balance, rate, hours, elapsed)

    def test_sealed_records_and_model_files_reject_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root / "record.json", seal(dict(steps=307)))
            self.assertEqual(verified(root / "record.json")["steps"], 307)
            write(root / "record.json", dict(steps=308, identity="wrong"))
            with self.assertRaises(ValueError):
                verified(root / "record.json")
            (root / "weight").write_bytes(b"a")
            digest = sha(root / "weight")
            (root / "weight").write_bytes(b"b")
            with self.assertRaises(ValueError):
                check_files(root, {"weight": digest})

    def test_source_selection_has_only_expected_dev_tasks(self):
        selection = read(ROOT / "north/selection.json")
        self.assertEqual({k: len(v) for k, v in selection.items()}, dict(K=20, F=10, A=6))
        for tier in ("F", "A"):
            self.assertTrue(all("-dev-" in i and "/" not in i for i in selection[tier]))

    def test_native_tool_normalization_preserves_plan_and_arguments(self):
        original = dict(messages=[dict(role="assistant", content="Inspect the graph.",
            tool_calls=[dict(function=dict(name="inspect", arguments='{"limit": 2}'))])])
        result = normalise(original)
        self.assertEqual(result["messages"][0]["tool_plan"], "Inspect the graph.")
        self.assertEqual(result["messages"][0]["tool_calls"][0]["function"]["arguments"], {"limit": 2})
        self.assertIsInstance(original["messages"][0]["tool_calls"][0]["function"]["arguments"], str)


class TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        tokenizer = os.environ.get("NORTH_TEST_TOKENIZER")
        if not tokenizer:
            raise unittest.SkipTest("Set NORTH_TEST_TOKENIZER to the downloaded pinned tokenizer")
        cls.tokenizer = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
        cls.template = (ROOT / "north/chat_template.jinja").read_text(encoding="utf-8")

    def conversation(self):
        return dict(id="test", tools=[], messages=[dict(role="system", content="System secret"),
            dict(role="user", content="User secret"), dict(role="assistant", content="First positive"),
            dict(role="user", content="More context"), dict(role="assistant", content="Second negative")])

    def test_only_positive_assistant_turn_is_supervised(self):
        record = self.conversation()
        meta = dict(kind="qna", group_id="one", split="train", assistant_loss_mask=[0, 0, 1, 0, 0])
        encoded = encode(record, meta, self.tokenizer, self.template)
        text = self.tokenizer.decode([i for i, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100])
        self.assertIn("First positive", text)
        for forbidden in ("System secret", "User secret", "Second negative", "CHATBOT_TOKEN"):
            self.assertNotIn(forbidden, text)
        self.assertIn("END_OF_TURN_TOKEN", text)

    def test_multi_tool_calls_and_adjacent_assistants(self):
        record = dict(id="tools", tools=[dict(type="function", function=dict(name="inspect", description="Inspect", parameters={"type": "object"}))],
            messages=[dict(role="user", content="Inspect"),
                dict(role="assistant", content="Plan preserved", tool_calls=[dict(id="a", type="function", function=dict(name="inspect", arguments='{"n": 1}'))]),
                dict(role="tool", tool_call_id="a", content='{"ok": true}'),
                dict(role="assistant", content="Done"), dict(role="assistant", content="Extra")])
        meta = dict(kind="trace", group_id="two", split="train", assistant_loss_mask=[0, 1, 0, 1, 1])
        encoded = encode(record, meta, self.tokenizer, self.template)
        text = self.tokenizer.decode([i for i, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100])
        for expected in ("Plan preserved", "START_ACTION", "Done", "Extra"):
            self.assertIn(expected, text)
        self.assertNotIn("ok", text)

    def test_mask_length_and_empty_targets_are_rejected(self):
        record = self.conversation()
        for mask in ([], [0]*5):
            with self.assertRaises(ValueError):
                encode(record, dict(kind="qna", group_id="x", split="train", assistant_loss_mask=mask), self.tokenizer, self.template)


class TensorTests(unittest.TestCase):
    def test_native_pretrained_load_disables_hub_kernels(self):
        from transformers import Cohere2MoeForCausalLM
        _, cfg = self.tiny()
        with tempfile.TemporaryDirectory() as temp:
            native = Cohere2MoeForCausalLM(cfg)
            native.save_pretrained(temp)
            loaded = Cohere2MoeForCausalLM.from_pretrained(temp, use_kernels=False,
                attn_implementation="sdpa", experts_implementation="eager")
            self.assertFalse(loaded.use_kernels)
            loaded.eval()
            loaded.train()
            self.assertFalse(loaded.use_kernels)

    def test_entire_expert_conversion_loop_and_final_count(self):
        import torch
        from torch import nn
        from north.model import quantize_experts
        model, cfg = self.tiny()
        model = model.get_base_model().to(dtype=torch.bfloat16)
        def dense_reference(weight):
            layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            layer.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
            return layer
        # Exercise all loop bookkeeping and native routed-output checks, using
        # exact dense weights on CPU instead of a CUDA-dependent NF4 kernel.
        with patch("north.model.quant_linear", side_effect=dense_reference):
            coverage = quantize_experts(model)
        self.assertEqual(coverage["experts"], 4)
        self.assertEqual(coverage["max_routed_relative_rmse"], 0)

    def test_expert_count_uses_current_sparse_layer_layout(self):
        from types import SimpleNamespace
        from north.model import expected_experts
        cfg = SimpleNamespace(num_hidden_layers=49, num_experts=128,
                              mlp_layer_types=["dense"] + ["sparse"] * 48)
        self.assertEqual(expected_experts(cfg), 6144)
        cfg.mlp_layer_types = ["dense"]
        with self.assertRaises(ValueError):
            expected_experts(cfg)

    def tiny(self):
        from transformers import Cohere2MoeConfig, Cohere2MoeForCausalLM
        from peft import LoraConfig, get_peft_model
        cfg = Cohere2MoeConfig(vocab_size=128, hidden_size=32, intermediate_size=16, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, num_experts=4,
            num_experts_per_tok=2, mlp_layer_types=["dense", "sparse"], prefix_dense_intermediate_size=64,
            layer_types=["full_attention", "sliding_attention"], sliding_window=8, eos_token_id=3)
        cfg._attn_implementation = "sdpa"
        model = Cohere2MoeForCausalLM(cfg)
        return get_peft_model(model, LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM",
            target_modules=config()["target_modules"])), cfg

    def test_chunked_native_loss_and_gradients_match(self):
        import torch
        from north.model import loss
        model, _ = self.tiny()
        model.eval()
        batch = dict(input_ids=torch.randint(0, 128, (1, 12)), attention_mask=torch.ones((1, 12), dtype=torch.long), labels=torch.randint(0, 128, (1, 12)))
        batch["labels"][:, :4] = -100
        expected = model(**batch).loss
        expected.backward()
        gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        actual = loss(model, batch)
        actual.backward()
        torch.testing.assert_close(actual, expected)
        for n, p in model.named_parameters():
            if n in gradients:
                torch.testing.assert_close(p.grad, gradients[n], atol=1e-6, rtol=1e-4)

    def test_routed_expert_replacement_matches_outputs_and_input_gradients(self):
        import torch
        from torch import nn
        from north.model import Experts
        model, cfg = self.tiny()
        old = model.get_base_model().model.layers[1].mlp.experts
        def linear(weight):
            result = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            result.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
            return result
        replacement = Experts([linear(w) for w in old.gate_up_proj], [linear(w) for w in old.down_proj], old.act_fn)
        x = torch.randn(7, cfg.hidden_size, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        indices = torch.tensor([[0, 2], [1, 2], [0, 3], [2, 1], [3, 1], [0, 1], [2, 3]])
        weights = torch.rand(7, 2)
        expected, actual = old(x, indices, weights), replacement(y, indices, weights)
        torch.testing.assert_close(expected, actual)
        expected.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)

    def test_attention_adapter_can_merge_into_native_architecture(self):
        import torch
        from peft import PeftModel
        from transformers import Cohere2MoeForCausalLM
        model, cfg = self.tiny()
        model.eval()
        with tempfile.TemporaryDirectory() as temp:
            base = Cohere2MoeForCausalLM(cfg)
            base.load_state_dict({k.replace(".base_layer", ""): v for k, v in model.get_base_model().state_dict().items()
                                  if ".lora_" not in k})
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    torch.nn.init.normal_(parameter, std=.02)
            ids = torch.randint(0, 128, (1, 8))
            expected = model(ids).logits
            model.save_pretrained(Path(temp) / "adapter")
            merged = PeftModel.from_pretrained(base, Path(temp) / "adapter").merge_and_unload(safe_merge=True)
            merged.eval()
            self.assertIsInstance(merged, Cohere2MoeForCausalLM)
            self.assertFalse(any("lora_" in name for name, _ in merged.named_parameters()))
            torch.testing.assert_close(merged(ids).logits, expected, atol=1e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
