"""Regression checks for loss masks, gradients, selection, and checkpoint integrity."""
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from training.common import ROOT, sha256, write_json
from training.data import balanced_selection, encode_conversation
from training.model import Collator, supervised_loss
from training.train import completed_checkpoint


def character_tokenizer():
    alphabet = list(dict.fromkeys("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 <>|_/\n\"{}[]:=,.-'\\?!()"))
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, **{char: index + 1 for index, char in enumerate(alphabet)}}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[UNK]")


class MaskTests(unittest.TestCase):
    def test_full_template_preserves_render_and_masks_failed_call(self):
        tokenizer = character_tokenizer()
        template = (ROOT / "serve/templates/nanbeige42.jinja").read_text(encoding="utf-8")
        row = dict(id="mask-test", tools=[], messages=[
            dict(role="system", content="SYSTEMONLY"), dict(role="system", content="MORECONTEXT"),
            dict(role="user", content="USERONLY"),
            dict(role="assistant", content="FAILEDATTEMPT", tool_calls=[dict(id="a", type="function",
                 function=dict(name="change_graph", arguments={"bad": 1}))]),
            dict(role="tool", tool_call_id="a", content="TOOLERROR"),
            dict(role="assistant", content="CORRECTION", tool_calls=[dict(id="b", type="function",
                 function=dict(name="change_graph", arguments={"good": 2})), dict(id="c", type="function",
                 function=dict(name="save_graph", arguments={}))]),
            dict(role="tool", tool_call_id="b", content="OK"),
            dict(role="tool", tool_call_id="c", content="SAVED"),
            dict(role="assistant", content="FINALANSWER")])
        metadata = dict(kind="trace", source_set="synthetic", group_id="g", assistant_loss_mask=[0, 0, 0, 0, 0, 1, 0, 0, 1])
        encoded = encode_conversation(row, metadata, tokenizer, template)
        expected = tokenizer.apply_chat_template(row["messages"], tools=[], chat_template=template,
                                                 add_generation_prompt=False, tokenize=True,
                                                 enable_thinking=False, preserve_thinking=False, tool_call_format="xml")
        self.assertEqual(encoded["input_ids"], expected)
        target_text = tokenizer.decode([label for label in encoded["labels"] if label != -100]).replace(" ", "")
        for text in ("CORRECTION", "FINALANSWER", "change_graph", "save_graph", "good"):
            self.assertIn(text, target_text)
        for text in ("SYSTEMONLY", "MORECONTEXT", "USERONLY", "FAILEDATTEMPT", "TOOLERROR", "SAVED"):
            self.assertNotIn(text, target_text)
        self.assertEqual([target["message"] for target in encoded["targets"]], [5, 8])

    def test_positive_qa_and_padding(self):
        tokenizer = character_tokenizer()
        template = (ROOT / "serve/templates/nanbeige42.jinja").read_text(encoding="utf-8")
        record = dict(id="qa", tools=[], messages=[dict(role="user", content="Why?"), dict(role="assistant", content="Because.")])
        meta = dict(kind="qna", source_set="synthetic", group_id="qa", assistant_loss_mask=[0, 1])
        encoded = encode_conversation(record, meta, tokenizer, template)
        batch = Collator(0)([encoded, dict(input_ids=[1, 2], labels=[-100, 2])])
        self.assertEqual(batch["labels"][1, -1].item(), -100)
        self.assertEqual(batch["attention_mask"][1, -1].item(), 0)
        self.assertGreater(sum(label != -100 for label in encoded["labels"]), 0)


class LossTests(unittest.TestCase):
    def test_chunked_loss_and_gradients_equal_native_shifted_ce(self):
        torch.manual_seed(42)
        hidden = torch.randn(2, 7, 5, requires_grad=True, dtype=torch.float64)
        head = torch.nn.Linear(5, 13, bias=False, dtype=torch.float64)
        labels = torch.tensor([[-100, 3, 7, -100, 2, 4, -100], [-100, -100, 1, 2, -100, -100, 6]])
        native = torch.nn.functional.cross_entropy(head(hidden)[..., :-1, :].float().reshape(-1, 13), labels[..., 1:].reshape(-1))
        native_grad = torch.autograd.grad(native, (hidden, head.weight))
        chunked = supervised_loss(hidden, labels, head, chunk_tokens=2)
        chunked_grad = torch.autograd.grad(chunked, (hidden, head.weight))
        torch.testing.assert_close(chunked, native)
        for got, expected in zip(chunked_grad, native_grad):
            torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-8)

    def test_no_supervised_next_token_fails(self):
        with self.assertRaises(ValueError):
            supervised_loss(torch.ones(1, 3, 4), torch.full((1, 3), -100), torch.nn.Linear(4, 8))


class SelectionTests(unittest.TestCase):
    def test_balanced_selection_is_deterministic_and_covers_strata(self):
        records = [dict(id=f"q{i}", kind=str(i % 3)) for i in range(15)]
        selection = balanced_selection(records, 6, 42, ["kind"])
        self.assertEqual(selection, balanced_selection(list(reversed(records)), 6, 42, ["kind"]))
        self.assertEqual({row["kind"] for row in selection}, {"0", "1", "2"})

    def test_checkpoint_rejects_partial_or_changed_files(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            self.assertFalse(completed_checkpoint(root, "run"))
            (root / "adapter").write_bytes(b"checkpoint")
            write_json(root / "complete.json", dict(run="run", files={"adapter": sha256(root / "adapter")}))
            self.assertTrue(completed_checkpoint(root, "run"))
            (root / "adapter").write_bytes(b"partial")
            self.assertFalse(completed_checkpoint(root, "run"))


if __name__ == "__main__":
    unittest.main()
