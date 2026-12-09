"""Exercise reference cloning with tiny local models, without trainer dependencies."""

import ast
import copy
import logging
from pathlib import Path
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM


def load_clone_function():
    # train.py eagerly imports every trainer/dataset backend. Execute the actual
    # self-contained clone function so these tests need only torch/transformers.
    path = Path(__file__).resolve().parents[1] / "src/train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_clone_original_model"
    )
    namespace = {"copy": copy, "torch": torch, "logger": logging.getLogger(__name__)}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[function.name]


clone_original_model = load_clone_function()


def tiny_model(config_class=Qwen2Config, model_class=Qwen2ForCausalLM):
    config = config_class(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    return model_class(config)


class EditReferenceTests(unittest.TestCase):
    def test_flash_reference_runs_on_cpu_without_changing_source(self):
        for config_class, model_class in (
            (Qwen2Config, Qwen2ForCausalLM),
            (LlamaConfig, LlamaForCausalLM),
        ):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model_class.__name__, dtype=dtype):
                    model = tiny_model(config_class, model_class).to(dtype).eval()
                    tokens = torch.tensor([[1, 2, 3]])
                    with torch.no_grad():
                        expected = model(tokens).logits
                    # Model architecture is the same for both attention backends.
                    # Mark the source as FlashAttention without loading CUDA kernels.
                    model.config._attn_implementation = "flash_attention_2"
                    model.train()
                    reference = clone_original_model(model, "cpu")
                    actual = reference(tokens).logits

                    torch.testing.assert_close(actual, expected)
                    self.assertEqual(reference.config._attn_implementation, "eager")
                    self.assertEqual(
                        model.config._attn_implementation, "flash_attention_2"
                    )
                    self.assertIsNot(reference.config, model.config)
                    self.assertTrue(model.training)
                    self.assertFalse(reference.training)
                    self.assertTrue(all(p.requires_grad for p in model.parameters()))
                    self.assertTrue(
                        all(not p.requires_grad for p in reference.parameters())
                    )
                    for source, cloned in zip(
                        model.parameters(), reference.parameters()
                    ):
                        self.assertEqual(cloned.device.type, "cpu")
                        self.assertEqual(cloned.dtype, dtype)
                        self.assertNotEqual(source.data_ptr(), cloned.data_ptr())
                        torch.testing.assert_close(source, cloned)

    def test_cpu_sdpa_is_preserved(self):
        model = tiny_model()
        model.set_attn_implementation("sdpa")
        reference = clone_original_model(model)
        self.assertEqual(reference.config._attn_implementation, "sdpa")
        self.assertTrue(torch.isfinite(reference(torch.tensor([[1, 2]])).logits).all())

    def test_non_cpu_reference_keeps_flash_attention(self):
        model = tiny_model()
        model.config._attn_implementation = "flash_attention_2"
        reference = clone_original_model(model, "meta")
        self.assertEqual(reference.config._attn_implementation, "flash_attention_2")
        self.assertEqual(next(reference.parameters()).device.type, "meta")
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_unsupported_dynamic_switch_fails_before_evaluation(self):
        model = tiny_model()
        model.config._attn_implementation = "flash_attention_2"
        model.set_attn_implementation = lambda implementation: None
        with self.assertRaisesRegex(ValueError, "CPU locality reference"):
            clone_original_model(model)
        self.assertEqual(model.config._attn_implementation, "flash_attention_2")

    def test_plain_torch_model_still_clones(self):
        model = torch.nn.Linear(2, 2)
        reference = clone_original_model(model)
        torch.testing.assert_close(reference.weight, model.weight)
        self.assertFalse(reference.training)


if __name__ == "__main__":
    unittest.main()
