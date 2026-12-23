"""Small synthetic checks with torch and cached Base weights, no chat needed."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipe"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "use the training environment")
class AdapterTests(unittest.TestCase):
    def test_warm_start(self):
        import torch
        from safetensors.torch import load_file, save_file
        from train import LoRA, restore_adapter, store_adapter

        modules = {
            name: LoRA(torch.nn.Linear(8, 6, bias=False), rank=2)
            for name in ("model.q_proj", "code_predictor.v_proj")
        }
        speaker = torch.arange(8, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "adapter.safetensors"
            for module in modules.values():
                module.right.normal_()
            store_adapter(path, modules, speaker, 3)
            saved = load_file(str(path))
            for module in modules.values():
                module.left.zero_()
                module.right.zero_()
            actual = restore_adapter(path, modules, torch.zeros_like(speaker))
            torch.testing.assert_close(actual, speaker)
            for key, module in modules.items():
                for side in ("left", "right"):
                    parameter = getattr(module, side)
                    self.assertTrue(parameter.requires_grad)
                    torch.testing.assert_close(parameter, saved[f"{key}.{side}"])

            with self.assertRaisesRegex(ValueError, "Invalid tensor"):
                restore_adapter(path, modules, torch.zeros(7))
            wrong_rank = dict(modules)
            wrong_rank["model.q_proj"] = LoRA(torch.nn.Linear(8, 6), rank=3)
            with self.assertRaisesRegex(ValueError, "Invalid tensor"):
                restore_adapter(path, wrong_rank, speaker)
            with self.assertRaisesRegex(ValueError, "unexpected"):
                restore_adapter(path, {}, speaker)
            save_file(saved, str(path.with_name("bad.safetensors")))
            with self.assertRaisesRegex(ValueError, "metadata"):
                restore_adapter(path.with_name("bad.safetensors"), modules, speaker)

    def test_emphasis(self):
        from train import repeat_emphasis

        data = ["a", "b", "c"]
        rows = [{"emphasis": True}, {}, {"emphasis": False}]
        self.assertEqual(repeat_emphasis(data, rows), ["a", "b", "c", "a"])
        self.assertEqual(data, ["a", "b", "c"])
        with self.assertRaises(TypeError):
            repeat_emphasis(data, [{"emphasis": "false"}] * 3)
        pair = [
            {"text": "Полёт в облаках", "marked": "Полёт в облака́х", "emphasis": True}
        ]
        actual = repeat_emphasis(["original"], pair, lambda batch: [batch[0]["text"]])
        self.assertEqual(actual, ["original", "Полёт в облака́х"])
        with self.assertRaises(ValueError):
            repeat_emphasis(["original"], [dict(pair[0], marked="Листья")], list)

    def test_merge_and_gradient(self):
        import torch
        from export_model import merge
        from train import LoRA

        torch.manual_seed(12)
        layer = torch.nn.Linear(8, 6, bias=False).requires_grad_(False)
        module = LoRA(layer, rank=2)
        x = torch.randn(4, 8)
        torch.testing.assert_close(module(x), layer(x))
        module(x).square().sum().backward()
        self.assertIsNone(layer.weight.grad)
        self.assertGreater(float(module.right.grad.norm()), 0.0)
        with torch.no_grad():
            module.right.normal_()
            combined = merge(layer.weight, module.left, module.right)
            torch.testing.assert_close(module(x), x @ combined.T)

    def test_batch_coverage(self):
        import random

        from train import batches

        data = [(list(range(i + 1)), i) for i in range(37)]
        blocks = batches(data, 3, random.Random(123))
        self.assertEqual(
            sorted(i for batch in blocks for _, i in batch), list(range(37))
        )
        self.assertLessEqual(max(map(len, blocks)), 3)


if __name__ == "__main__":
    unittest.main()
