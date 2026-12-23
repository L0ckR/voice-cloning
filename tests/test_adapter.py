"""Small synthetic checks with torch and cached Base weights, no chat needed."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipe"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "use the training environment")
class AdapterTests(unittest.TestCase):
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
