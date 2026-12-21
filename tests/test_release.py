import ast
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_manual_and_runner_instructions_match(self):
        # Inspect constants without importing torch or loading the encoder.
        tree = ast.parse((ROOT / "src/saga/retrieval.py").read_text(encoding="utf-8"))
        constants = {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        }
        for dataset in ("lexrag", "stard"):
            config = json.loads((ROOT / "configs" / f"{dataset}.json").read_text())
            for stream in ("raw", "structured"):
                self.assertEqual(config[f"{stream}_query_instruction"],
                                 constants[f"{stream.upper()}_INSTRUCTION"])
