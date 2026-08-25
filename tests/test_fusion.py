import unittest

from saga.fusion import minmax_normalize, weighted_fusion


class FusionTests(unittest.TestCase):
    def test_minmax_normalization_is_per_query(self) -> None:
        normalized = minmax_normalize({"q1": {"a": 2.0, "b": 4.0}})
        self.assertEqual(normalized, {"q1": {"a": 0.0, "b": 1.0}})

    def test_weighted_fusion_uses_union_of_documents(self) -> None:
        fused = weighted_fusion(
            {"q1": {"a": 0.0, "b": 1.0}},
            {"q1": {"b": 0.0, "c": 1.0}},
            alpha=0.6,
        )
        self.assertEqual(set(fused["q1"]), {"a", "b", "c"})
        self.assertAlmostEqual(fused["q1"]["a"], 0.0)
        self.assertAlmostEqual(fused["q1"]["b"], 0.6)
        self.assertAlmostEqual(fused["q1"]["c"], 0.4)

    def test_weighted_fusion_rejects_invalid_alpha(self) -> None:
        with self.assertRaises(ValueError):
            weighted_fusion({}, {}, alpha=1.1)


if __name__ == "__main__":
    unittest.main()
