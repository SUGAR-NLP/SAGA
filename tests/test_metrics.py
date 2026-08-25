import unittest

from saga.metrics import evaluate, metric_for_query


class MetricTests(unittest.TestCase):
    def test_single_relevant_document_metrics(self) -> None:
        qrels = {"d2": 1}
        ranked = ["d1", "d2", "d3"]
        self.assertEqual(metric_for_query("mrr", qrels, ranked), 0.5)
        self.assertEqual(metric_for_query("hit@1", qrels, ranked), 0.0)
        self.assertEqual(metric_for_query("hit@2", qrels, ranked), 1.0)
        self.assertEqual(metric_for_query("recall@2", qrels, ranked), 1.0)

    def test_evaluate_reports_query_count(self) -> None:
        result = evaluate(
            {"q1": {"d1": 1}}, {"q1": ["d1"]}, metrics=("ndcg@10", "mrr")
        )
        self.assertEqual(result["num_eval_qids"], 1)
        self.assertAlmostEqual(float(result["ndcg@10"]), 1.0)
        self.assertAlmostEqual(float(result["mrr"]), 1.0)


if __name__ == "__main__":
    unittest.main()
