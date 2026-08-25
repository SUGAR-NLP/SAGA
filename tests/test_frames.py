import unittest

from saga.frames import document_id, linearize_aaf, linearize_caf, normalize_aaf, raw_query_text


class FrameTests(unittest.TestCase):
    def test_linearize_caf_uses_fixed_labels_and_omits_empty_fields(self) -> None:
        text = linearize_caf(
            {
                "caf": {
                    "case_type": "合同纠纷",
                    "dispute_issues": ["解除合同"],
                    "core_facts": [],
                }
            }
        )
        self.assertEqual(text, "Case type: 合同纠纷\nDispute issues: 解除合同")

    def test_linearize_aaf_accepts_target_subjects_alias(self) -> None:
        text = linearize_aaf(
            {"aaf": {"issue_tags": ["违约"], "target_subjects": ["合同当事人"]}}
        )
        self.assertIn("Issue tags: 违约", text)
        self.assertIn("Target subjects: 合同当事人", text)

    def test_history_query_contains_only_user_turns(self) -> None:
        row = {"history_queries": ["第一问", "第二问"], "query": "当前问题"}
        self.assertEqual(raw_query_text(row, include_history=True), "第一问\n第二问\n当前问题")

    def test_generated_aaf_preserves_docid(self) -> None:
        self.assertEqual(document_id({"docid": "law-1", "name": "示例法"}), "law-1")

    def test_aaf_retrieval_normalization_matches_main_pipeline(self) -> None:
        normalized = normalize_aaf(
            {
                "law_domain": "税收",
                "prerequisites": ["条件一", "条件一"],
                "procedural_scope": ["侦查阶段", "未定义阶段"],
            },
            article_name="示例法第一条",
        )
        self.assertEqual(normalized["law_domain"], "税法")
        self.assertEqual(normalized["prerequisites"], ["条件一"])
        self.assertEqual(normalized["procedural_scope"], ["诉讼中", "一般阶段"])


if __name__ == "__main__":
    unittest.main()
