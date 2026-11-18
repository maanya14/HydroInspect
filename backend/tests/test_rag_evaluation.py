import unittest

from backend.app.services.rag_evaluation import evaluate_rag


class FakeRAGService:
    chunks = [{}, {}, {}]

    def __init__(self):
        self.results = {
            "first query": {
                "retrieved": [{"section_id": "S1"}],
                "answer": {
                    "answer": (
                        "Cracks require routine monitoring and photographic documentation. "
                        "The moon consists entirely of cheese."
                    ),
                    "citations": ["citation-S1"],
                    "evidence_excerpts": [{
                        "section_id": "S1",
                        "citation": "citation-S1",
                        "excerpt": "Cracks require routine monitoring and photographic documentation.",
                    }],
                },
            },
            "second query": {
                "retrieved": [{"section_id": "S3"}],
                "answer": {
                    "answer": "Inspectors must measure seepage in drainage galleries.",
                    "citations": [],
                    "evidence_excerpts": [{
                        "section_id": "S3",
                        "citation": "citation-S3",
                        "excerpt": "Inspectors must measure seepage in drainage galleries and record changes.",
                    }],
                },
            },
        }

    def search(self, query, top_k, retrieval_mode="E1"):
        result = self.results.get(query)
        return result["retrieved"][:top_k] if result else []

    def generate_grounded_answer(self, query):
        result = self.results.get(query)
        return result["answer"] if result else {
            "answer": "",
            "citations": [],
            "evidence_excerpts": [],
        }


class RAGEvaluationTests(unittest.TestCase):
    def test_metrics_use_labeled_retrieval_citations_and_claim_support(self):
        cases = [
            {"id": "first", "query": "first query", "relevant_section_ids": ["S1", "S2"]},
            {"id": "second", "query": "second query", "relevant_section_ids": ["S3"]},
        ]

        result = evaluate_rag(FakeRAGService(), cases=cases, top_k=3)

        self.assertEqual(result["metrics"]["retrieval_recall"], 0.75)
        self.assertEqual(result["metrics"]["citation_accuracy"], 0.5)
        self.assertEqual(result["metrics"]["groundedness"], 0.6667)
        self.assertEqual(result["metrics"]["unsupported_claim_rate"], 0.3333)
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["retrieval_variant_benchmark"]["production_default"], "E1")
        self.assertEqual(
            [variant["id"] for variant in result["retrieval_variant_benchmark"]["variants"]],
            ["E1", "E2", "E3", "E4"],
        )
        self.assertEqual(result["retrieval_variant_benchmark"]["case_count"], 3)

    def test_empty_evaluation_set_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_rag(FakeRAGService(), cases=[])


if __name__ == "__main__":
    unittest.main()
