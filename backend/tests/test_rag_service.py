import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.services.rag_service import RAGService


def write_knowledge_base(path: Path, content: str, page_number: int = 17) -> None:
    data = {
        "knowledge_base_version": "test-1",
        "documents": [{
            "id": "test-doc",
            "title": "Test dam manual",
            "authority": "Test authority",
            "sections": [{
                "section_id": "TEST-SEC-1",
                "section_name": "Seepage monitoring",
                "page_number": page_number,
                "content": content,
                "tags": ["seepage"],
            }],
        }],
    }
    path.write_text(json.dumps(data), encoding="utf-8")


class RAGServiceTests(unittest.TestCase):
    def test_long_section_chunks_keep_complete_statements_and_overlap(self):
        statements = [
            f"Statement{index} " + "technical " * 68 + "criterion."
            for index in range(8)
        ]
        service = object.__new__(RAGService)

        chunks = service._chunk_section(" ".join(statements))

        self.assertEqual(len(chunks), 2)
        first_words = len(chunks[0].split())
        second_words = len(chunks[1].split())
        self.assertGreaterEqual(first_words, 300)
        self.assertLessEqual(first_words, 500)
        overlap_words = len(statements[5].split())
        self.assertGreaterEqual(overlap_words, 50)
        self.assertLessEqual(overlap_words, 75)
        self.assertIn("Statement5", chunks[0])
        self.assertTrue(chunks[1].startswith(statements[5]))
        self.assertTrue(chunks[1].endswith("criterion."))

    def test_persisted_index_reloads_and_source_changes_invalidate_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            kb_path = root / "kb.json"
            index_dir = root / "index"
            write_knowledge_base(kb_path, "Seepage monitoring uses piezometers.")

            first = RAGService(str(kb_path), str(index_dir))
            first_matrix = first.document_term_matrix.toarray()
            self.assertTrue((index_dir / "document_term_matrix.npz").is_file())
            self.assertTrue((index_dir / "vectorizer.joblib").is_file())
            self.assertTrue((index_dir / "vocabulary.json").is_file())
            self.assertTrue((index_dir / "idf.json").is_file())

            with patch.object(TfidfVectorizer, "fit_transform", side_effect=AssertionError):
                second = RAGService(str(kb_path), str(index_dir))
            self.assertEqual(second.document_term_matrix.toarray().tolist(), first_matrix.tolist())
            self.assertEqual(second.chunks[0]["chunk_id"], first.chunks[0]["chunk_id"])

            (index_dir / "manifest.json").write_text("{stale", encoding="utf-8")
            rebuilt = RAGService(str(kb_path), str(index_dir))
            self.assertEqual(rebuilt.document_term_matrix.toarray().tolist(), first_matrix.tolist())

            write_knowledge_base(
                kb_path,
                "Seepage monitoring uses piezometers and drainage galleries.",
                page_number=19,
            )
            updated = RAGService(str(kb_path), str(index_dir))
            result = updated.search("drainage galleries", top_k=1, threshold=0)

            self.assertEqual(updated.chunks[0]["original_page_number"], 19)
            self.assertIn("Page: 19", result[0]["citation"])
            self.assertNotEqual(updated.document_term_matrix.shape, first.document_term_matrix.shape)
            self.assertEqual(updated.chunks[0]["document_id"], "test-doc")
            self.assertEqual(updated.chunks[0]["section_id"], "TEST-SEC-1")


if __name__ == "__main__":
    unittest.main()
