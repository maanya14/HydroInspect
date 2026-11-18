"""
HydroInspect - Domain-Grounded RAG Service
Grounds technical and safety guidance in the ingested dam-safety manuals.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import scipy
from scipy import sparse
from rank_bm25 import BM25Okapi
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer


INDEX_FORMAT_VERSION = 2
CHUNKER_VERSION = 1
CHUNK_TARGET_WORDS = 400
CHUNK_MAX_WORDS = 500
CHUNK_OVERLAP_WORDS = 60

_LEGACY_TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9_\-]{2,}\b")
_BM25_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"[A-Za-z][A-Za-z0-9]*(?:[-_/][A-Za-z0-9]+)*(?:\.\d+(?:\.\d+)*)?"
    r"|\d+(?:\.\d+)*(?:[-/][A-Za-z0-9]+)*"
    r")(?![A-Za-z0-9_])"
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
BM25_K1 = 1.5
BM25_B = 0.75
BM25_EPSILON = 0.25
METADATA_BOOST_PER_MATCH = 0.25
MAX_METADATA_BOOST = 1.5
_STOP_WORDS = {
    "the", "and", "is", "in", "to", "of", "for", "with", "on", "at", "by", "from",
    "an", "be", "this", "that", "are", "or", "as", "was", "but", "not", "have", "has",
}


def _tokenize_text(text: str) -> List[str]:
    tokens = _LEGACY_TOKEN_PATTERN.findall(text.lower())
    return [token for token in tokens if token not in _STOP_WORDS]


def _tokenize_bm25_text(text: str) -> List[str]:
    tokens = _BM25_TOKEN_PATTERN.findall(text.lower())
    return [token for token in tokens if token not in _STOP_WORDS]


class RAGService:
    def __init__(
        self,
        kb_path: Optional[str] = None,
        index_dir: Optional[str] = None,
    ):
        using_default_kb = kb_path is None
        base_dir = Path(__file__).resolve().parent.parent.parent
        if using_default_kb:
            kb_path = str(base_dir / "knowledge_base" / "cwc_drip_guidelines.json")

        self.kb_path = Path(kb_path).resolve()
        if index_dir is not None:
            self.index_dir = Path(index_dir).resolve()
        elif using_default_kb:
            self.index_dir = base_dir / "data" / "rag_index" / self.kb_path.stem
        else:
            self.index_dir = self.kb_path.parent / f".{self.kb_path.stem}_rag_index"

        self.chunks: List[Dict[str, Any]] = []
        self.source_sections: List[Dict[str, Any]] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.bm25_index: Optional[BM25Okapi] = None
        self.document_term_matrix = sparse.csr_matrix((0, 0), dtype=np.float64)
        self._load_and_index()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return _tokenize_bm25_text(text)

    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())

    def _chunk_section(self, content: str) -> List[str]:
        paragraphs = [
            re.sub(r"\s+", " ", paragraph).strip()
            for paragraph in re.split(r"\n\s*\n", content)
            if paragraph.strip()
        ]
        statements = []
        for paragraph in paragraphs:
            statements.extend(
                sentence.strip()
                for sentence in _SENTENCE_BOUNDARY.split(paragraph)
                if sentence.strip()
            )
        if not statements:
            return []

        chunks = []
        start = 0
        while start < len(statements):
            end = start
            word_count = 0
            while end < len(statements):
                statement_words = self._word_count(statements[end])
                if end > start and word_count + statement_words > CHUNK_MAX_WORDS:
                    break
                word_count += statement_words
                end += 1
                if word_count >= CHUNK_TARGET_WORDS:
                    break

            chunks.append(" ".join(statements[start:end]))
            if end >= len(statements):
                break

            next_start = end
            overlap_words = 0
            while next_start > start and overlap_words < CHUNK_OVERLAP_WORDS:
                next_start -= 1
                overlap_words += self._word_count(statements[next_start])
            if next_start == start:
                next_start = end
            start = next_start

        return chunks

    def _read_source(self) -> Tuple[Dict[str, Any], str]:
        if not self.kb_path.is_file():
            raise FileNotFoundError(f"RAG knowledge base not found: {self.kb_path}")
        source_bytes = self.kb_path.read_bytes()
        data = json.loads(source_bytes.decode("utf-8"))
        return data, hashlib.sha256(source_bytes).hexdigest()

    def _make_source_sections(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        sections = []
        for document_index, document in enumerate(documents):
            document_id = document.get("id") or f"document-{document_index + 1}"
            for section_index, section in enumerate(document.get("sections", [])):
                section_id = section.get("section_id") or f"{document_id}-section-{section_index + 1}"
                sections.append({
                    "document_id": document_id,
                    "document_title": document.get("title") or "",
                    "authority": document.get("authority") or "",
                    "publication_date": document.get("publication_date"),
                    "section_id": section_id,
                    "section_name": section.get("section_name") or "",
                    "original_page_number": section.get("page_number"),
                    "tags": list(section.get("tags") or []),
                    "content": str(section.get("content") or "").strip(),
                })
        return sections

    @staticmethod
    def _vectorizer_text(chunk: Dict[str, Any]) -> str:
        return " ".join([
            chunk["content"],
            " ".join(chunk["tags"]),
            chunk["section_name"],
        ])

    @staticmethod
    def _bm25_text(chunk: Dict[str, Any]) -> str:
        return " ".join([
            chunk["section_id"],
            chunk["content"],
            " ".join(chunk["tags"]),
            chunk["section_name"],
        ])

    def _build_chunks(self) -> List[Dict[str, Any]]:
        chunks = []
        for section in self.source_sections:
            for chunk_number, content in enumerate(self._chunk_section(section["content"]), start=1):
                chunk_id = f"{section['document_id']}:{section['section_id']}:{chunk_number:04d}"
                chunks.append({
                    **section,
                    "chunk_id": chunk_id,
                    "content": content,
                    # Keep aliases used by existing API consumers.
                    "doc_id": section["document_id"],
                    "doc_title": section["document_title"],
                    "page_number": section["original_page_number"],
                    "pub_date": section["publication_date"],
                })
        return chunks

    def _index_fingerprint(self, data: Dict[str, Any], source_hash: str) -> Dict[str, Any]:
        return {
            "index_format_version": INDEX_FORMAT_VERSION,
            "chunker_version": CHUNKER_VERSION,
            "knowledge_base_version": data.get("knowledge_base_version"),
            "source_sha256": source_hash,
            "chunking": {
                "target_words": CHUNK_TARGET_WORDS,
                "max_words": CHUNK_MAX_WORDS,
                "overlap_words": CHUNK_OVERLAP_WORDS,
                "boundary_strategy": "section-paragraph-sentence",
            },
            "vectorizer": {
                "tokenizer": "hydroinspect_tokenizer_v1",
                "norm": "l2",
                "smooth_idf": True,
                "sublinear_tf": False,
                "scikit_learn_version": sklearn_version,
                "scipy_version": scipy.__version__,
                "joblib_version": joblib.__version__,
            },
            "bm25": {
                "implementation": "rank-bm25.BM25Okapi",
                "version": "0.2.2",
                "tokenizer": "hydroinspect_tokenizer_v2",
                "k1": BM25_K1,
                "b": BM25_B,
                "epsilon": BM25_EPSILON,
            },
        }

    def _cache_paths(self) -> Dict[str, Path]:
        return {
            "manifest": self.index_dir / "manifest.json",
            "chunks": self.index_dir / "chunks.json",
            "vocabulary": self.index_dir / "vocabulary.json",
            "idf": self.index_dir / "idf.json",
            "matrix": self.index_dir / "document_term_matrix.npz",
            "vectorizer": self.index_dir / "vectorizer.joblib",
            "bm25": self.index_dir / "bm25_index.joblib",
        }

    def _cache_is_current(self, fingerprint: Dict[str, Any]) -> bool:
        paths = self._cache_paths()
        if not all(path.is_file() for path in paths.values()):
            return False
        try:
            with paths["manifest"].open("r", encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
        except json.JSONDecodeError:
            return False
        if not isinstance(manifest, dict):
            return False
        return manifest.get("fingerprint") == fingerprint

    def _load_cached_index(self) -> None:
        paths = self._cache_paths()
        with paths["chunks"].open("r", encoding="utf-8") as chunks_file:
            self.chunks = json.load(chunks_file)
        with paths["vocabulary"].open("r", encoding="utf-8") as vocabulary_file:
            self.vocabulary = {
                term: int(index) for term, index in json.load(vocabulary_file).items()
            }
        with paths["idf"].open("r", encoding="utf-8") as idf_file:
            self.idf = {term: float(value) for term, value in json.load(idf_file).items()}
        self.vectorizer = joblib.load(paths["vectorizer"])
        self.document_term_matrix = sparse.load_npz(paths["matrix"]).tocsr()
        self.bm25_index = joblib.load(paths["bm25"])

        expected_shape = (len(self.chunks), len(self.vocabulary))
        if self.document_term_matrix.shape != expected_shape:
            raise ValueError(
                "Persisted RAG matrix dimensions do not match its chunk and vocabulary metadata."
            )
        if set(self.vocabulary) != set(self.idf):
            raise ValueError("Persisted RAG vocabulary and IDF metadata are inconsistent.")
        if len(self.bm25_index.doc_len) != len(self.chunks):
            raise ValueError("Persisted BM25 index dimensions do not match its chunks.")

    def _persist_index(self, fingerprint: Dict[str, Any]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        paths = self._cache_paths()
        with tempfile.TemporaryDirectory(prefix="rag-index-", dir=str(self.index_dir)) as temp_path:
            temp_dir = Path(temp_path)
            with (temp_dir / "chunks.json").open("w", encoding="utf-8") as chunks_file:
                json.dump(self.chunks, chunks_file, ensure_ascii=False)
            with (temp_dir / "vocabulary.json").open("w", encoding="utf-8") as vocabulary_file:
                json.dump(self.vocabulary, vocabulary_file, ensure_ascii=False, sort_keys=True)
            with (temp_dir / "idf.json").open("w", encoding="utf-8") as idf_file:
                json.dump(self.idf, idf_file, ensure_ascii=False, sort_keys=True)
            joblib.dump(self.vectorizer, temp_dir / "vectorizer.joblib", compress=3)
            joblib.dump(self.bm25_index, temp_dir / "bm25_index.joblib", compress=3)
            sparse.save_npz(temp_dir / "document_term_matrix.npz", self.document_term_matrix)
            with (temp_dir / "manifest.json").open("w", encoding="utf-8") as manifest_file:
                json.dump({
                    "fingerprint": fingerprint,
                    "chunk_count": len(self.chunks),
                    "vocabulary_size": len(self.vocabulary),
                }, manifest_file, ensure_ascii=False, indent=2)

            for name in ("chunks", "vocabulary", "idf", "matrix", "vectorizer", "bm25"):
                os.replace(temp_dir / paths[name].name, paths[name])
            os.replace(temp_dir / paths["manifest"].name, paths["manifest"])

    def _load_and_index(self) -> None:
        data, source_hash = self._read_source()
        documents = data.get("documents", [])
        self.source_sections = self._make_source_sections(documents)
        if not self.source_sections:
            raise ValueError(f"RAG knowledge base contains no sections: {self.kb_path}")

        fingerprint = self._index_fingerprint(data, source_hash)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self._cache_is_current(fingerprint):
            self._load_cached_index()
            print(f"[RAG] Loaded persisted index: {len(self.chunks)} chunks.")
            return

        self.chunks = self._build_chunks()
        if not self.chunks:
            raise ValueError(f"RAG knowledge base contains no searchable content: {self.kb_path}")

        self.vectorizer = TfidfVectorizer(
            tokenizer=_tokenize_text,
            token_pattern=None,
            lowercase=False,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
        )
        corpus = [self._vectorizer_text(chunk) for chunk in self.chunks]
        self.document_term_matrix = self.vectorizer.fit_transform(corpus).tocsr()
        self.bm25_index = BM25Okapi(
            [self._tokenize(self._bm25_text(chunk)) for chunk in self.chunks],
            k1=BM25_K1,
            b=BM25_B,
            epsilon=BM25_EPSILON,
        )
        self.vocabulary = {
            term: int(index) for term, index in self.vectorizer.vocabulary_.items()
        }
        self.idf = {
            term: float(self.vectorizer.idf_[index])
            for term, index in self.vocabulary.items()
        }
        self._persist_index(fingerprint)
        print(
            f"[RAG] Rebuilt persisted index: {len(self.chunks)} chunks "
            f"across {len(documents)} guidelines."
        )

    @staticmethod
    def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        minimum = float(np.min(scores))
        maximum = float(np.max(scores))
        if maximum - minimum <= np.finfo(float).eps:
            return np.ones_like(scores) if maximum > 0 else np.zeros_like(scores)
        return (scores - minimum) / (maximum - minimum)

    def search(
        self,
        query: str,
        defect_type: Optional[str] = None,
        component_type: Optional[str] = None,
        top_k: int = 3,
        threshold: float = 0.12,
        retrieval_mode: str = "E1",
    ) -> List[Dict[str, Any]]:
        """Search persisted indexes using the requested benchmark scoring configuration."""
        if retrieval_mode not in {"E1", "E2", "E3", "E4"}:
            raise ValueError(f"Unknown RAG retrieval mode: {retrieval_mode}")
        if (
            not self.chunks
            or self.vectorizer is None
            or self.bm25_index is None
            or top_k <= 0
        ):
            return []

        extended_query = query
        if defect_type:
            extended_query += f" {defect_type}"
        if component_type:
            extended_query += f" {component_type}"

        needs_tfidf = retrieval_mode in {"E1", "E3", "E4"}
        needs_lexical = retrieval_mode in {"E1", "E4"}
        tfidf_query_tokens = _tokenize_text(extended_query) if needs_lexical else []
        bm25_query_tokens = self._tokenize(extended_query) if retrieval_mode != "E1" else []
        if not tfidf_query_tokens and not bm25_query_tokens:
            return []

        if needs_tfidf:
            query_vector = self.vectorizer.transform([extended_query])
            # Both the persisted corpus rows and transformed query are L2-normalized.
            cosine_scores = np.asarray(
                (query_vector @ self.document_term_matrix.T).toarray()
            ).ravel()
        else:
            cosine_scores = np.zeros(len(self.chunks), dtype=float)

        bm25_scores = (
            np.asarray(self.bm25_index.get_scores(bm25_query_tokens), dtype=float)
            if retrieval_mode != "E1"
            else np.zeros(len(self.chunks), dtype=float)
        )
        lexical_scores = np.zeros(len(self.chunks), dtype=float)
        if needs_lexical:
            query_token_set = set(tfidf_query_tokens)
            lexical_denominator = (
                sum(self.idf.get(token, 1.0) for token in tfidf_query_tokens) + 1e-6
            )
            matrix_indices = self.document_term_matrix.indices
            matrix_indptr = self.document_term_matrix.indptr
            for index in range(len(self.chunks)):
                row_features = set(
                    matrix_indices[matrix_indptr[index]:matrix_indptr[index + 1]]
                )
                lexical_numerator = sum(
                    self.idf.get(token, 1.0)
                    for token in query_token_set
                    if self.vocabulary.get(token) in row_features
                )
                lexical_scores[index] = lexical_numerator / lexical_denominator

        if retrieval_mode == "E1":
            combined_scores = 0.55 * cosine_scores + 0.45 * lexical_scores
        else:
            normalized_cosine = self._min_max_normalize(cosine_scores)
            normalized_bm25 = self._min_max_normalize(bm25_scores)
            if retrieval_mode == "E2":
                combined_scores = normalized_bm25
            elif retrieval_mode == "E3":
                combined_scores = 0.5 * normalized_cosine + 0.5 * normalized_bm25
            else:
                normalized_lexical = self._min_max_normalize(lexical_scores)
                combined_scores = (
                    0.40 * normalized_cosine
                    + 0.35 * normalized_bm25
                    + 0.25 * normalized_lexical
                )

        scored_results = []

        for index, chunk in enumerate(self.chunks):
            chunk_tags = {tag.lower() for tag in chunk["tags"]}
            metadata_matches = int(bool(defect_type and defect_type.lower() in chunk_tags))
            metadata_matches += int(
                bool(component_type and component_type.lower() in chunk_tags)
            )
            boost = min(
                MAX_METADATA_BOOST,
                1.0 + METADATA_BOOST_PER_MATCH * metadata_matches,
            )

            hybrid_score = combined_scores[index] * boost
            if hybrid_score >= threshold:
                scored_results.append((hybrid_score, chunk))

        scored_results.sort(key=lambda result: result[0], reverse=True)
        top_results = []
        seen_chunk_ids = set()
        for score, chunk in scored_results:
            if chunk["chunk_id"] in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk["chunk_id"])
            page_number = chunk["original_page_number"]
            citation = (
                f"[{chunk['authority']} - {chunk['document_title']}, "
                f"Section: {chunk['section_name']} ({chunk['section_id']}), "
                f"Page: {page_number}]"
            )
            top_results.append({
                "score": round(float(score), 3),
                "citation": citation,
                "document_id": chunk["document_id"],
                "document_title": chunk["document_title"],
                "authority": chunk["authority"],
                "section_id": chunk["section_id"],
                "section_name": chunk["section_name"],
                "chunk_id": chunk["chunk_id"],
                "original_page_number": page_number,
                "page_number": page_number,
                "excerpt": chunk["content"],
                "tags": chunk["tags"],
            })
            if len(top_results) >= top_k:
                break

        return top_results

    def generate_grounded_answer(
        self,
        query: str,
        defect_type: Optional[str] = None,
        component_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes authoritative dam safety guidance while strictly abstaining when evidence is absent.
        """
        results = self.search(query, defect_type=defect_type, component_type=component_type, top_k=2)

        if not results:
            return {
                "answer_type": "ABSTAIN",
                "answer": (
                    "Sufficient authoritative evidence is not available in the ingested CWC/DRIP dam safety manuals "
                    "for this specific query. A certified dam safety engineer must be consulted for site-specific verification."
                ),
                "citations": [],
                "confidence": 0.0,
                "disclaimer": "HydroInspect does not generate ungrounded technical advice."
            }

        citations = [result["citation"] for result in results]
        top_result = results[0]
        answer = (
            f"**Authoritative Guidance from {top_result['authority']}:**\n\n"
            f"{top_result['excerpt']}\n\n"
            f"**Synthesis for Inspector:**\n"
            f"- For observed visible {defect_type or 'surface distress'} in concrete hydropower assets, "
            f"consult the regulatory criteria in {top_result['section_name']}.\n"
            f"- Statutory compliance requires documenting defect dimensions, checking seepage activity, "
            f"and verifying whether crack aperture exceeds the 0.5 mm or 2.0 mm severity thresholds."
        )

        return {
            "answer_type": "GROUNDED_GUIDANCE",
            "answer": answer,
            "citations": citations,
            "evidence_excerpts": results,
            "top_score": results[0]["score"],
            "disclaimer": (
                "Notice: Guidance is retrieved from published Central Water Commission (CWC) and DRIP standards. "
                "Final maintenance and remediation decisions require review by a licensed dam safety specialist."
            )
        }
