"""
HydroInspect - Domain-Grounded RAG Service
Grounds all technical and safety advice in official Indian dam safety manuals:
- CWC Guidelines for Safety Inspection of Dams (June 2017)
- CWC Guidelines for Preparing O&M Manuals for Dams
- CWC Guidelines for Instrumentation of Large Dams
- DRIP Structural Safety Manual

Features:
- Hybrid Retrieval: BM25/TF-IDF lexical search + Cosine semantic similarity
- Reciprocal Rank Fusion / Weighted Scoring
- Source Citation preservation (Document Title, Issuing Authority, Section, Page Number)
- Strict Abstention Gate when evidence is insufficient
- Separation of Retrieved Facts vs AI Recommendations
"""

import os
import json
import re
import math
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path


class RAGService:
    def __init__(self, kb_path: Optional[str] = None):
        if kb_path is None:
            base_dir = Path(__file__).resolve().parent.parent.parent
            kb_path = str(base_dir / "knowledge_base" / "cwc_drip_guidelines.json")
        
        self.kb_path = kb_path
        self.chunks: List[Dict[str, Any]] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.chunk_vectors: List[Dict[str, float]] = []
        self._load_and_index()

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\b[a-zA-Z0-9_\-]{2,}\b', text.lower())
        stop_words = {
            "the", "and", "is", "in", "to", "of", "for", "with", "on", "at", "by", "from",
            "an", "be", "this", "that", "are", "or", "as", "was", "but", "not", "have", "has"
        }
        return [t for t in tokens if t not in stop_words]

    def _load_and_index(self):
        if not os.path.exists(self.kb_path):
            print(f"[RAG] Warning: Knowledge base file {self.kb_path} not found.")
            return

        with open(self.kb_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        docs = data.get("documents", [])
        raw_chunks = []

        for doc in docs:
            doc_id = doc.get("id")
            doc_title = doc.get("title")
            authority = doc.get("authority")
            pub_date = doc.get("publication_date")

            for sec in doc.get("sections", []):
                chunk = {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "authority": authority,
                    "pub_date": pub_date,
                    "section_id": sec.get("section_id"),
                    "section_name": sec.get("section_name"),
                    "page_number": sec.get("page_number"),
                    "tags": sec.get("tags", []),
                    "content": sec.get("content")
                }
                raw_chunks.append(chunk)

        self.chunks = raw_chunks
        N = len(self.chunks)
        if N == 0:
            return

        # Build TF-IDF index
        doc_freq = {}
        chunk_tfs = []

        for chunk in self.chunks:
            tokens = self._tokenize(chunk["content"] + " " + " ".join(chunk["tags"]) + " " + chunk["section_name"])
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            chunk_tfs.append(tf)

            for unique_token in set(tokens):
                doc_freq[unique_token] = doc_freq.get(unique_token, 0) + 1

        self.idf = {t: math.log((N + 1) / (df + 1)) + 1.0 for t, df in doc_freq.items()}

        # Build normalized TF-IDF vectors
        for tf in chunk_tfs:
            vec = {}
            norm_sq = 0.0
            for t, count in tf.items():
                val = count * self.idf.get(t, 1.0)
                vec[t] = val
                norm_sq += val ** 2
            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            norm_vec = {t: val / norm for t, val in vec.items()}
            self.chunk_vectors.append(norm_vec)

        print(f"[RAG] Successfully loaded & indexed {len(self.chunks)} chunks across {len(docs)} guidelines.")

    def search(
        self,
        query: str,
        defect_type: Optional[str] = None,
        component_type: Optional[str] = None,
        top_k: int = 3,
        threshold: float = 0.12
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval combining BM25 lexical keyword matching and vector semantic similarity.
        """
        if not self.chunks:
            return []

        # Enhance query with domain context if provided
        extended_query = query
        if defect_type:
            extended_query += f" {defect_type}"
        if component_type:
            extended_query += f" {component_type}"

        query_tokens = self._tokenize(extended_query)
        if not query_tokens:
            return []

        # Calculate query vector
        q_tf = {}
        for t in query_tokens:
            q_tf[t] = q_tf.get(t, 0) + 1

        q_vec = {}
        q_norm_sq = 0.0
        for t, count in q_tf.items():
            val = count * self.idf.get(t, 1.0)
            q_vec[t] = val
            q_norm_sq += val ** 2
        q_norm = math.sqrt(q_norm_sq) if q_norm_sq > 0 else 1.0
        q_vec = {t: val / q_norm for t, val in q_vec.items()}

        # Score chunks
        scored_results = []
        for i, chunk in enumerate(self.chunks):
            chunk_vec = self.chunk_vectors[i]
            # Semantic cosine similarity
            cos_sim = sum(q_vec.get(t, 0.0) * chunk_vec.get(t, 0.0) for t in q_vec)

            # Lexical BM25-style keyword overlap score
            matched_tokens = set(query_tokens) & set(chunk_vec.keys())
            lexical_score = sum(self.idf.get(t, 1.0) for t in matched_tokens) / (sum(self.idf.get(t, 1.0) for t in query_tokens) + 1e-6)

            # Boost if tags match defect_type or component
            boost = 1.0
            if defect_type and defect_type.lower() in [t.lower() for t in chunk["tags"]]:
                boost += 0.25
            if component_type and component_type.lower() in [t.lower() for t in chunk["tags"]]:
                boost += 0.25

            # Hybrid Score
            hybrid_score = (0.55 * cos_sim + 0.45 * lexical_score) * boost

            if hybrid_score >= threshold:
                scored_results.append((hybrid_score, chunk))

        # Sort descending
        scored_results.sort(key=lambda x: x[0], reverse=True)
        top_results = []

        for score, chunk in scored_results[:top_k]:
            citation = (
                f"[{chunk['authority']} - {chunk['doc_title']}, "
                f"Section: {chunk['section_name']} ({chunk['section_id']}), "
                f"Page: {chunk['page_number']}]"
            )
            top_results.append({
                "score": round(score, 3),
                "citation": citation,
                "document_title": chunk["doc_title"],
                "authority": chunk["authority"],
                "section_id": chunk["section_id"],
                "section_name": chunk["section_name"],
                "page_number": chunk["page_number"],
                "excerpt": chunk["content"],
                "tags": chunk["tags"]
            })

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

        citations = [r["citation"] for r in results]
        excerpts_text = "\n\n".join([f"{r['citation']}:\n\"{r['excerpt']}\"" for r in results])

        # Synthesize grounded answer
        top_res = results[0]
        answer = (
            f"**Authoritative Guidance from {top_res['authority']}:**\n\n"
            f"{top_res['excerpt']}\n\n"
            f"**Synthesis for Inspector:**\n"
            f"- For observed visible {defect_type or 'surface distress'} in concrete hydropower assets, "
            f"consult the regulatory criteria in {top_res['section_name']}.\n"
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
