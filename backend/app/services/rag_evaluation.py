"""Deterministic evaluation for the curated HydroInspect RAG benchmark."""

import json
import re
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Set


_DATASET_PATH = Path(__file__).resolve().parents[2] / "knowledge_base" / "rag_eval_dataset.json"
_RETRIEVAL_DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "knowledge_base" / "rag_retrieval_benchmark.json"
)
_TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9_\-]{2,}\b")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "with",
}
_GROUNDING_TOKEN_COVERAGE_THRESHOLD = 0.5
_VARIANT_LATENCY_REPEATS = 20
_RETRIEVAL_VARIANTS = (
    {"id": "E1", "name": "TF-IDF + IDF overlap", "fusion": "Existing 55:45 scoring"},
    {"id": "E2", "name": "BM25 only", "fusion": "Query-wise min-max normalized BM25"},
    {"id": "E3", "name": "TF-IDF + BM25", "fusion": "50:50 normalized cosine/BM25"},
    {"id": "E4", "name": "TF-IDF + BM25 + IDF overlap", "fusion": "40:35:25 normalized fusion"},
)


def _tokens(text: str) -> Set[str]:
    return {
        token
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOP_WORDS
    }


def _answer_claims(answer: str) -> List[str]:
    claims = []
    for line in answer.splitlines():
        line = line.strip()
        if not line or (line.startswith("**") and line.endswith("**")):
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        for sentence in _SENTENCE_SPLIT_PATTERN.split(line):
            sentence = sentence.strip(" \t-*")
            if len(_tokens(sentence)) >= 4:
                claims.append(sentence)
    return claims


def _grounded_claim_scores(answer: str, evidence: Sequence[Dict[str, Any]]) -> List[bool]:
    evidence_tokens = _tokens(" ".join(str(item.get("excerpt", "")) for item in evidence))
    if not evidence_tokens:
        return [False for _ in _answer_claims(answer)]

    scores = []
    for claim in _answer_claims(answer):
        claim_tokens = _tokens(claim)
        coverage = len(claim_tokens & evidence_tokens) / len(claim_tokens)
        scores.append(coverage >= _GROUNDING_TOKEN_COVERAGE_THRESHOLD)
    return scores


def evaluate_rag(
    rag_service: Any,
    cases: Optional[Sequence[Dict[str, Any]]] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run the labeled benchmark and return aggregate RAG quality metrics."""
    if cases is None:
        with _DATASET_PATH.open("r", encoding="utf-8") as dataset_file:
            dataset = json.load(dataset_file)
        cases = dataset["cases"]
        dataset_name = dataset["dataset_name"]
        dataset_version = dataset["version"]
    else:
        dataset_name = "Custom RAG evaluation set"
        dataset_version = "custom"

    if not cases:
        raise ValueError("The RAG evaluation set must contain at least one case.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    retrieval_recalls = []
    citation_accuracies = []
    grounded_claim_scores = []

    for case in cases:
        query = case["query"]
        relevant_ids = set(case["relevant_section_ids"])
        if not relevant_ids:
            raise ValueError(f"Evaluation case {case.get('id', query)!r} has no relevant sections.")

        retrieved = rag_service.search(query, top_k=top_k)
        retrieved_ids = {item.get("section_id") for item in retrieved}
        retrieval_recalls.append(len(relevant_ids & retrieved_ids) / len(relevant_ids))

        answer = rag_service.generate_grounded_answer(query)
        evidence = answer.get("evidence_excerpts", [])
        citation_sections = {
            item.get("citation"): item.get("section_id")
            for item in evidence
            if item.get("citation")
        }
        citations = answer.get("citations", [])
        if citations:
            valid_citations = sum(
                citation_sections.get(citation) in relevant_ids
                for citation in citations
            )
            citation_accuracies.append(valid_citations / len(citations))
        else:
            citation_accuracies.append(0.0)

        grounded_claim_scores.extend(
            _grounded_claim_scores(answer.get("answer", ""), evidence)
        )

    groundedness = (
        sum(grounded_claim_scores) / len(grounded_claim_scores)
        if grounded_claim_scores else None
    )
    unsupported_claim_rate = 1.0 - groundedness if groundedness is not None else None
    unique_sections = {chunk.get("section_id") for chunk in rag_service.chunks}

    return {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "sample_count": len(cases),
        "retrieval_top_k": top_k,
        "knowledge_base_sections": len(unique_sections),
        "knowledge_base_chunks": len(rag_service.chunks),
        "metrics": {
            "groundedness": round(groundedness, 4) if groundedness is not None else None,
            "citation_accuracy": round(mean(citation_accuracies), 4),
            "unsupported_claim_rate": (
                round(unsupported_claim_rate, 4)
                if unsupported_claim_rate is not None else None
            ),
            "retrieval_recall": round(mean(retrieval_recalls), 4),
        },
        "retrieval_benchmark": evaluate_retrieval_benchmark(rag_service),
        "retrieval_variant_benchmark": evaluate_retrieval_variants(rag_service),
        "methodology": {
            "groundedness": (
                "Fraction of answer claims with at least 50% non-stopword token overlap "
                "with retrieved evidence; a lexical proxy, not semantic entailment."
            ),
            "citation_accuracy": (
                "Per-query fraction of generated citations matching a human-labeled relevant "
                "section; answers with no citations score 0."
            ),
            "unsupported_claim_rate": (
                "Fraction of answer claims below the groundedness token-overlap threshold."
            ),
            "retrieval_recall": (
                f"Macro-average recall of human-labeled relevant sections in the top {top_k} results."
            ),
        },
    }


def evaluate_retrieval_variants(
    rag_service: Any,
    top_k: int = 5,
    latency_repeats: int = _VARIANT_LATENCY_REPEATS,
) -> Dict[str, Any]:
    """Compare E1-E4 on identical relevance labels and time retrieval only."""
    with _RETRIEVAL_DATASET_PATH.open("r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    cases = dataset["cases"]
    if not cases:
        raise ValueError("The retrieval benchmark must contain at least one labeled case.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if latency_repeats < 1:
        raise ValueError("latency_repeats must be at least 1.")

    variant_results = []
    for variant in _RETRIEVAL_VARIANTS:
        precisions = []
        recalls = []
        reciprocal_ranks = []
        citation_accuracies = []
        query_latencies = []

        for case in cases:
            relevant_ids = set(case["relevant_section_ids"])
            if not relevant_ids:
                raise ValueError(f"Benchmark case {case['id']!r} has no relevant section labels.")

            retrieved = []
            sample_latencies = []
            rag_service.search(
                case["query"],
                top_k=top_k,
                retrieval_mode=variant["id"],
            )
            for _ in range(latency_repeats):
                start = perf_counter()
                retrieved = rag_service.search(
                    case["query"],
                    top_k=top_k,
                    retrieval_mode=variant["id"],
                )
                sample_latencies.append((perf_counter() - start) * 1000)

            ranked_section_ids = []
            seen_sections = set()
            for result in retrieved:
                section_id = result.get("section_id")
                if section_id is not None and section_id not in seen_sections:
                    ranked_section_ids.append(section_id)
                    seen_sections.add(section_id)

            hits = len(relevant_ids & set(ranked_section_ids[:top_k]))
            precisions.append(hits / top_k)
            recalls.append(hits / len(relevant_ids))
            reciprocal_ranks.append(next(
                (
                    1.0 / rank
                    for rank, section_id in enumerate(ranked_section_ids[:top_k], start=1)
                    if section_id in relevant_ids
                ),
                0.0,
            ))

            citations = [item.get("section_id") for item in retrieved[:2]]
            citation_accuracies.append(
                sum(section_id in relevant_ids for section_id in citations) / len(citations)
                if citations else 0.0
            )
            query_latencies.append(mean(sample_latencies))

        variant_results.append({
            **variant,
            "metrics": {
                "precision_at_5": round(mean(precisions), 4),
                "recall_at_5": round(mean(recalls), 4),
                "mrr": round(mean(reciprocal_ranks), 4),
                "citation_accuracy": round(mean(citation_accuracies), 4),
                "retrieval_latency_ms": round(mean(query_latencies), 3),
            },
        })

    best_variant = max(
        variant_results,
        key=lambda item: (
            item["metrics"]["mrr"],
            item["metrics"]["recall_at_5"],
            item["metrics"]["citation_accuracy"],
            item["metrics"]["precision_at_5"],
            -item["metrics"]["retrieval_latency_ms"],
        ),
    )
    return {
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "case_count": len(cases),
        "case_ids": [case["id"] for case in cases],
        "unavailable_cases": dataset.get("unavailable_cases", []),
        "case_notes": dataset.get("case_notes", []),
        "top_k": top_k,
        "latency_repeats_per_query": latency_repeats,
        "production_default": "E1",
        "best_observed_variant": best_variant["id"],
        "relevance_unit": "unique section_id",
        "latency_methodology": (
            "Mean elapsed time for one search call after index loading; reported as the "
            "macro-average across labeled queries and repeated searches."
        ),
        "citation_methodology": (
            "Fraction of the top two retrieved chunks whose section IDs are labeled relevant; "
            "these chunks supply the corresponding original-page citations."
        ),
        "selection_methodology": (
            "Best observed variant is ranked by MRR, then Recall@5, citation accuracy, "
            "Precision@5, and lower retrieval latency. This does not change the production default."
        ),
        "variants": variant_results,
    }


def evaluate_retrieval_benchmark(
    rag_service: Any,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate labeled TC cases using section-level relevance judgments."""
    with _RETRIEVAL_DATASET_PATH.open("r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    cases = dataset["cases"]
    if not cases:
        raise ValueError("The retrieval benchmark must contain at least one labeled case.")

    precisions = []
    recalls = []
    reciprocal_ranks = []
    citation_accuracies = []

    for case in cases:
        relevant_ids = set(case["relevant_section_ids"])
        if not relevant_ids:
            raise ValueError(f"Benchmark case {case['id']!r} has no relevant section labels.")

        retrieved = rag_service.search(case["query"], top_k=top_k)
        ranked_section_ids = []
        seen_sections = set()
        for result in retrieved:
            section_id = result.get("section_id")
            if section_id is not None and section_id not in seen_sections:
                ranked_section_ids.append(section_id)
                seen_sections.add(section_id)

        hits = len(relevant_ids & set(ranked_section_ids[:top_k]))
        precisions.append(hits / top_k)
        recalls.append(hits / len(relevant_ids))
        reciprocal_ranks.append(next(
            (
                1.0 / rank
                for rank, section_id in enumerate(ranked_section_ids[:top_k], start=1)
                if section_id in relevant_ids
            ),
            0.0,
        ))

        answer = rag_service.generate_grounded_answer(case["query"])
        evidence_sections = {
            item.get("citation"): item.get("section_id")
            for item in answer.get("evidence_excerpts", [])
            if item.get("citation")
        }
        citations = answer.get("citations", [])
        if citations:
            citation_accuracies.append(
                sum(evidence_sections.get(citation) in relevant_ids for citation in citations)
                / len(citations)
            )
        else:
            citation_accuracies.append(0.0)

    return {
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "case_count": len(cases),
        "case_ids": [case["id"] for case in cases],
        "unavailable_cases": dataset.get("unavailable_cases", []),
        "case_notes": dataset.get("case_notes", []),
        "top_k": top_k,
        "relevance_unit": "unique section_id",
        "metrics": {
            "precision_at_5": round(mean(precisions), 4),
            "recall_at_5": round(mean(recalls), 4),
            "mrr": round(mean(reciprocal_ranks), 4),
            "citation_accuracy": round(mean(citation_accuracies), 4),
        },
        "methodology": {
            "precision_at_5": "Macro-average relevant unique sections in the top 5 divided by 5.",
            "recall_at_5": "Macro-average relevant unique sections retrieved in the top 5 divided by the labeled relevant sections.",
            "mrr": "Mean reciprocal rank of the first relevant section in the top 5.",
            "citation_accuracy": "Macro-average fraction of generated citations pointing to a labeled relevant section; no citations scores 0.",
        },
    }
