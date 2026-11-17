"""
HydroInspect - RAG Knowledge Base Router
Provides domain-grounded retrieval from official CWC and DRIP dam safety manuals.
Returns structured citations, page numbers, and abstention notices.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException

from backend.app.schemas.schemas import RAGQueryRequest, RAGResponse
from backend.app.services.rag_evaluation import evaluate_rag
from backend.app.services.rag_service import RAGService

router = APIRouter(prefix="/api/rag", tags=["RAG Knowledge Base"])

_rag_service: Optional[RAGService] = None

def get_rag_service():
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


@router.post("/query", response_model=RAGResponse)
def query_guidelines(
    req: RAGQueryRequest,
    rag: RAGService = Depends(get_rag_service)
):
    result = rag.generate_grounded_answer(
        query=req.query,
        defect_type=req.defect_type,
        component_type=req.component_type
    )
    return result


@router.get("/evaluation")
def evaluate_guideline_retrieval(rag: RAGService = Depends(get_rag_service)):
    return evaluate_rag(rag)


@router.get("/guidelines")
def list_available_guidelines(rag: RAGService = Depends(get_rag_service)):
    docs = {}
    seen_sections = set()
    for chunk in rag.chunks:
        doc_id = chunk["doc_id"]
        section_key = (doc_id, chunk["section_id"])
        if section_key in seen_sections:
            continue
        seen_sections.add(section_key)
        if doc_id not in docs:
            docs[doc_id] = {
                "id": doc_id,
                "title": chunk["doc_title"],
                "authority": chunk["authority"],
                "publication_date": chunk["pub_date"],
                "total_sections": 0,
                "sections": []
            }
        docs[doc_id]["total_sections"] += 1
        docs[doc_id]["sections"].append({
            "section_id": chunk["section_id"],
            "section_name": chunk["section_name"],
            "page_number": chunk["page_number"],
            "tags": chunk["tags"]
        })

    return list(docs.values())
