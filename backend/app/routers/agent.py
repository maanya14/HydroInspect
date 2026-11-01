"""
HydroInspect - Agentic Inspection Copilot Router
Orchestrates 8 deterministic tools to deliver multi-source infrastructure intelligence.
"""

from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.schemas.schemas import AgentQueryRequest, AgentResponse
from backend.app.services.agent_service import AgenticInspectionCopilot
from backend.app.routers.rag import get_rag_service
from backend.app.routers.inspections import get_cv_service

router = APIRouter(prefix="/api/agent", tags=["Agentic Inspection Copilot"])


@router.post("/query", response_model=AgentResponse)
def query_agentic_copilot(
    req: AgentQueryRequest,
    db: Session = Depends(get_db),
    cv=Depends(get_cv_service),
    rag=Depends(get_rag_service)
):
    copilot = AgenticInspectionCopilot(
        db_session=db,
        cv_service=cv,
        rag_service=rag
    )

    result = copilot.execute_workflow(
        user_query=req.query,
        asset_id=req.asset_id,
        component_id=req.component_id,
        inspection_id=req.inspection_id
    )

    return result


@router.get("/tools")
def list_available_tools():
    copilot = AgenticInspectionCopilot()
    return {"tools": copilot.tools_schema}
