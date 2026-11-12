"""
HydroInspect - Dashboard Router
Calculates real-time infrastructure inspection analytics from the relational database.
No fabricated statistics.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.database import get_db
from backend.app.models.entities import Asset, Component, Inspection, DetectedDefect, DefectMeasurement
from backend.app.schemas.schemas import DashboardStatsResponse

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/stats", response_model=DashboardStatsResponse)
def get_dashboard_stats(db: Session = Depends(get_db)):
    total_assets = db.query(Asset).count()
    total_components = db.query(Component).count()
    total_inspections = db.query(Inspection).count()
    total_defects = db.query(DetectedDefect).count()
    verified_defects = db.query(DetectedDefect).filter(DetectedDefect.inspector_verified.is_(True)).count()
    pending_reviews = db.query(Inspection).filter(Inspection.status == "pending_review").count()

    # Defect distribution
    defect_counts = (
        db.query(DetectedDefect.defect_class, func.count(DetectedDefect.id))
        .group_by(DetectedDefect.defect_class)
        .all()
    )
    defect_dist = {cls.lower(): count for cls, count in defect_counts}
    if "crack" not in defect_dist:
        defect_dist["crack"] = 0
    if "spalling" not in defect_dist:
        defect_dist["spalling"] = 0

    # Severity distribution
    severity_counts = (
        db.query(DefectMeasurement.severity_classification, func.count(DefectMeasurement.id))
        .group_by(DefectMeasurement.severity_classification)
        .all()
    )
    sev_dist = {sev: count for sev, count in severity_counts}

    # Recent inspections
    recent_records = (
        db.query(Inspection)
        .order_by(Inspection.created_at.desc())
        .limit(6)
        .all()
    )

    recent_list = []
    for ins in recent_records:
        defect_count = sum(len(img.defects) for img in ins.images)
        recent_list.append({
            "id": ins.id,
            "asset_name": ins.asset.name if ins.asset else "Dam Asset",
            "component_name": ins.component.name if ins.component else "General Structure",
            "inspection_date": ins.inspection_date,
            "inspection_cycle": ins.inspection_cycle,
            "status": ins.status,
            "defect_count": defect_count,
            "inspector_name": ins.inspector.full_name if ins.inspector else "Inspector"
        })

    return {
        "total_assets": total_assets,
        "total_components": total_components,
        "total_inspections": total_inspections,
        "total_defects": total_defects,
        "verified_defects": verified_defects,
        "pending_reviews": pending_reviews,
        "defect_distribution": defect_dist,
        "severity_distribution": sev_dist,
        "recent_inspections": recent_list
    }
