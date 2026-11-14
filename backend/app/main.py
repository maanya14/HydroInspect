"""
HydroInspect - FastAPI Application Entrypoint
An AI-Powered Infrastructure Inspection and Decision-Support Platform for Hydropower Assets.
"""

from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import ROOT_DIR, UPLOADS_DIR, DATASETS_DIR
from backend.app.database import engine, Base, SessionLocal
from backend.app.seed import seed_database
from backend.app.routers import (
    auth, dashboard, assets, inspections, comparison, rag, agent, reports, models_eval,
    detection, segmentation
)

# Create tables
Base.metadata.create_all(bind=engine)

# Seed database with initial assets, components, users, baseline inspections
with SessionLocal() as db_session:
    try:
        seed_database(db_session)
    except Exception as e:
        print(f"[Startup] Database seed note: {e}")

app = FastAPI(
    title="HydroInspect Platform API",
    description="Integrated AI-Powered Civil Infrastructure Inspection & Decision-Support System",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving for inspection images, masks, overlays, and generated PDF reports
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
if DATASETS_DIR.exists():
    app.mount("/datasets", StaticFiles(directory=str(DATASETS_DIR)), name="datasets")

# Include Routers
app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(assets.router)
app.include_router(inspections.router)
app.include_router(comparison.router)
app.include_router(rag.router)
app.include_router(agent.router)
app.include_router(reports.router)
app.include_router(models_eval.router)
app.include_router(detection.router)
app.include_router(segmentation.router)

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "HydroInspect Backend",
        "database": "connected"
    }

# Mount frontend production build if present (MUST be mounted last)
DIST_DIR = ROOT_DIR / "frontend" / "dist"
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {
            "platform": "HydroInspect",
            "description": "AI-Powered Infrastructure Inspection and Decision-Support Platform for Hydropower Assets",
            "version": "1.0.0",
            "status": "OPERATIONAL",
            "docs_url": "/docs"
        }
