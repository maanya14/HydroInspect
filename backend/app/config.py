"""
HydroInspect - Central Configuration & Directory Management
"""

from pathlib import Path

# APP_DIR: backend/app
APP_DIR = Path(__file__).resolve().parent
# BACKEND_DIR: backend
BACKEND_DIR = APP_DIR.parent
# ROOT_DIR: workspace root (HydroInspect MAJOR)
ROOT_DIR = BACKEND_DIR.parent

DATA_DIR = BACKEND_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

UPLOADS_DIR = ROOT_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

REPORTS_DIR = UPLOADS_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS_DIR = ROOT_DIR / "datasets"
CHECKPOINT_DIR = BACKEND_DIR / "ml" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

KB_DIR = BACKEND_DIR / "knowledge_base"

SECRET_KEY = "HYDROINSPECT-CIVIL-INFRA-SECRET-KEY-2026"
ALGORITHM = "HS256"
