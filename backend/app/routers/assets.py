"""
HydroInspect - Assets & Components Management Router
CRUD endpoints for dams, hydroelectric civil structures, and their components.
"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models.entities import Asset, Component
from backend.app.schemas.schemas import AssetCreate, AssetResponse, ComponentCreate, ComponentResponse

router = APIRouter(prefix="/api/assets", tags=["Assets & Components"])


@router.get("", response_model=List[AssetResponse])
def list_assets(db: Session = Depends(get_db)):
    return db.query(Asset).all()


@router.post("", response_model=AssetResponse, status_code=status.HTTP_201_CREATED)
def create_asset(asset_in: AssetCreate, db: Session = Depends(get_db)):
    existing = db.query(Asset).filter(Asset.name == asset_in.name).first()
    if existing:
        raise HTTPException(status_code=400, detail="An asset with this name already exists")

    new_asset = Asset(
        name=asset_in.name,
        asset_type=asset_in.asset_type,
        location=asset_in.location,
        river_basin=asset_in.river_basin,
        height_meters=asset_in.height_meters,
        crest_length_meters=asset_in.crest_length_meters,
        commissioning_year=asset_in.commissioning_year,
        description=asset_in.description
    )
    db.add(new_asset)
    db.commit()
    db.refresh(new_asset)
    return new_asset


@router.get("/{asset_id}", response_model=AssetResponse)
def get_asset(asset_id: int, db: Session = Depends(get_db)):
    asset = db.query(Asset).filter(Asset.id == asset_id).first()
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    return asset


@router.get("/{asset_id}/components", response_model=List[ComponentResponse])
def list_components(asset_id: int, db: Session = Depends(get_db)):
    asset = db.query(Asset).filter(Asset.id == asset_id).first()
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    return asset.components


@router.post("/{asset_id}/components", response_model=ComponentResponse, status_code=status.HTTP_201_CREATED)
def create_component(asset_id: int, comp_in: ComponentCreate, db: Session = Depends(get_db)):
    asset = db.query(Asset).filter(Asset.id == asset_id).first()
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")

    existing_code = db.query(Component).filter(Component.identifier_code == comp_in.identifier_code).first()
    if existing_code:
        raise HTTPException(status_code=400, detail="Component identifier code must be unique")

    new_comp = Component(
        asset_id=asset_id,
        name=comp_in.name,
        component_type=comp_in.component_type,
        identifier_code=comp_in.identifier_code,
        material=comp_in.material or "Mass Concrete",
        elevation_level=comp_in.elevation_level,
        description=comp_in.description
    )
    db.add(new_comp)
    db.commit()
    db.refresh(new_comp)
    return new_comp
