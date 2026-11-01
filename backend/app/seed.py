"""
HydroInspect - Database Seed Fixtures
Populates authentic hydropower assets (Bhakra Dam, Idukki Dam, Tehri Dam, Sardar Sarovar),
their structural components, default inspector credentials, and baseline inspection records
linked to real extracted dataset imagery.
"""

from pathlib import Path
from sqlalchemy.orm import Session
import bcrypt

from backend.app.models.entities import (
    User, Asset, Component, Inspection, InspectionImage, DetectedDefect, SegmentationResult, DefectMeasurement
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = BASE_DIR / "datasets"


def hash_pwd(pwd: str) -> str:
    return bcrypt.hashpw(pwd.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def seed_database(db: Session):
    # 1. Users
    if db.query(User).count() == 0:
        print("[Seed] Creating default users...")
        inspector = User(
            email="inspector@hydroinspect.gov.in",
            hashed_password=hash_pwd("inspect123"),
            full_name="Er. Rajesh Verma",
            role="inspector",
            organization="Central Water Commission (CWC)"
        )
        admin = User(
            email="admin@hydroinspect.gov.in",
            hashed_password=hash_pwd("admin123"),
            full_name="Dr. Sunita Sharma",
            role="admin",
            organization="Dam Safety Organization (DSO)"
        )
        db.add_all([inspector, admin])
        db.commit()

    # 2. Assets & Components
    if db.query(Asset).count() == 0:
        print("[Seed] Creating authentic Indian hydropower assets and components...")
        bhakra = Asset(
            name="Bhakra Dam",
            asset_type="Concrete Gravity Dam",
            location="Bilaspur, Himachal Pradesh, India",
            river_basin="Sutlej River Basin",
            height_meters=226.0,
            crest_length_meters=518.0,
            commissioning_year=1963,
            description="One of the highest straight gravity concrete dams in the world. Critical multi-purpose water storage and hydropower facility (1,325 MW)."
        )
        idukki = Asset(
            name="Idukki Dam",
            asset_type="Double Curvature Concrete Arch Dam",
            location="Idukki, Kerala, India",
            river_basin="Periyar River Basin",
            height_meters=168.9,
            crest_length_meters=365.8,
            commissioning_year=1976,
            description="One of the highest arch concrete dams in Asia, constructed between two granite hills known as Kuravan and Kurathi."
        )
        tehri = Asset(
            name="Tehri Dam",
            asset_type="Earth and Rockfill Dam with Concrete Spillway",
            location="Tehri Garhwal, Uttarakhand, India",
            river_basin="Bhagirathi / Ganga River Basin",
            height_meters=260.5,
            crest_length_meters=575.0,
            commissioning_year=2006,
            description="Highest dam in India featuring extensive concrete chutes, intake structures, and shaft spillways."
        )
        sardar = Asset(
            name="Sardar Sarovar Dam",
            asset_type="Concrete Gravity Dam",
            location="Navagam, Gujarat, India",
            river_basin="Narmada River Basin",
            height_meters=163.0,
            crest_length_meters=1210.0,
            commissioning_year=2017,
            description="Massive concrete gravity dam with 30 radial gates on the Narmada River, supporting 1,450 MW of hydropower."
        )
        db.add_all([bhakra, idukki, tehri, sardar])
        db.commit()

        # Components for Bhakra
        b_spw1 = Component(asset_id=bhakra.id, name="Spillway Chute Bay 1", component_type="Spillway", identifier_code="BHK-SPW-01", elevation_level=485.5)
        b_spw2 = Component(asset_id=bhakra.id, name="Spillway Chute Bay 2", component_type="Spillway", identifier_code="BHK-SPW-02", elevation_level=485.5)
        b_gal = Component(asset_id=bhakra.id, name="Foundation Drainage Gallery Level-3", component_type="Gallery", identifier_code="BHK-GAL-L3", elevation_level=390.0)
        b_face = Component(asset_id=bhakra.id, name="Downstream Face Monolith 14", component_type="Downstream Face", identifier_code="BHK-DFM-14", elevation_level=450.0)

        # Components for Idukki
        i_arch = Component(asset_id=idukki.id, name="Central Arch Crown Block 8", component_type="Arch Body", identifier_code="IDK-ARC-08", elevation_level=710.0)
        i_gall = Component(asset_id=idukki.id, name="Inspection Gallery Upper Level", component_type="Gallery", identifier_code="IDK-GAL-UP", elevation_level=680.0)

        db.add_all([b_spw1, b_spw2, b_gal, b_face, i_arch, i_gall])
        db.commit()

        # Seed realistic baseline inspection using extracted dataset images if available
        sample_img_dir = DATASETS_DIR / "segmentation_curriculum" / "hard" / "images"
        img_files = list(sample_img_dir.glob("*.jpg")) if sample_img_dir.exists() else []
        if len(img_files) < 2:
            # Fallback to longitudinal pairs
            alt_dir = DATASETS_DIR / "longitudinal_pairs"
            if alt_dir.exists():
                img_files = list(alt_dir.rglob("*.jpg"))

        if len(img_files) >= 2:
            print("[Seed] Creating baseline inspection records with real concrete dam imagery...")
                inspector_user = db.query(User).filter(User.email == "inspector@hydroinspect.gov.in").first()

                # Inspection 1 (Historical - 2024-11-10)
                ins1 = Inspection(
                    asset_id=bhakra.id,
                    component_id=b_spw2.id,
                    inspector_id=inspector_user.id,
                    inspection_date="2024-11-10",
                    inspection_cycle="Post-Monsoon",
                    status="completed",
                    notes="Post-monsoon survey observed hairline surface crack initiation on chute slab."
                )
                db.add(ins1)
                db.commit()
                db.refresh(ins1)

                rel_path1 = str(img_files[0].relative_to(BASE_DIR))
                img_rec1 = InspectionImage(
                    inspection_id=ins1.id,
                    file_path=rel_path1,
                    thumbnail_path=rel_path1,
                    is_calibrated=True,
                    scale_mm_per_pixel=0.4500
                )
                db.add(img_rec1)
                db.commit()
                db.refresh(img_rec1)

                def1 = DetectedDefect(
                    image_id=img_rec1.id,
                    defect_class="crack",
                    confidence=0.89,
                    bbox_xmin=0.22,
                    bbox_ymin=0.18,
                    bbox_xmax=0.78,
                    bbox_ymax=0.82,
                    model_version="DefectDetector-FPN v1.0",
                    inspector_verified=True
                )
                db.add(def1)
                db.commit()
                db.refresh(def1)

                meas1 = DefectMeasurement(
                    defect_id=def1.id,
                    pixel_area=1120,
                    pixel_length=265.0,
                    pixel_max_width=3.8,
                    pixel_mean_width=4.22,
                    is_calibrated=True,
                    scale_mm_per_pixel=0.4500,
                    metric_length_mm=119.25,
                    metric_max_width_mm=1.71,
                    metric_area_cm2=22.68,
                    severity_classification="Moderate (0.5mm - 2.0mm)"
                )
                db.add(meas1)
                db.commit()

                # Inspection 2 (Recent - 2026-03-24)
                ins2 = Inspection(
                    asset_id=bhakra.id,
                    component_id=b_spw2.id,
                    inspector_id=inspector_user.id,
                    inspection_date="2026-03-24",
                    inspection_cycle="Pre-Monsoon",
                    status="completed",
                    notes="Pre-monsoon patrol observed crack propagation and localized concrete spall near contraction joint."
                )
                db.add(ins2)
                db.commit()
                db.refresh(ins2)

                rel_path2 = str(img_files[1].relative_to(BASE_DIR))
                img_rec2 = InspectionImage(
                    inspection_id=ins2.id,
                    file_path=rel_path2,
                    thumbnail_path=rel_path2,
                    is_calibrated=True,
                    scale_mm_per_pixel=0.4500
                )
                db.add(img_rec2)
                db.commit()
                db.refresh(img_rec2)

                def2 = DetectedDefect(
                    image_id=img_rec2.id,
                    defect_class="crack",
                    confidence=0.94,
                    bbox_xmin=0.18,
                    bbox_ymin=0.15,
                    bbox_xmax=0.84,
                    bbox_ymax=0.86,
                    model_version="DefectDetector-FPN v1.0",
                    inspector_verified=True
                )
                db.add(def2)
                db.commit()
                db.refresh(def2)

                meas2 = DefectMeasurement(
                    defect_id=def2.id,
                    pixel_area=1480,
                    pixel_length=322.0,
                    pixel_max_width=5.1,
                    pixel_mean_width=4.59,
                    is_calibrated=True,
                    scale_mm_per_pixel=0.4500,
                    metric_length_mm=144.90,
                    metric_max_width_mm=2.29,
                    metric_area_cm2=29.97,
                    severity_classification="Critical (> 2.0mm)"
                )
                db.add(meas2)
                db.commit()

    print("[Seed] Database seed completed successfully.")
