"""
HydroInspect - Database Seed Fixtures
Populates authentic authorized user credentials only.
Does NOT fabricate or link dataset images to hypothetical dam assets.
All dam assets, components, and inspection records must be authentically registered by inspectors.
"""

from sqlalchemy.orm import Session
import bcrypt

from backend.app.models.entities import User


def hash_pwd(pwd: str) -> str:
    return bcrypt.hashpw(pwd.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def seed_database(db: Session):
    # Only seed authorized user accounts for login/audit purposes
    if db.query(User).count() == 0:
        print("[Seed] Creating authorized inspection users...")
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
        print("[Seed] Authorized users created.")
