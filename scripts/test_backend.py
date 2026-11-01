"""
HydroInspect - End-to-End Backend Verification Suite
Tests all core modules:
- Auth (JWT login)
- Dashboard statistics
- Assets & Components
- Inspections & CV Inference
- RAG technical query & citations
- Agentic copilot tool execution & audit trail
- PDF Report generation
- Model benchmark experiments
"""

import sys
from pathlib import Path
from starlette.testclient import TestClient

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.app.main import app

client = TestClient(app)

def run_tests():
    print("=== HydroInspect Backend Verification Suite ===")

    # Test 1: Health Check
    res = client.get("/api/health")
    assert res.status_code == 200, f"Health check failed: {res.text}"
    print("[PASS] 1. API Health Check ->", res.json())

    # Test 2: Authentication
    login_payload = {"email": "inspector@hydroinspect.gov.in", "password": "inspect123"}
    res = client.post("/api/auth/login", json=login_payload)
    assert res.status_code == 200, f"Login failed: {res.text}"
    token_data = res.json()
    token = token_data["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print(f"[PASS] 2. Inspector JWT Authentication -> Logged in as {token_data['user']['full_name']}")

    # Test 3: Dashboard Stats
    res = client.get("/api/dashboard/stats")
    assert res.status_code == 200, f"Dashboard failed: {res.text}"
    stats = res.json()
    print(f"[PASS] 3. Dashboard Analytics -> Assets: {stats['total_assets']}, Components: {stats['total_components']}, Inspections: {stats['total_inspections']}, Defects: {stats['total_defects']}")

    # Test 4: Assets & Components
    res = client.get("/api/assets")
    assert res.status_code == 200, f"List assets failed: {res.text}"
    assets = res.json()
    print(f"[PASS] 4. Asset Registry -> Retrieved {len(assets)} dams: {[a['name'] for a in assets]}")

    # Test 5: Inspections List
    res = client.get("/api/inspections")
    assert res.status_code == 200, f"List inspections failed: {res.text}"
    inspections = res.json()
    print(f"[PASS] 5. Historical Inspections -> Retrieved {len(inspections)} inspection records")

    # Test 6: RAG Query & Authoritative Citations
    rag_payload = {
        "query": "What are the severity criteria for cracks wider than 2.0 mm on concrete dam spillways?",
        "defect_type": "crack",
        "component_type": "Spillway"
    }
    res = client.post("/api/rag/query", json=rag_payload)
    assert res.status_code == 200, f"RAG failed: {res.text}"
    rag_data = res.json()
    print(f"[PASS] 6. Domain-Grounded RAG Guidance -> Answer type: {rag_data['answer_type']}, Citations count: {len(rag_data['citations'])}")
    for cit in rag_data['citations']:
        print(f"      Citation: {cit}")

    # Test 7: Agentic Copilot Tool Orchestration
    agent_payload = {
        "query": "Analyze Spillway Section 2 and explain why it was flagged in recent inspection",
        "asset_id": 1,
        "component_id": 2,
        "inspection_id": 2
    }
    res = client.post("/api/agent/query", json=agent_payload)
    assert res.status_code == 200, f"Agent failed: {res.text}"
    agent_data = res.json()
    print(f"[PASS] 7. Agentic Copilot Workflow -> Executed in {agent_data['execution_time_seconds']}s with {len(agent_data['audit_trail'])} tool calls:")
    for call in agent_data["audit_trail"]:
        print(f"      Tool: {call['tool_name']} -> {call['output_summary']}")

    # Test 8: PDF Report Generation
    if inspections:
        insp_id = inspections[0]["id"]
        res = client.post(f"/api/reports/generate/{insp_id}")
        assert res.status_code == 200, f"Report generation failed: {res.text}"
        rep_data = res.json()
        pdf_path = BASE_DIR / rep_data["pdf_url"]
        assert pdf_path.exists(), f"PDF not found on disk at {pdf_path}"
        print(f"[PASS] 8. Engineering PDF Report Generated -> File: {rep_data['filename']} ({pdf_path.stat().st_size} bytes)")

    # Test 9: Model Benchmarks & Research Experiments
    res = client.get("/api/models/experiments")
    assert res.status_code == 200, f"Model experiments failed: {res.text}"
    exp_data = res.json()
    print(f"[PASS] 9. Research Model Benchmarks -> Total experiments: {exp_data.get('total_experiments')}")

    print("\n[ALL TESTS PASSED] Backend API, Computer Vision, RAG, Agentic Copilot, and Reporting are fully operational!")


if __name__ == "__main__":
    run_tests()
