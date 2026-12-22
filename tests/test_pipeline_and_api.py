import time
import numpy as np
from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_valid_simplification_pipeline():
    payload = {
        "text": "Left pleural effusion with mild cardiomegaly. No pneumothorax. Nodule of 6 mm.",
        "block_trigrams": True,
    }
    r = client.post("/simplify", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert len(body["simplified_report"]) > 10
    assert "disclaimer" in body
    assert body["metrics"]["fk_grade_simplified"] <= body["metrics"]["fk_grade_source"]


def test_invalid_inputs():
    # Entrée vide
    r1 = client.post("/simplify", json={"text": "   "})
    assert r1.status_code in (400, 422)

    # Entrée non linguistique (symboles uniquement)
    r2 = client.post("/simplify", json={"text": "12345 ??? ---"})
    assert r2.status_code == 400

    # Entrée trop longue (> 4000 caractères)
    r3 = client.post("/simplify", json={"text": "lung " * 1000})
    assert r3.status_code in (400, 422)


def test_fidelity_alert_trigger():
    # Vérifie que le garde-fou signale bien une perte de nombre ou de côté
    from app.pipeline import run_fidelity_checks
    check = run_fidelity_checks(
        "Left pleural effusion of 15 mm without pneumothorax.",
        "There is fluid on the right side."
    )
    assert check["requires_human_review"] is True
    assert len(check["alerts"]) >= 2


def test_performance_benchmark():
    samples = [
        "Right basal atelectasis. No pleural effusion.",
        "Cardiomegaly is present without acute pulmonary edema.",
        "No pneumothorax or focal pulmonary consolidation in the left lobe.",
    ]
    latencies = []
    for s in samples:
        t0 = time.perf_counter()
        r = client.post("/simplify", json={"text": s})
        assert r.status_code == 200
        latencies.append((time.perf_counter() - t0) * 1000)

    print(f"\nBenchmark API — Moyenne: {np.mean(latencies):.1f} ms | P95: {np.percentile(latencies, 95):.1f} ms")


def test_reject_out_of_domain_input():
    """Vérifie que l'API rejette (HTTP 400) un texte contenant moins de 2 termes médicaux."""
    response = client.post(
        "/simplify",
        json={
            "text": "The weather is sunny today and we are learning C programming strings.",
            "block_trigrams": True,
        },
    )
    assert response.status_code == 400
    assert "hors domaine" in response.json()["detail"].lower()


if __name__ == "__main__":
    tests = [
        test_health_endpoint,
        test_valid_simplification_pipeline,
        test_invalid_inputs,
        test_fidelity_alert_trigger,
        test_performance_benchmark,
        test_reject_out_of_domain_input,
    ]
    for fn in tests:
        print(f"Running {fn.__name__}...", end=" ")
        fn()
        print("PASSED")
    print("\nTous les tests ont réussi (6/6 PASSED) !")