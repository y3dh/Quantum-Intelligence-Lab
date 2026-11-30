import io

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_and_info(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "libraries" in client.get("/api/info").json()


def test_run_circuit_and_save(client):
    body = {"n_qubits": 2, "ops": [{"gate": "H", "targets": [0]}, {"gate": "CX", "controls": [0], "targets": [1]}],
            "shots": 500, "seed": 1, "include_steps": True}
    r = client.post("/api/quantum/run", json=body)
    assert r.status_code == 200
    res = r.json()
    assert len(res["steps"]) == 3
    s = client.post("/api/experiments", json={"module": "simulator", "name": "bell", "params": body, "result": res})
    assert s.status_code == 200
    exp_id = s.json()["id"]
    assert client.get(f"/api/experiments/{exp_id}").json()["metrics"]["most_likely_state"] in ("00", "11")
    assert client.get("/api/experiments/stats").json()["total"] == 1


def test_invalid_circuit_returns_422(client):
    r = client.post("/api/quantum/run", json={"n_qubits": 1, "ops": [{"gate": "CX", "targets": [0], "controls": [1]}]})
    assert r.status_code == 422
    assert "out of range" in r.json()["detail"]


def test_physics_endpoints(client):
    assert client.post("/api/physics/tise", json={"kind": "harmonic", "params": {"hbar_omega": 0.5}}).status_code == 200
    assert client.post("/api/physics/tunneling/spectrum", json={}).status_code == 200
    assert client.post("/api/physics/double-slit", json={"n_particles": 100}).status_code == 200
    assert client.post("/api/physics/tise", json={"kind": "infinite_well", "params": {"width": -1}}).status_code == 422


def test_entanglement_endpoints(client):
    b = client.post("/api/entanglement/bell", json={"state": "psi_minus", "visibility": 0.9}).json()
    assert b["concurrence"] == pytest.approx(0.85, abs=1e-6)
    c = client.post("/api/entanglement/chsh", json={"shots_per_setting": 5000, "seed": 0}).json()
    assert c["violation"] is True


def test_upload_train_benchmark_report(client):
    csv = "f1,f2,label\n" + "\n".join(
        f"{i % 7 / 7:.3f},{(i * 3) % 11 / 11:.3f},{'a' if (i % 7) < 3 else 'b'}" for i in range(80))
    up = client.post("/api/qml/datasets/upload", files={"file": ("toy.csv", io.BytesIO(csv.encode()), "text/csv")})
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]
    src = {"type": "upload", "dataset_id": ds_id, "label_column": "label"}
    tr = client.post("/api/qml/train", json={"model": "vqc", "dataset": src, "epochs": 3, "save": True})
    assert tr.status_code == 200, tr.text
    assert "experiment_id" in tr.json()
    bm = client.post("/api/benchmark/run", json={"dataset": src, "models": ["logistic", "qkernel"], "repeats": 2, "save": True})
    assert bm.status_code == 200, bm.text
    ids = f"{tr.json()['experiment_id']},{bm.json()['experiment_id']}"
    csv_r = client.get(f"/api/reports/csv?ids={ids}")
    assert csv_r.status_code == 200 and "metric.test_accuracy" in csv_r.text
    pdf_r = client.get(f"/api/reports/pdf?ids={ids}")
    assert pdf_r.status_code == 200 and pdf_r.content[:4] == b"%PDF"
    cmp = client.get(f"/api/experiments/compare?ids={ids}").json()
    assert len(cmp["experiments"]) == 2


def test_settings_roundtrip(client):
    assert client.put("/api/settings", json={"default_shots": 2048}).json()["default_shots"] == 2048
    assert client.post("/api/settings/reset").json()["default_shots"] == 1024


def test_werner_sweep_thresholds(client):
    r = client.get("/api/entanglement/werner-sweep?points=31").json()
    for p, c, s in zip(r["visibility"], r["concurrence"], r["chsh_S"]):
        assert c == pytest.approx(max(0, (3 * p - 1) / 2), abs=1e-7)
        assert s == pytest.approx(2 * 2**0.5 * p, abs=1e-9)
