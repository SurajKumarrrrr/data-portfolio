from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from onnxbench.api import MAX_BATCH, create_app
from onnxbench.data import FEATURES
from onnxbench.export import save_onnx

APPLICANT = {
    "age": 35,
    "income": 42000,
    "loan_amount": 15000,
    "credit_score": 640,
    "months_employed": 48,
    "num_open_accounts": 3,
    "debt_to_income": 0.42,
    "employment_type": "salaried",
    "region": "south",
    "purpose": "car",
}


@pytest.fixture(scope="module")
def client(trained, tmp_path_factory):
    _, onnx_model, _ = trained["gradient_boosting"]
    path = save_onnx(onnx_model, tmp_path_factory.mktemp("m") / "gradient_boosting.onnx")
    with TestClient(create_app(path)) as c:
        yield c


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["model"] == "gradient_boosting"
    assert info["inputs"] == FEATURES


def test_predict_matches_native_model(client, trained):
    model, _, _ = trained["gradient_boosting"]
    risky = {**APPLICANT, "credit_score": 520, "debt_to_income": 0.9,
             "employment_type": "unemployed", "months_employed": 0}
    resp = client.post("/predict", json={"instances": [APPLICANT, risky]})
    assert resp.status_code == 200
    body = resp.json()
    probs = [p["default_probability"] for p in body["predictions"]]
    native = model.pipeline.predict_proba(pd.DataFrame([APPLICANT, risky])[FEATURES])[:, 1]
    np.testing.assert_allclose(probs, native, atol=1e-5)
    assert probs[1] > probs[0]
    assert body["inference_ms"] >= 0


def test_threshold_controls_label(client):
    low = client.post("/predict", json={"instances": [APPLICANT], "threshold": 0.01}).json()
    high = client.post("/predict", json={"instances": [APPLICANT], "threshold": 0.99}).json()
    assert low["predictions"][0]["default"] is True
    assert high["predictions"][0]["default"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {"instances": []},
        {"instances": [{**APPLICANT, "region": "atlantis"}]},
        {"instances": [{**APPLICANT, "credit_score": 900}]},
        {"instances": [{**APPLICANT, "unexpected": 1}]},
        {"instances": [{k: v for k, v in APPLICANT.items() if k != "income"}]},
        {"instances": [APPLICANT], "threshold": 1.5},
        {"instances": [APPLICANT] * (MAX_BATCH + 1)},
    ],
)
def test_invalid_payloads_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_model_fails_fast(tmp_path):
    with pytest.raises(RuntimeError, match="not found"), TestClient(
        create_app(tmp_path / "nope.onnx")
    ):
        pass


def test_serving_path_does_not_import_training_stack():
    """The Docker runtime image ships without scikit-learn/skl2onnx; keep it that way."""
    import subprocess
    import sys

    code = (
        "import sys, onnxbench.api; "
        "bad = [m for m in ('sklearn', 'skl2onnx') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    root = Path(__file__).resolve().parents[1]
    env = {"PYTHONPATH": str(root / "src"), "PATH": ""}
    assert subprocess.run([sys.executable, "-c", code], env=env, cwd=root).returncode == 0
