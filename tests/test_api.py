import pytest
from fastapi.testclient import TestClient

from parksight.api.main import app
from parksight import config


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("PARKSIGHT_SALT", raising=False)
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("path", [
    "/health", "/hotspots?limit=3", "/plan?teams=3",
    "/transitions?limit=3", "/forecast?limit=3", "/relocation",
    "/shifts", "/conformal", "/impact", "/backtest", "/deployment?teams=3",
])
def test_endpoints(client, path):
    response = client.get(path)
    assert response.status_code == 200, response.text
    assert response.json() is not None


@pytest.mark.parametrize("path", [
    "/hotspots?limit=0", "/forecast?limit=501",
    "/plan?teams=0", "/deployment?teams=201",
])
def test_query_constraints(client, path):
    assert client.get(path).status_code == 422


def test_deployment_contract(client):
    result = client.get("/deployment?teams=12").json()
    assert result["teams"] == 12
    assert 0 < len(result["placements"]) <= 12
    assert len({p["cell"] for p in result["placements"]}) == len(result["placements"])
    assert 0 <= result["greedy_coverage"] <= 1
    assert 0 <= result["naive_coverage"] <= 1


def test_secret_is_required_only_for_ingestion(monkeypatch):
    monkeypatch.delenv("PARKSIGHT_SALT", raising=False)
    with pytest.raises(RuntimeError, match="PARKSIGHT_SALT"):
        config.anonymization_salt()
    monkeypatch.setenv("PARKSIGHT_SALT", "synthetic-test-secret")
    assert config.anonymization_salt() == "synthetic-test-secret"
