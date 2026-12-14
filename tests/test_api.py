
import logging
import numpy as np
import pytest

import api.main as api_module
from fastapi.testclient import TestClient


class FakeModel:
    def predict(self, X):
        return np.full(len(X), 100.0)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_module, "model", FakeModel())

    test_logger = logging.getLogger("isolated_api_test")
    monkeypatch.setattr(api_module, "logger", test_logger)

    # Prevent API tests from writing to the real monitoring CSV
    monkeypatch.setattr(
        api_module,
        "record_prediction",
        lambda *args, **kwargs: None
    )

    # Prevent API tests from reading real monitoring data
    monkeypatch.setattr(
        api_module,
        "get_monitoring_report",
        lambda: {"total_predictions": 0}
    )

    return TestClient(api_module.app)


def test_home(client):
    assert client.get("/").status_code == 200


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_countries(client):
    response = client.get("/countries")
    assert response.status_code == 200
    assert response.json()["count"] > 0


def test_india_prediction(client):
    response = client.get("/predict/India?year=2023")
    assert response.status_code == 200
    assert response.json()["country"] == "India"


def test_all_predictions(client):
    response = client.get("/predict/all?year=2023")
    assert response.status_code == 200


def test_invalid_country(client):
    response = client.get("/predict/InvalidCountry")
    assert response.status_code == 404
