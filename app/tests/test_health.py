# AI-Engine/app/tests/test_health.py

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert "healthy" in response.json()["message"].lower()

def test_ping():
    response = client.get("/api/health/ping")
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["message"] == "pong"

def test_liveness():
    response = client.get("/api/health/live")
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["data"]["status"] == "ALIVE"
