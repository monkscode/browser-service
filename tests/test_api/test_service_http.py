"""
The service over real HTTP: the routes with a real TaskProcessor, on a free local port.

No browser and no model. test_api/test_routes_integration.py checks the same routes with a mocked processor.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from flask import Flask
from werkzeug.serving import make_server

from browser_service.api import register_routes
from browser_service.tasks.processor import TaskProcessor


@pytest.fixture(scope="module")
def service_url():
    with ThreadPoolExecutor(max_workers=1) as executor:
        app = Flask(__name__)
        register_routes(app, TaskProcessor(executor))
        server = make_server("127.0.0.1", 0, app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()
        server.server_close()


class TestServiceOverHttp:
    """The four read-only endpoints of a fresh service."""

    def test_health_endpoint(self, service_url):
        """GET /health returns healthy status."""
        resp = requests.get(f"{service_url}/health", timeout=5)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "active_tasks" in data

    def test_probe_endpoint(self, service_url):
        """GET /probe returns alive status."""
        resp = requests.get(f"{service_url}/probe", timeout=5)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "alive"

    def test_root_endpoint(self, service_url):
        """GET / returns service information."""
        resp = requests.get(f"{service_url}/", timeout=5)
        assert resp.status_code == 200
        data = resp.json()
        assert "service" in data
        assert data["status"] == "running"

    def test_tasks_list_empty(self, service_url):
        """GET /tasks returns empty list on fresh service."""
        resp = requests.get(f"{service_url}/tasks", timeout=5)
        assert resp.status_code == 200
        data = resp.json()
        assert data["tasks"] == []
