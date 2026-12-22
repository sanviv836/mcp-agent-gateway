"""Wiring-drift guard for the Docker Compose demo.

These tests do not need Docker: they parse docker-compose.yml and check
that it still matches the code it launches — service names used in
upstream URLs exist, env-var names are the ones the gateways actually
read, and the published port, uvicorn port, and healthcheck port agree.
That is the failure mode of a hand-written Compose file: it rots quietly
when a module or env var is renamed. Actually running the stack is
`docker compose up --build` (see DEMO.md).
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
SERVICES = COMPOSE["services"]

# service name -> (uvicorn module, port from DEMO.md)
EXPECTED = {
    "mock-downstream": ("task2_mcp_gateway.mock_downstream", 9000),
    "mcp-gateway": ("task2_mcp_gateway.gateway", 8000),
    "mock-provider": ("task3_llm_guardrail.mock_provider", 9100),
    "guardrail-gateway": ("task3_llm_guardrail.gateway", 8100),
    "primary-provider": ("task4_model_router.primary_provider", 9200),
    "backup-provider": ("task4_model_router.backup_provider", 9300),
    "model-router": ("task4_model_router.gateway", 8200),
}

# gateway service -> {env var: upstream service it must point at}
EXPECTED_UPSTREAMS = {
    "mcp-gateway": {"MCP_DOWNSTREAM_URL": "mock-downstream"},
    "guardrail-gateway": {"LLM_PROVIDER_URL": "mock-provider"},
    "model-router": {
        "PRIMARY_MODEL_URL": "primary-provider",
        "BACKUP_MODEL_URL": "backup-provider",
    },
}


def test_compose_defines_exactly_the_demo_services():
    assert set(SERVICES) == set(EXPECTED)


@pytest.mark.parametrize("service", sorted(EXPECTED))
def test_service_command_module_and_ports_agree(service):
    module, port = EXPECTED[service]
    spec = SERVICES[service]
    command = spec["command"]
    assert command[:2] == ["uvicorn", f"{module}:app"]
    assert command[command.index("--port") + 1] == str(port)
    # Published port matches DEMO.md so its curl examples work unchanged.
    assert spec["ports"] == [f"{port}:{port}"]
    # The module the container launches exists in the repo.
    assert (ROOT / (module.replace(".", "/") + ".py")).is_file()
    # Healthcheck probes this service's own /healthz on the same port.
    healthcheck = " ".join(spec["healthcheck"]["test"])
    assert f"127.0.0.1:{port}/healthz" in healthcheck


@pytest.mark.parametrize("gateway", sorted(EXPECTED_UPSTREAMS))
def test_gateway_upstream_env_matches_code_and_services(gateway):
    module, _ = EXPECTED[gateway]
    source = (ROOT / (module.replace(".", "/") + ".py")).read_text()
    environment = SERVICES[gateway]["environment"]
    for env_var, upstream in EXPECTED_UPSTREAMS[gateway].items():
        # The env var is one the gateway code actually reads.
        assert f'os.getenv(\n    "{env_var}"' in source or f'os.getenv("{env_var}"' in source
        url = urlparse(environment[env_var])
        # Host is a real Compose service, on that service's port.
        assert url.hostname == upstream
        assert url.port == EXPECTED[upstream][1]
        # Gateway waits for the upstream to be healthy, not just started.
        depends = SERVICES[gateway]["depends_on"][upstream]
        assert depends["condition"] == "service_healthy"


def test_dockerfile_is_non_root_and_caches_dependencies():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^USER appuser$", dockerfile, re.MULTILINE)
    # requirements copied (and installed) before the source tree, so code
    # changes do not invalidate the pip layer.
    assert dockerfile.index("COPY requirements.txt") < dockerfile.index("COPY . ./")


@pytest.mark.parametrize("service", sorted(EXPECTED))
def test_every_service_app_exposes_healthz(service):
    module, _ = EXPECTED[service]
    app = importlib.import_module(module).app
    paths = {route.path for route in app.routes}
    assert "/healthz" in paths


def test_healthz_returns_ok():
    from task2_mcp_gateway.mock_downstream import app

    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
