"""Offline checks for both image publishing and the single-host deployment."""
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess

import pytest
import yaml

from scripts.image_tags import image_tags

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy/compose.yaml"


@pytest.mark.parametrize(("ref", "tags"), [
    ("refs/heads/main", ["1.2.3-gitabcdef0"]),
    ("refs/tags/v1.2.3-rc.1", ["1.2.3-rc.1"]),
    ("refs/tags/v1.2.3", ["1.2.3", "latest"]),
])
def test_release_tags(ref, tags):
    for component in ("router", "server", "executor"):
        version, images = image_tags(component, "1.2.3", ref, "abcdef01" * 5, "ModelSphere")
        assert version == tags[0]
        assert set(images) == {
            f"{registry}/phanmovie-{component}:{tag}"
            for registry in ("4pdosc", "ghcr.io/modelsphere") for tag in tags
        }


@pytest.mark.parametrize("ref", [
    "refs/heads/test", "refs/tags/v1.2.4", "refs/tags/v1.2.2-rc1",
    "refs/tags/v1.2.3-", "refs/tags/v1.2.3-rc/next", "refs/tags/v1.2.3-rc,latest",
])
def test_reject_invalid_release(ref):
    with pytest.raises(ValueError):
        image_tags("router", "1.2.3", ref, "abcdef01" * 5, "modelsphere")


def test_standalone_network_and_readiness():
    compose = yaml.safe_load(COMPOSE.read_text())
    services = compose["services"]
    assert set(services) == {"db", "executor", "server", "router"}
    assert compose["networks"]["default"]["driver"] == "bridge"
    assert all("network_mode" not in service and "healthcheck" in service for service in services.values())
    assert [name for name, service in services.items() if "ports" in service] == ["router"]
    assert services["router"]["ports"][0].startswith("127.0.0.1:")
    assert services["db"]["volumes"] == ["pgdata:/var/lib/postgresql/data"]
    assert services["server"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert services["router"]["depends_on"]["executor"]["condition"] == "service_healthy"
    assert services["server"]["volumes"] == services["executor"]["volumes"]
    assert services["executor"]["volumes"][0]["read_only"] is True


@pytest.mark.skipif(not shutil.which("docker"), reason="requires Docker Compose")
def test_compose_config_with_custom_images_and_devices():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PM_", "PHANMOVIE_", "COMPOSE_"))}
    env.update(
        PM_DB_PASSWORD=secrets.token_hex(), PM_INTERNAL_TOKEN=secrets.token_hex(),
        PM_GPU_0="3", PM_GPU_1="5", PHANMOVIE_GPU_IMAGE="local/phanmovie-executor:dev",
        PHANMOVIE_ROUTER_PORT="18080", PHANMOVIE_ARCHIVE_REQUESTS="false",
        PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT="true",
    )
    result = subprocess.check_output(
        ["docker", "compose", "--env-file", os.devnull, "-p", "phanmovie-test",
         "-f", str(COMPOSE), "config", "--format", "json"], env=env,
    )
    config = json.loads(result)
    services = config["services"]
    executor = services["executor"]
    devices = executor["deploy"]["resources"]["reservations"]["devices"]
    assert devices[0]["device_ids"] == ["3", "5"]
    assert executor["image"] == "local/phanmovie-executor:dev"
    assert executor["environment"]["PHANMOVIE_GPU_IDS"] == "0,1"
    assert executor["environment"]["PHANMOVIE_ARCHIVE_REQUESTS"] == "false"
    assert services["server"]["environment"]["PHANMOVIE_EXECUTOR_URL"] == "http://executor:8100"
    assert services["server"]["environment"]["PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT"] == "true"
    assert "PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT" not in executor["environment"]
    assert services["router"]["ports"][0]["published"] == "18080"
    assert config["volumes"]["pgdata"]["name"] == "phanmovie-test_pgdata"


@pytest.mark.parametrize("value", ["0", "1,1", "1,2,3", "1,01", "a,b"])
def test_invalid_devices_fail_before_starting_docker(value):
    result = subprocess.run(
        [str(ROOT / "deploy/standalone.sh"), "up"],
        env={**os.environ, "PHANMOVIE_DEVICES": value}, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "PHANMOVIE_DEVICES" in result.stderr
