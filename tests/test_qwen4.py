"""Offline checks for the optional Qwen4 release and its smoke client."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading

from PIL import Image
import pytest

from scripts import smoke_qwen4

yaml = pytest.importorskip("yaml")
CONFIG = Path(__file__).resolve().parents[1] / "deploy" / "qwen4"


@pytest.mark.parametrize("key", ["", "qwen-key"])
def test_qwen4_smoke_client_checks_text_image_and_metrics(monkeypatch, key):
    monkeypatch.setenv("PHANMOVIE_ENHANCER_API_KEY", "external-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fallback-key")
    monkeypatch.setenv("PHANMOVIE_ENHANCER_PRIMARY_API_KEY", key)
    model = "synthetic-model"
    requests = []
    headers = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body):
            headers.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            requests.append(self.path)
            if self.path == "/v1/models":
                self.reply(json.dumps({"data": [{"id": model}]}).encode())
            elif self.path == "/metrics":
                self.reply(b'# TYPE sglang:num_queue_reqs gauge\nsglang:num_queue_reqs 0\n'
                           b'sglang:num_running_reqs{rank="0"} 1\n')
            else:
                self.send_error(404)

        def do_POST(self):
            requests.append(self.path)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["model"] == model and data["chat_template_kwargs"]["enable_thinking"] is False
            content = data["messages"][0]["content"]
            if isinstance(content, list):
                prefix, image = content[0]["image_url"]["url"].split(",", 1)
                assert prefix == "data:image/png;base64"
                assert Image.open(io.BytesIO(base64.b64decode(image))).getpixel((112, 112)) == (0, 0, 255)
            answer = "蓝" if isinstance(content, list) else "五"
            self.reply(json.dumps({"model": model, "choices": [
                {"finish_reason": "stop", "message": {"content": answer}}
            ]}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root = f"http://127.0.0.1:{server.server_port}"
            assert smoke_qwen4.check(root, model)["metrics"] == "ok"
            assert requests == ["/v1/models", "/v1/chat/completions", "/v1/chat/completions", "/metrics"]
            assert headers == (["Bearer qwen-key"] if key else [None]) * 4
            with pytest.raises(ValueError, match="missing"):
                smoke_qwen4.check(root, "unavailable")
        finally:
            server.shutdown()
            thread.join()


def test_qwen4_scaler_matches_its_queue_policy():
    fixed = yaml.safe_load((CONFIG / "sglang.yaml").read_text())
    for key in ("scaler", "sloRequirement", "modelRoute", "cart", "serviceMonitor"):
        assert not fixed[key]["enabled"]
    overlay = yaml.safe_load((CONFIG / "scaling.yaml").read_text())
    slo = yaml.safe_load((CONFIG / "jobslo.yaml").read_text())
    scaler = overlay["scaler"]
    assert scaler["enabled"] and overlay["serviceMonitor"]["enabled"]
    assert slo["spec"]["serviceId"] == scaler["customProvider"]["serviceId"] == "qwen4"
    assert slo["spec"]["minimumDeployment"]["value"] == scaler["minReplicas"] == 1
    assert slo["spec"]["maximumDeployment"]["value"] == scaler["maxReplicas"] == 2
    assert 'app="qwen4-sglang"' in slo["spec"]["queue"]["promql"]


@pytest.mark.skipif(not shutil.which("promtool"), reason="requires Prometheus promtool")
def test_qwen4_queue_deduplicates_tensor_parallel_ranks(tmp_path):
    query = yaml.safe_load((CONFIG / "jobslo.yaml").read_text())["spec"]["queue"]["promql"]
    series = []
    for pod, app, queued, running in [("a", "qwen4-sglang", 3, 1), ("b", "qwen4-sglang", 0, 2),
                                      ("c", "other-sglang", 80, 50)]:
        for rank in (0, 1):
            labels = f'namespace="video",app="{app}",pod="{pod}",rank="{rank}"'
            for metric, value in [("queue", queued), ("running", running)]:
                series.append({"series": f"sglang:num_{metric}_reqs{{{labels}}}", "values": str(value)})
    suite = tmp_path / "qwen4.yaml"
    suite.write_text(yaml.safe_dump({"tests": [{
        "input_series": series,
        "promql_expr_test": [{"expr": query, "eval_time": "0m", "exp_samples": [{"labels": "{}", "value": 6}]}],
    }]}))
    subprocess.run(["promtool", "test", "rules", str(suite)], check=True)


@pytest.mark.skipif(not os.getenv("SGLANG_CHART"), reason="requires local SGLang chart 0.9.41")
@pytest.mark.parametrize("scaling", [False, True])
def test_qwen4_sglang_chart(scaling):
    cmd = ["helm", "template", "qwen4", os.environ["SGLANG_CHART"], "-n", "video",
           "-f", str(CONFIG / "sglang.yaml")]
    if scaling:
        cmd.extend(["-f", str(CONFIG / "scaling.yaml")])
    docs = {d["kind"]: d for d in yaml.safe_load_all(subprocess.check_output(cmd, text=True)) if d}
    assert docs["Service"]["metadata"]["name"] == "qwen4"
    assert docs["Service"]["spec"]["ports"][0]["port"] == 8050
    pod = docs["Deployment"]["spec"]["template"]
    assert pod["metadata"]["labels"]["app"] == "qwen4-sglang"
    container = next(c for c in pod["spec"]["containers"] if c["name"] == "sglang")
    assert int(container["resources"]["limits"]["nvidia.com/gpu"]) == 2
    assert "--tp-size=2" in container["args"] and "--enable-metrics" in container["args"]
    assert "--served-model-name=Qwen4-35B-A3B" in container["args"]
    assert "ModelRoute" not in docs and "LLMSLORequirement" not in docs
    if scaling:
        assert docs["LLMScaler"]["spec"]["targetRef"]["name"] == "qwen4"
        assert "app" in docs["ServiceMonitor"]["spec"]["podTargetLabels"]
    else:
        assert docs["Deployment"]["spec"]["replicas"] == 1
        assert "LLMScaler" not in docs and "ServiceMonitor" not in docs


def test_qwen4_client_matches_the_sglang_release():
    from app.config import Settings
    from phanmovie_service.preprocess import config_from_settings

    values = yaml.safe_load((CONFIG / "client.yaml").read_text())
    model = yaml.safe_load((CONFIG / "sglang.yaml").read_text())
    assert set(values) == {"server"}
    env = {key: spec["value"] for key, spec in values["server"]["enhancerEnv"].items()}
    assert env["PHANMOVIE_ENHANCER_CONNECT_TIMEOUT_S"] == "10"
    assert env["PHANMOVIE_ENHANCER_WRITE_TIMEOUT_S"] == "60"
    assert env["PHANMOVIE_ENHANCER_TIMEOUT_S"] == "60"
    assert env["PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S"] == "60"
    cfg = config_from_settings(Settings(
        enhancer_primary_base_url=env["PHANMOVIE_ENHANCER_PRIMARY_BASE_URL"],
        enhancer_primary_model=env["PHANMOVIE_ENHANCER_PRIMARY_MODEL"],
    ))
    assert cfg.configured and env["PHANMOVIE_ENHANCER_EXTERNAL_FIRST"] == "false"
    candidate = next(cfg.candidates())
    assert candidate.model == model["model"]["name"]
    assert candidate.chat_url == f'http://qwen4:{model["service"]["port"]}/v1/chat/completions'
