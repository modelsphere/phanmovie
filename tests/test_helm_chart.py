import json
import shutil
import subprocess
from pathlib import Path

import pytest

from phanmovie_router.protocol import WORKFLOWS

yaml = pytest.importorskip("yaml")
pytestmark = pytest.mark.skipif(not shutil.which("helm"), reason="requires Helm")
CHART = Path(__file__).resolve().parents[1] / "charts" / "phanmovie"


def template(values):
    return subprocess.run(
        ["helm", "template", "movie", str(CHART), "-n", "video", "-f", "-"],
        input=json.dumps(values),
        text=True,
        capture_output=True,
        check=False,
    )


def resources(values):
    result = template(values)
    assert result.returncode == 0, result.stderr
    return {
        (doc["kind"], doc["metadata"]["name"]): doc
        for doc in yaml.safe_load_all(result.stdout)
    }


def route_map(docs):
    router = docs["Deployment", "movie-router"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    mapping = next(
        e["value"] for e in router["env"] if e["name"] == "PHANMOVIE_ROUTER_POOLS"
    )
    return json.loads(mapping)


def test_each_workflow_routes_to_a_ready_deployment_and_pairs_by_pod_ip():
    docs = resources({})
    router_pod = docs["Deployment", "movie-router"]["spec"]["template"]["spec"]
    assert "priorityClassName" not in router_pod
    routes = route_map(docs)
    assert routes.keys() == WORKFLOWS
    assert docs["PersistentVolumeClaim", "movie-output"]["spec"]["accessModes"] == [
        "ReadWriteMany"
    ]
    assert not any(kind == "StatefulSet" for kind, name in docs)
    for pool, urls in routes.items():
        name = "movie-" + pool.replace("_", "-")
        workload = docs["Deployment", name]["spec"]
        assert ("Service", name + "-pods") not in docs
        api = docs["Service", name]["spec"]
        assert urls == [f"http://{name}:8000"]
        assert api["ports"] == [{"name": "http", "port": 8000, "targetPort": "http"}]
        assert (
            api["selector"]
            == workload["selector"]["matchLabels"]
            == workload["template"]["metadata"]["labels"]
        )
        assert workload["strategy"] == {
            "type": "RollingUpdate", "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1}
        }
        assert workload["progressDeadlineSeconds"] == 7200
        assert workload["replicas"] == 1

        pod = workload["template"]["spec"]
        assert "schedulerName" not in pod and "priorityClassName" not in pod
        server, executor = pod["containers"]
        assert server["args"] == ["service"] and executor["args"] == ["executor"]
        assert all("lifecycle" not in container for container in pod["containers"])
        assert pod["terminationGracePeriodSeconds"] == 60
        assert server["readinessProbe"]["httpGet"]["path"] == "/readyz"
        assert executor["startupProbe"]["exec"] == executor["readinessProbe"]["exec"]
        assert executor["resources"]["limits"]["nvidia.com/gpu"] == 2
        server_env = {e["name"]: e for e in server["env"]}
        executor_env = {e["name"]: e for e in executor["env"]}
        assert "PHANMOVIE_EXECUTOR_URL" not in server_env
        assert server_env.pop("POD_IP")["valueFrom"]["fieldRef"]["fieldPath"] == "status.podIP"
        assert executor_env["PHANMOVIE_GPU_IDS"]["value"] == "0,1"
        assert executor_env["PHANMOVIE_RETENTION_HOURS"]["value"] == "24"
        assert executor_env["PHANMOVIE_EXECUTION_MODE"]["value"] == "dual_gpu_shared_dev"
        assert server_env == executor_env
        assert server_env["PHANMOVIE_POOL"]["value"] == pool
        for key in ("PHANMOVIE_DATABASE_URL", "PHANMOVIE_INTERNAL_TOKEN"):
            assert server_env[key]["valueFrom"]["secretKeyRef"] == {
                "name": "movie-runtime",
                "key": key,
            }
        volumes = {v["name"]: v for v in pod["volumes"]}
        assert volumes["output"]["persistentVolumeClaim"]["claimName"] == "movie-output"
        assert volumes["models"]["hostPath"] == {
            "path": "/data/models",
            "type": "Directory",
        }
        for mount in server["volumeMounts"]:
            assert mount in executor["volumeMounts"]


@pytest.mark.parametrize("extra_env", [
    [],
    [{"name": "PHANMOVIE_RETENTION_HOURS", "value": "72"}],
    [{"name": "PHANMOVIE_RETENTION_HOURS", "valueFrom": {
        "configMapKeyRef": {"name": "retention", "key": "hours"}
    }}],
])
def test_retention_can_be_overridden_without_duplicate_env_entries(extra_env):
    docs = resources({"runtime": {"retentionHours": 48, "extraEnv": extra_env}})
    pod = docs["Deployment", "movie-msr-two-stages"]["spec"]["template"]["spec"]
    expected = extra_env or [{"name": "PHANMOVIE_RETENTION_HOURS", "value": "48"}]
    for container in pod["containers"]:
        assert [e for e in container["env"] if e["name"] == "PHANMOVIE_RETENTION_HOURS"] == expected


def test_custom_download_origin_on_every_server():
    expected = "https://video.example.org/media"
    docs = resources({"server": {"config": {"publicBaseUrl": expected}}})
    for pool in route_map(docs):
        name = "movie-" + pool.replace("_", "-")
        pod = docs["Deployment", name]["spec"]["template"]["spec"]
        server, executor = pod["containers"]
        key = "PHANMOVIE_PUBLIC_BASE_URL"
        assert [e["value"] for e in server["env"] if e["name"] == key] == [expected]
        assert all(e["name"] != key for e in executor["env"])


def test_pre_stop_budget_can_be_overridden_or_disabled_per_pool():
    docs = resources({"pools": {
        "ti2vid_two_stages": {"preStopDrainSeconds": 15},
        "msr_two_stages": {"preStopDrainSeconds": 0},
    }})
    for name, seconds, enabled in [("ti2vid-two-stages", 15, True), ("msr-two-stages", 30, False)]:
        pod = docs["Deployment", "movie-" + name]["spec"]["template"]["spec"]
        assert pod["terminationGracePeriodSeconds"] == seconds + 30
        server, executor = pod["containers"]
        assert "lifecycle" not in server
        assert ("lifecycle" in executor) == enabled
        for container in pod["containers"]:
            assert next(e["value"] for e in container["env"] if e["name"] == "PHANMOVIE_DRAIN_SECONDS") == str(seconds)


def test_dedicated_text_gpu_is_rejected():
    result = template({"pools": {"ti2vid_two_stages": {"dedicatedTextGpu": True}}})
    assert result.returncode != 0
    assert "dedicatedTextGpu" in result.stderr


def test_single_pool_with_existing_storage_and_monitoring():
    pool = "msr_two_stages"
    docs = resources(
        {
            "pools": {k: 2 if k == pool else 0 for k in WORKFLOWS},
            "runtime": {"existingSecret": "credentials", "referenceWorkflow": pool},
            "sharedStorage": {"existingClaim": "results"},
            "models": {"existingClaim": "weights"},
            "serviceMonitor": {"enabled": True},
            "router": {
                "service": {"type": "NodePort", "port": 9090, "nodePort": 30880}
            },
        }
    )
    name = "movie-msr-two-stages"
    assert route_map(docs) == {pool: [f"http://{name}:8000"]}
    assert {n for kind, n in docs if kind == "Deployment"} == {name, "movie-router"}
    assert not any(kind == "PersistentVolumeClaim" for kind, _ in docs)
    workload = docs["Deployment", name]["spec"]
    assert workload["replicas"] == 2
    pod = workload["template"]["spec"]
    claims = {
        v["name"]: v["persistentVolumeClaim"]
        for v in pod["volumes"]
        if "persistentVolumeClaim" in v
    }
    assert claims == {
        "models": {"claimName": "weights", "readOnly": True},
        "output": {"claimName": "results"},
    }
    env = {e["name"]: e for e in pod["containers"][0]["env"]}
    assert (
        env["PHANMOVIE_INTERNAL_TOKEN"]["valueFrom"]["secretKeyRef"]["name"]
        == "credentials"
    )
    assert env["POD_IP"]["valueFrom"]["fieldRef"]["fieldPath"] == "status.podIP"
    assert docs["Service", "movie-router"]["spec"]["ports"][0]["nodePort"] == 30880
    labels = docs["ServiceMonitor", "movie"]["spec"]["selector"]["matchLabels"]
    monitored = [
        n
        for (k, n), d in docs.items()
        if k == "Service" and labels.items() <= d["metadata"]["labels"].items()
    ]
    assert monitored == [name]
    assert "scrapeTimeout" not in docs["ServiceMonitor", "movie"]["spec"]["endpoints"][0]


def test_custom_scheduling_and_monitoring():
    docs = resources({
        "router": {"priorityClassName": "frontend"},
        "executor": {"schedulerName": "gpu-scheduler", "priorityClassName": "batch",
                     "nodeSelector": {"accelerator": "gpu"}},
        "serviceMonitor": {"enabled": True, "scrapeTimeout": "10s"},
    })
    pod = docs["Deployment", "movie-msr-two-stages"]["spec"]["template"]["spec"]
    assert pod["schedulerName"] == "gpu-scheduler"
    assert pod["priorityClassName"] == "batch"
    assert pod["nodeSelector"] == {"accelerator": "gpu"}
    assert docs["Deployment", "movie-router"]["spec"]["template"]["spec"]["priorityClassName"] == "frontend"
    assert docs["ServiceMonitor", "movie"]["spec"]["endpoints"][0]["scrapeTimeout"] == "10s"


def test_enhancer_credentials_are_scoped_to_the_server():
    old_env = [
        {"name": "PHANMOVIE_PREPARE_WORKERS", "value": "3"},
        {"name": "PHANMOVIE_ENHANCER_MODEL", "value": "old-model"},
        {"name": "PHANMOVIE_ENHANCER_API_KEY", "valueFrom": {"secretKeyRef": {"name": "old", "key": "key"}}},
    ]
    config = {
        "PHANMOVIE_ENHANCER_MODEL": {"value": "example-model"},
        "PHANMOVIE_ENHANCER_BASE_URL": {"value": "https://enhancer.example.org/v1"},
        "PHANMOVIE_ENHANCER_API_KEY": {"valueFrom": {"secretKeyRef": {
            "name": "enhancer", "key": "key"}}},
    }
    docs = resources({"runtime": {"extraEnv": old_env}, "server": {"enhancerEnv": config}})
    for pool in ("ti2vid-two-stages", "msr-two-stages"):
        server, executor = docs["Deployment", "movie-" + pool]["spec"]["template"]["spec"]["containers"]
        env = {e["name"]: e for e in server["env"]}
        assert len(env) == len(server["env"])
        for key, spec in config.items():
            assert env[key] == {"name": key, **spec}
        assert "PHANMOVIE_ENHANCER_EXTERNAL_FIRST" not in env
        assert old_env[0] in server["env"] and old_env[0] in executor["env"]
        assert not any(e["name"].startswith("PHANMOVIE_ENHANCER_") for e in executor["env"])


def test_pool_switch_and_replica_count_control_different_resources():
    pool = "ti2vid_two_stages"
    name = "movie-ti2vid-two-stages"
    pools = {k: {"enabled": False} for k in WORKFLOWS}
    pools[pool] = {"enabled": True, "replicaCount": 0}
    stopped = resources({"pools": pools})
    assert route_map(stopped) == {pool: [f"http://{name}:8000"]}
    assert ("Service", name) in stopped and ("Service", name + "-pods") not in stopped
    assert stopped["Deployment", name]["spec"]["replicas"] == 0
    assert not any("dfr-msr" in resource_name for _, resource_name in stopped)

    pools[pool]["replicaCount"] = 2
    running = resources({"pools": pools})
    legacy = resources({"pools": {k: 2 if k == pool else 0 for k in WORKFLOWS}})
    assert running == legacy
    assert running["Deployment", "movie-router"] == stopped["Deployment", "movie-router"]


def test_per_pool_weights_are_applied_to_both_containers_and_other_pools_inherit():
    docs = resources({
        "models": {"existingClaim": "shared-weights", "root": "global-model"},
        "pools": {
            "dfr_msr": {"models": {
                "existingClaim": "", "hostPath": "/cache/ref", "mountPath": "/weights",
                "root": "ref-model", "msrLora": "ref/lora.safetensors",
            }},
        },
    })
    for pool in WORKFLOWS:
        pod = docs["Deployment", "movie-" + pool.replace("_", "-")]["spec"]["template"]["spec"]
        volume = next(v for v in pod["volumes"] if v["name"] == "models")
        if pool == "dfr_msr":
            assert volume["hostPath"] == {"path": "/cache/ref", "type": "Directory"}
            mount, root, lora = "/weights", "ref-model", "ref/lora.safetensors"
        else:
            assert volume["persistentVolumeClaim"] == {"claimName": "shared-weights", "readOnly": True}
            mount, root = "/mnt/models", "global-model"
            lora = "LTX-2.5-Multiple-Subject-Reference/LTX-2.5-Licon-MSR-V2.safetensors"
        for container in pod["containers"]:
            assert {"name": "models", "mountPath": mount, "readOnly": True} in container["volumeMounts"]
            env = {e["name"]: e.get("value") for e in container["env"]}
            assert env["PHANMOVIE_MODEL_ROOT"] == f"{mount}/{root}"
            assert env["PHANMOVIE_MSR_LORA"] == f"{mount}/{lora}"


@pytest.mark.parametrize(
    "values",
    [
        {"pools": dict.fromkeys(WORKFLOWS, 0)},
        {"pools": {k: {"enabled": False} for k in WORKFLOWS}},
        {"pools": {"dfr_msr": {"enabled": "false"}}},
        {"pools": {"dfr_msr": {"replicaCount": -1}}},
        {"pools": {"dfr_msr": {"replicas": 2}}},
        {"pools": {"other": 1}},
        {"executor": {"resources": {"limits": {"nvidia.com/gpu": 1}}}},
    ],
)
def test_invalid_deployment_is_rejected(values):
    assert template(values).returncode != 0


def test_access_log_migration_and_collector_ownership():
    modes = {mode: resources({"accessLog": {"mode": mode}})
             for mode in ("legacy", "shard", "collect")}
    collector_key = "Deployment", "movie-access-collector"
    assert collector_key not in modes["legacy"] and collector_key not in modes["shard"]
    collector = modes["collect"][collector_key]["spec"]
    assert collector["replicas"] == 1 and collector["strategy"]["type"] == "Recreate"
    pod = collector["template"]["spec"]
    assert pod["volumes"] == [{"name": "output", "persistentVolumeClaim": {"claimName": "movie-output"}}]
    assert pod["containers"][0]["args"] == ["collect-access-log"]
    pool = "Deployment", "movie-msr-two-stages"
    assert modes["shard"][pool] == modes["collect"][pool]
    for mode, docs in modes.items():
        for container in docs[pool]["spec"]["template"]["spec"]["containers"]:
            fields = {e["name"]: e["valueFrom"]["fieldRef"]["fieldPath"] for e in container["env"]
                      if e["name"].startswith("PHANMOVIE_ACCESS_LOG_POD_")}
            assert fields == ({} if mode == "legacy" else {
                "PHANMOVIE_ACCESS_LOG_POD_UID": "metadata.uid",
                "PHANMOVIE_ACCESS_LOG_POD_NAME": "metadata.name",
            })


@pytest.mark.parametrize("bounds", [
    {"minReplicas": 3},
    {"jobSLO": {"minReplicas": 2, "maxReplicas": 1}},
    {"minReplicas": 2, "jobSLO": {"minReplicas": 1}},
    {"jobSLO": {"maxReplicas": 3}},
])
def test_invalid_autoscaling_bounds_are_rejected(bounds):
    result = template({
        "serviceMonitor": {"enabled": True},
        "autoscaling": {"provider": "JobSLO", "decisionURL": "http://decision:80"},
        "pools": {"msr_two_stages": {"autoscaling": {"enabled": True, **bounds}}},
    })
    assert result.returncode != 0
    assert "msr_two_stages:" in result.stderr


def test_autoscaling_targets_only_the_enabled_pool_and_leaves_replicas_to_scaler():
    pool = "msr_two_stages"
    name = "movie-msr-two-stages"
    docs = resources({
        "serviceMonitor": {"enabled": True},
        "autoscaling": {"prometheusURL": "http://prometheus:9090"},
        "pools": {pool: {"autoscaling": {"enabled": True, "readyJobsPerReplica": 3}}},
    })
    assert [n for kind, n in docs if kind == "LLMScaler"] == [name]
    assert not any(kind == "JobSLORequirement" for kind, _ in docs)
    assert "replicas" not in docs["Deployment", name]["spec"]
    assert docs["Deployment", "movie-ti2vid-two-stages"]["spec"]["replicas"] == 1
    spec = docs["LLMScaler", name]["spec"]
    assert spec["targetRef"] == {"apiVersion": "apps/v1", "kind": "Deployment", "name": name}
    assert spec["metricProvider"] == "Prometheus"
    assert (spec["minReplicas"], spec["maxReplicas"]) == (1, 2)
    assert spec["scaleDown"] == {"behavior": "None", "stabilizationWindowSeconds": 300}
    queue, hold = spec["metrics"]
    selector = f'namespace="video",service="{name}",pool="{pool}"'
    assert f"max(phanmovie_pool_ready_jobs{{{selector}}})" in queue["query"]
    assert f'kube_deployment_status_replicas_ready{{namespace="video",deployment="{name}"}}' in queue["query"]
    assert queue["target"] == "3"
    assert hold["query"] == f"max(phanmovie_pool_executing_jobs{{{selector}}}) > bool 0"
    assert hold["target"] == "1"


def test_autoscaling_disabled_by_default_and_rejects_missing_monitor():
    assert not any(kind == "LLMScaler" for kind, _ in resources({}))
    values = {"pools": {"msr_two_stages": {"autoscaling": {"enabled": True}}}}
    result = template(values)
    assert result.returncode != 0
    assert "autoscaling requires serviceMonitor.enabled" in result.stderr


@pytest.mark.skipif(not shutil.which("promtool"), reason="requires Prometheus promtool")
def test_jobslo_queue_query(tmp_path):
    pool = "msr_two_stages"
    name = "movie-msr-two-stages"
    settings = {"enabled": True, "maxDepth": 1, "maxReplicas": 200, "jobSLO": {"maxReplicas": 5}}
    values = {
        "serviceMonitor": {"enabled": True},
        "autoscaling": {"provider": "JobSLO", "decisionURL": "http://decision:80"},
        "pools": {pool: {"autoscaling": settings}},
    }
    query = resources(values)["JobSLORequirement", name]["spec"]["queue"]["promql"]
    settings["maxDepth"] = 3
    deeper = resources(values)["JobSLORequirement", name]["spec"]["queue"]["promql"]
    labels = f'namespace="video",service="{name}",pool="{pool}"'
    other_pool = 'namespace="video",service="movie-ti2vid-two-stages",pool="ti2vid_two_stages"'

    def series(metric, labels, value):
        return {"series": f"{metric}{{{labels}}}", "values": str(value)}

    tests = []
    # A missing series is omitted entirely. Expected values are queue depths sent to decision-gen.
    cases = [
        # ready, executing, desired replicas, queue depth at target 1, queue depth at target 3
        (1, 1, 1, 2, 3),       # expand when one more job arrives during execution
        (0, 1, 2, 2, 6),       # protect a long-running job
        (0, 0, 2, 0, 0),       # empty, eligible for scale-down after stabilization
        (3, 0, 1, 3, 3),       # backlog without running jobs
        (None, 0, 2, 2, 6),    # partial or complete loss of job metrics
        (0, None, 1, 1, 3),
        (None, None, 2, 2, 6),
        (None, None, None, 5, 15),  # desired replica metric also missing
    ]
    for ready, executing, replicas, depth, deeper_depth in cases:
        inputs = [series("phanmovie_pool_ready_jobs", other_pool, 99)]
        for metric, value in (("ready", ready), ("executing", executing)):
            if value is not None:
                for pod in ("a", "b"):
                    inputs.append(series(f"phanmovie_pool_{metric}_jobs", f'{labels},pod="{pod}"', value))
        if replicas is not None:
            inputs.append(series("kube_deployment_spec_replicas", f'namespace="video",deployment="{name}"', replicas))
        tests.append({
            "name": f"ready={ready}, executing={executing}, replicas={replicas}",
            "input_series": inputs,
            "promql_expr_test": [
                {"expr": expr, "eval_time": "0m", "exp_samples": [{"labels": "{}", "value": expected}]}
                for expr, expected in ((query, depth), (deeper, deeper_depth))
            ],
        })
    suite = tmp_path / "queue.yml"
    suite.write_text(yaml.safe_dump({"tests": tests}))
    subprocess.run(["promtool", "test", "rules", str(suite)], check=True)


DEPLOY = CHART.parents[1] / "deploy"


def test_jobslo_can_use_capacity_guard_or_direct_queue():
    values = yaml.safe_load((DEPLOY / "autoscaling.yaml").read_text())
    name = "movie-ti2vid-two-stages"
    docs = resources(values)
    assert [n for kind, n in docs if kind == "LLMScaler"] == [name]
    assert [n for kind, n in docs if kind == "JobSLORequirement"] == [name]
    scaler = docs["LLMScaler", name]["spec"]
    slo = docs["JobSLORequirement", name]["spec"]
    assert scaler["targetRef"]["name"] == slo["serviceId"] == name
    assert scaler["serverAddress"] == values["autoscaling"]["decisionURL"]
    assert scaler["customProvider"] == {"namespace": "video", "serviceId": name, "path": "/decisions"}
    assert scaler["metricProvider"] == "Custom"
    assert slo["maximumDeployment"]["value"] == scaler["maxReplicas"] == 3
    query = slo["queue"]["promql"]
    assert "kube_deployment_spec_replicas" in query and "or vector(3)" in query
    values["pools"]["ti2vid_two_stages"]["autoscaling"]["jobSLO"]["holdWhileExecuting"] = False
    query = resources(values)["JobSLORequirement", name]["spec"]["queue"]["promql"]
    assert "kube_deployment_spec_replicas" not in query
    assert "phanmovie_pool_ready_jobs" in query and "phanmovie_pool_executing_jobs" in query


@pytest.mark.parametrize("provider", ["JobSLO", "Prometheus"])
def test_scaling_requires_configured_endpoint_and_positive_minimum(provider):
    values = {"serviceMonitor": {"enabled": True}, "autoscaling": {"provider": provider},
              "pools": {"dfr_msr": {"autoscaling": {"enabled": True}}}}
    key = "decisionURL" if provider == "JobSLO" else "prometheusURL"
    result = template(values)
    assert result.returncode and key in result.stderr
    values["autoscaling"][key] = "http://metrics:9090"
    values["pools"]["dfr_msr"]["autoscaling"]["minReplicas"] = 0
    assert template(values).returncode != 0


def test_model_route_matches_router_and_download_url():
    assert not any(k in {"ModelRoute", "JobSLORequirement", "ServiceMonitor"} for k, _ in resources({}))
    values = yaml.safe_load((DEPLOY / "modelroute.yaml").read_text())
    values["router"] = {"service": {"port": 8181}}
    docs = resources(values)
    route = docs["ModelRoute", "phanmovie"]
    assert route["apiVersion"] == "routing.modelsphere.dev/v1alpha1"
    assert route["spec"]["discovery"] == {"service": "video/movie-router", "port": 8181}
    nginx = route["spec"]["nginx"]
    assert nginx["service"] == values["modelRoute"]["openrestyService"]
    assert nginx["outputConfigMap"] == values["modelRoute"]["outputConfigMap"]
    env = docs["Deployment", "movie-dfr-msr"]["spec"]["template"]["spec"]["containers"][0]["env"]
    url = next(v["value"] for v in env if v["name"] == "PHANMOVIE_PUBLIC_BASE_URL")
    assert url == "https://video.example.org/" + nginx["route"]
    for key in ("openrestyService", "outputConfigMap"):
        for invalid in ("", "missing-namespace"):
            assert template({"modelRoute": {**values["modelRoute"], key: invalid}}).returncode != 0


def test_qwen4_overlay_configures_only_server():
    from app.config import Settings
    from phanmovie_service.preprocess import config_from_settings

    values = yaml.safe_load((DEPLOY / "qwen4/client.yaml").read_text())
    model = yaml.safe_load((DEPLOY / "qwen4/sglang.yaml").read_text())
    values["runtime"] = {"extraEnv": [{"name": "PHANMOVIE_ENHANCER_TIMEOUT_S", "value": "180"}]}
    docs = resources(values)
    for pool in WORKFLOWS:
        workload = docs["Deployment", "movie-" + pool.replace("_", "-")]
        server, executor = workload["spec"]["template"]["spec"]["containers"]
        assert not any(e["name"].startswith("PHANMOVIE_ENHANCER_") for e in executor["env"])
        env = {e["name"]: e["value"] for e in server["env"] if e["name"].startswith("PHANMOVIE_ENHANCER_")}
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
