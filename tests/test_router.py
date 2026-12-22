import json

import httpx
import pytest

from phanmovie_router.protocol import TASKS, WORKFLOWS
from phanmovie_router.server import RouterSettings, create_app


def router(handler, *, mapping=None, **settings):
    if mapping is None:
        mapping = {name: ["http://" + name.replace("_", "-")] for name in WORKFLOWS}
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return create_app(mapping, settings=RouterSettings(**settings), client=client).test_client()


def reply(status=200, data=b"ok", **headers):
    return httpx.Response(status, stream=httpx.ByteStream(data), headers=headers)


def test_standalone_router_reads_its_own_env_file(tmp_path, monkeypatch):
    config = tmp_path / "router.env"
    config.write_text(
        'PHANMOVIE_ROUTER_POOLS={"msr_two_stages":["http://msr"],"dfr_high_quality":["http://dfr"]}\n'
        "PHANMOVIE_REFERENCE_WORKFLOW=msr_two_stages\n"
    )
    monkeypatch.setenv("PHANMOVIE_ENV_FILE", str(config))
    monkeypatch.delenv("PHANMOVIE_ROUTER_POOLS", raising=False)
    monkeypatch.delenv("PHANMOVIE_REFERENCE_WORKFLOW", raising=False)
    monkeypatch.setenv("PHANMOVIE_STYLE_LORA_MAP", "unused by the router")
    hosts = []

    def upstream(req):
        hosts.append(req.url.host)
        return reply(200)

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        public = create_app(client=client).test_client()
        assert public.post(TASKS, json={"workflow": "dfr_high_quality"}).status_code == 200
        assert public.post(TASKS, json={"background_image": "data:image/png;base64,Ymc="}).status_code == 200
    assert hosts == ["dfr", "msr"]


@pytest.mark.parametrize(
    "path,data,target",
    [
        (TASKS, {}, "ti2vid-two-stages"),
        (TASKS, {"workflow": "dfr_high_quality"}, "dfr-high-quality"),
        (
            TASKS,
            {
                "content": [
                    {"type": "image_url", "image_url": {"url": "aW1hZ2U="}, "role": "first_frame"},
                    {"type": "image_url", "image_url": {"url": "aW1hZ2U="}, "role": "last_frame"},
                ]
            },
            "ti2vid-two-stages",
        ),
        (TASKS, {"content": [{"type": "image_url", "image_url": "aW1hZ2U="}]}, "dfr-msr"),
        (
            TASKS,
            {"content": [{"type": "image_url", "image_url": {"url": "aW1hZ2U="}, "role": "reference_image"}], "workflow": "msr_two_stages"},
            "msr-two-stages",
        ),
        (TASKS, {"background_image": "Ymc="}, "dfr-msr"),
        (TASKS, {"content": [{"type": "audio_url", "audio_url": "dm9pY2U="}], "background_image": "skipped"}, "ti2vid-two-stages"),
    ],
)
def test_creation_uses_workflow_and_preserves_request(path, data, target):
    def upstream(req):
        assert req.url.host == target
        assert json.loads(req.content) == data
        assert req.url.path == "/mount" + path
        assert req.url.query == b"x=1&x=2"
        assert req.headers["x-forwarded-host"] == "public.example"
        assert req.headers["x-forwarded-proto"] == "https"
        return reply(200)

    response = router(upstream).post(
        "/mount" + path + "?x=1&x=2",
        json=data,
        headers={
            "X-Forwarded-Prefix": "/mount",
            "X-Forwarded-Host": "public.example",
            "X-Forwarded-Proto": "https",
        },
    )
    assert response.status_code == 200


@pytest.mark.parametrize("field", ["image_url", "audio_url", "background_image"])
def test_media_urls_never_reach_a_backend(field):
    client = router(lambda _: pytest.fail("forwarded a media URL"))
    url = "https://example.invalid/media?signature=private-value"
    body = {"model": "phan-m1", "content": [{"type": "text", "text": "hello"}]}
    if field == "background_image":
        body[field] = url
    else:
        body["content"].append({"type": field, field: {"url": url}})
    response = client.post(TASKS, json=body)
    assert response.status_code == 400
    assert "Base64" in response.json["error"]
    assert "private-value" not in response.json["error"]


def test_round_robin_shared_reads_and_ranges():
    hosts = []

    def upstream(req):
        hosts.append(req.url.host)
        assert req.headers["range"] == "bytes=0-1"
        return reply(206, b"ab", **{"Content-Range": "bytes 0-1/4"})

    client = router(
        upstream, mapping={"ti2vid_two_stages": ["http://a", "http://b"], "dfr_msr": ["http://b"]}
    )
    for _ in range(3):
        result = client.get("/download/output/some.mp4", headers={"Range": "bytes=0-1"})
        assert (result.status_code, result.data, result.headers["Content-Range"]) == (
            206,
            b"ab",
            "bytes 0-1/4",
        )
    assert hosts == ["a", "b", "a"]


@pytest.mark.parametrize(
    "error,status,visited",
    [
        (httpx.ConnectError, 200, ["a", "b"]),
        (httpx.ConnectTimeout, 200, ["a", "b"]),
        (httpx.ReadTimeout, 502, ["a"]),
        (httpx.WriteError, 502, ["a"]),
        (None, 503, ["a"]),
    ],
)
def test_creation_retries_only_connection_failures(error, status, visited):
    hosts = []

    def upstream(req):
        hosts.append(req.url.host)
        if req.url.host == "a":
            if error:
                raise error("test failure", request=req)
            return reply(503)
        return reply(200)

    client = router(
        upstream, mapping={"ti2vid_two_stages": ["http://a", "http://b"], "dfr_msr": ["http://ref"]}
    )
    assert client.post(TASKS, json={}).status_code == status
    assert hosts == visited


def test_streamed_upload_is_replayed_and_released_before_response_close():
    body = b'{"content":[{"type":"image_url","image_url":"' + b"a" * (256 * 1024) + b'"}]}'
    attempts = []

    class Backend(httpx.BaseTransport):
        def handle_request(self, req):
            assert req.headers["content-length"] == str(len(body))
            assert "transfer-encoding" not in req.headers
            attempts.append(req)
            if req.url.host == "a":
                raise httpx.ConnectError("unreachable", request=req)
            assert b"".join(req.stream) == body
            return reply()

    with httpx.Client(transport=Backend()) as client:
        public = create_app({"dfr_msr": ["http://a", "http://b"]}, client=client,
                            settings=RouterSettings(reference_workflow="dfr_msr")).test_client()
        with public.post(TASKS, data=body, content_type="application/json", buffered=False) as response:
            assert response.status_code == 200
            assert [req.url.host for req in attempts] == ["a", "b"]
            for req in attempts:
                with pytest.raises(httpx.RequestNotRead):
                    _ = req.content
                with pytest.raises(ValueError, match="closed"):
                    next(iter(req.stream))
            assert response.data == b"ok"


def test_unavailable_workflow_preserves_v3_error():
    client = router(
        lambda _: pytest.fail("request escaped its pool"),
        mapping={"ti2vid_two_stages": ["http://ordinary"]},
        reference_workflow="msr_two_stages",
    )
    assert client.post(TASKS, json={"content": [{"type": "image_url", "image_url": "aW1hZ2U="}]}).status_code == 503


def test_video_download_stream_is_closed_on_disconnect():
    events = []

    class Video(httpx.SyncByteStream):
        def __iter__(self):
            events.append("first")
            yield b"first chunk"
            events.append("second")
            yield b"second chunk"

        def close(self):
            events.append("closed")

    client = router(lambda _: httpx.Response(200, headers={"Content-Type": "video/mp4"}, stream=Video()))
    result = client.get("/download/output/some.mp4", buffered=False)
    assert next(iter(result.response)) == b"first chunk"
    assert events == ["first"]
    result.close()
    assert events == ["first", "closed"]


@pytest.mark.parametrize("prefix", ["", "/movie"])
def test_retired_routes_are_unavailable_on_router_and_service(tmp_path, prefix):
    from app.config import Settings
    from phanmovie_service.web import create_app as create_service

    public = router(lambda _: pytest.fail("obsolete request reached an upstream"))
    service = create_service(Settings(output_dir=str(tmp_path))).test_client()
    headers = {"X-Forwarded-Prefix": prefix} if prefix else {}
    for method, path in (
        ("POST", "/v1/videos"), ("GET", "/v1/videos"), ("GET", "/v1/videos/id"),
        ("DELETE", "/v1/videos/id"), ("GET", "/v1/videos/id/content"),
        ("GET", "/v1/models"), ("POST", "/v1/prompts/enhance"),
        ("POST", "/v1/uploads"), ("GET", "/v1/uploads/image.png"),
    ):
        for client in (public, service):
            assert client.open(prefix + path, method=method, headers=headers).status_code == 404
