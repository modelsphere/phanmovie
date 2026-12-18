"""Check a Qwen4 SGLang endpoint with synthetic text, image and metrics probes."""

import argparse
import base64
import io
import json
import os
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageDraw


def _request(url, **kwargs):
    request = Request(url, **kwargs)
    key = os.environ.get("PHANMOVIE_ENHANCER_PRIMARY_API_KEY", "").strip()
    if key:
        request.add_unredirected_header("Authorization", f"Bearer {key}")
    return request


def complete(client, base_url, model, content):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = _request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with client.open(request, timeout=60) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if result["model"] != model or choice["finish_reason"] != "stop":
        raise ValueError("Unexpected model or incomplete generation")
    return choice["message"]["content"].strip()


def check(base_url, model):
    client = build_opener(ProxyHandler({}))
    with client.open(_request(base_url + "/v1/models"), timeout=10) as response:
        if model not in {m["id"] for m in json.load(response)["data"]}:
            raise ValueError(f"{model} is missing from the model list")
    text = complete(client, base_url, model, "三加二等于几？请只回答一个中文数字。")
    if "五" not in text:
        raise ValueError(f"Unexpected text answer: {text!r}")

    image = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(image).ellipse((32, 32, 192, 192), fill="blue")
    png = io.BytesIO()
    image.save(png, format="PNG")
    data = base64.b64encode(png.getvalue()).decode("ascii")
    answer = complete(client, base_url, model, [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        {"type": "text", "text": "白色背景上的圆是什么颜色？请只回答中文颜色名称。"},
    ])
    if "蓝" not in answer:
        raise ValueError(f"Unexpected image answer: {answer!r}")

    with client.open(_request(base_url + "/metrics"), timeout=10) as response:
        samples = {line.split()[0].split("{", 1)[0]
                   for line in response.read().decode().splitlines() if line.strip() and not line.startswith("#")}
    for metric in ("sglang:num_running_reqs", "sglang:num_queue_reqs"):
        if metric not in samples:
            raise ValueError(f"Missing SGLang metric: {metric}")
    return {"model": model, "text": text, "image": answer, "metrics": "ok"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8050",
                        help="SGLang HTTP root, with or without /v1")
    parser.add_argument("--model", default="Qwen4-35B-A3B")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/").removesuffix("/v1")
    print(json.dumps(check(base_url, args.model), ensure_ascii=False))


if __name__ == "__main__":
    main()
