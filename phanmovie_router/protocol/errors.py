"""Public HTTP error envelope used by the router and service."""

from typing import Any

from flask import jsonify


def error_response(
    message: str,
    *,
    type_: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
    status: int = 400,
):
    payload: dict[str, Any] = {
        "error": {
            "message": message,
            "type": type_,
            "code": code,
            "param": param,
        }
    }
    return jsonify(payload), status
