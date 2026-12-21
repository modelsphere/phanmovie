"""Internal, bounded issue codes. Keep public task errors independent."""

import re


NSFW = "W1001"
ENHANCER_ERRORS = (
    "E2001", "E2002", "E2003", "E2004", "E2005", "E2006", "E2007",
    "E2008", "E2009", "E2010", "E2011", "E2012", "E2099",
)
DATABASE_ERRORS = ("E3001", "E3002", "E3003")
GPU_ERRORS = ("E4001", "E4002", "E4003", "E4004")
ERROR_STAGES = {
    **dict.fromkeys(("E1001", "E1002", "E1003", "E1004", "E1005", "E1006", "E1099"), "input"),
    **dict.fromkeys(ENHANCER_ERRORS, "enhancer"),
    **dict.fromkeys(DATABASE_ERRORS, "database"),
    **dict.fromkeys(("E3004", "E3005"), "executor"),
    **dict.fromkeys(GPU_ERRORS, "gpu"),
    "E5001": "storage",
    "E9999": "unknown",
}
GPU_OOM = re.compile(
    r'\b(?:(?:CUDA|GPU) (?:out of memory|OOM)|CUDA error: out of memory|'
    r'CUDA_ERROR_OUT_OF_MEMORY|torch\.cuda\.OutOfMemoryError)\b',
    re.IGNORECASE,
)


def issue(code: str, model: str | None = None) -> dict[str, str]:
    if code == NSFW or code in ENHANCER_ERRORS:
        return {"code": code, "model": model or "unknown"}
    return {"code": code if code in ERROR_STAGES else "E9999", "model": "none"}


def database_code(exc: Exception) -> str | None:
    from psycopg import OperationalError
    from psycopg.errors import LockNotAvailable, QueryCanceled
    from psycopg_pool import PoolTimeout

    if isinstance(exc, PoolTimeout):
        return "E3001"
    if isinstance(exc, (LockNotAvailable, QueryCanceled)):
        return "E3003"
    if isinstance(exc, OperationalError):
        return "E3002"
    return None


def preparation_code(exc: Exception) -> str:
    if isinstance(exc, OSError):
        return "E5001"
    if isinstance(exc, ValueError):
        return "E1099"
    return database_code(exc) or "E9999"


def gpu_code(exc: Exception, *, validating: bool = False) -> str:
    # The resident worker wraps the original failure with its CLI log tail.
    cause = exc.__cause__ or exc
    if isinstance(cause, TimeoutError):
        return "E4004" if validating else "E4002"
    if isinstance(cause, OSError) and not isinstance(cause, ConnectionError):
        return "E5001"
    if validating:
        return "E4004"
    return "E4001" if GPU_OOM.search(str(exc)) else "E4003"
