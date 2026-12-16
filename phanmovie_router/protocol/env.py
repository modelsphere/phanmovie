"""Read deployment settings for both sides of the public API."""

import os
from pathlib import Path


def _read_env_file(path: Path) -> dict[str, str]:
    """Minimal .env parser: KEY=value; # comment at line start or end."""
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        # strip inline comment (--# not preceded by escape)
        if "#" in value:
            value = value.split("#", 1)[0].rstrip()
        # strip simple surrounding quotes
        if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        out[key] = value
    return out


def load_env() -> dict[str, str]:
    """Merge env-file values (weakest) under os.environ (strongest)."""
    merged: dict[str, str] = {}
    env_file = os.environ.get("PHANMOVIE_ENV_FILE")
    candidates = [env_file] if env_file else (".env", ".env.local")
    for c in candidates:
        if not c:
            continue
        merged.update(_read_env_file(Path(c)))
    merged.update(os.environ)
    return merged
