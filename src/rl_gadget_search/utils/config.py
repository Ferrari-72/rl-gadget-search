"""Very small config loader for simple key-value files."""

from __future__ import annotations

from pathlib import Path


def _parse_scalar(raw: str):
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def load_simple_config(path: Path) -> dict[str, object]:
    config: dict[str, object] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, value = stripped.split(":", maxsplit=1)
        config[key.strip()] = _parse_scalar(value.strip())
    return config
