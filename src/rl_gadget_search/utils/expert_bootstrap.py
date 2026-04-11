"""Helpers to bootstrap expert templates from prior successful runs."""

from __future__ import annotations

import json
from pathlib import Path


def load_expert_templates(
    repo_root: Path,
    metric_paths: list[str],
    *,
    max_templates: int = 256,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    templates: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    for rel_path in metric_paths:
        path = (repo_root / rel_path).resolve()
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for sample in payload.get("successful_structures", []):
            node_mask_raw = sample.get("node_mask")
            edge_mask_raw = sample.get("edge_mask")
            if not isinstance(node_mask_raw, list) or not isinstance(edge_mask_raw, list):
                continue
            node_mask = tuple(1 if int(v) else 0 for v in node_mask_raw)
            edge_mask = tuple(1 if int(v) else 0 for v in edge_mask_raw)
            template = (node_mask, edge_mask)
            if template in seen:
                continue
            seen.add(template)
            templates.append(template)
            if len(templates) >= max_templates:
                return templates
    return templates
