"""Shared utilities for strict_v2 LLM pilot runners."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

try:
    from dotenv import dotenv_values
except Exception:  # pragma: no cover
    dotenv_values = None

try:
    from .strict_v2_adapter import DEFAULT_MODEL, DEFAULT_ROOT, PROJECT_ROOT
except ImportError:  # direct script/sibling import
    from strict_v2_adapter import DEFAULT_MODEL, DEFAULT_ROOT, PROJECT_ROOT


def enforce_only_model(models: Iterable[str] | str) -> list[str]:
    if isinstance(models, str):
        models = [models]
    models = list(models)
    if models != [DEFAULT_MODEL]:
        raise ValueError(f"strict_v2 pilot allows exactly [{DEFAULT_MODEL!r}], got {models!r}")
    return models


def load_key() -> str | None:
    env_key = (
        os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPEN_ROUTER_API_KEY")
        or os.environ.get("KEY")
    )
    if env_key:
        return env_key
    if dotenv_values is None:
        return None
    vals = dotenv_values(PROJECT_ROOT / ".env")
    return (
        vals.get("OPENROUTER_API_KEY")
        or vals.get("OPEN_ROUTER_API_KEY")
        or vals.get("KEY")
    )


def utc_run_id(prefix: str = "pilot") -> str:
    return f"{prefix}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"


def create_run_dir(output_base: str | Path | None = None, run_id: str | None = None) -> Path:
    base = Path(output_base) if output_base is not None else PROJECT_ROOT / "experiments" / "02_strict_v2_llm_method_validation" / "outputs"
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    rid = run_id or utc_run_id()
    out = base / rid
    out.mkdir(parents=True, exist_ok=False)
    return out


def safe_model_alias(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def write_json(path: str | Path, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_fingerprint(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_tree(paths: Iterable[str | Path]) -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for root in paths:
        p = Path(root)
        if not p.exists():
            continue
        if p.is_file():
            files = [p]
        else:
            files = [x for x in p.rglob("*") if x.is_file()]
        for f in files:
            stat = f.stat()
            snap[str(f)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return snap


def diff_snapshot(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    bkeys = set(before)
    akeys = set(after)
    modified = [k for k in sorted(bkeys & akeys) if before[k] != after[k]]
    return {
        "added": sorted(akeys - bkeys),
        "removed": sorted(bkeys - akeys),
        "modified": modified,
    }


def count_status(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "row_count": len(rows),
        "llm_success_count": 0,
        "fallback_count": 0,
        "parse_error_count": 0,
        "credential_blocked_count": 0,
        "validation_error_count": 0,
        "runtime_error_count": 0,
        "hypothesis_error_count": 0,
    }
    for row in rows:
        status = str(row.get("status") or row.get("selection_source") or "")
        if row.get("llm_success") is True or (status in {"model", "llm_success"} and row.get("llm_success") is not False):
            counts["llm_success_count"] += 1
        if "fallback" in status or status == "fallback_or_baseline":
            counts["fallback_count"] += 1
        if "parse_error" in status:
            counts["parse_error_count"] += 1
        if "credential_blocked" in status:
            counts["credential_blocked_count"] += 1
        if "validation_error" in status:
            counts["validation_error_count"] += 1
        if "runtime_error" in status:
            counts["runtime_error_count"] += 1
        if "hypothesis_error" in status:
            counts["hypothesis_error_count"] += 1
    return counts


def write_run_config(run_dir: Path, *, method: str | None = None, root: str | Path = DEFAULT_ROOT, model: str = DEFAULT_MODEL, problems: list[str] | None = None, extra: dict[str, Any] | None = None) -> Path:
    config = {
        "strict_version": "strict_v2",
        "data_root": str(Path(root).as_posix() if not Path(root).is_absolute() else Path(root)),
        "models": [model],
        "model": model,
        "method": method,
        "problems": problems or [],
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        config.update(extra)
    return write_json(run_dir / "run_config.json", config)
