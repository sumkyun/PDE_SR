from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from scripts.verify_fxt_heat_suite import verify_fxt_heat_suite_root

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = ROOT / "experiments" / "09_strict_fxt_heat_benchmark" / "generate_strict_fxt_heat.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("strict_fxt_heat_generator", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_generator_writes_strict_fxt_heat_suite(tmp_path: Path) -> None:
    generator = _load_generator()
    suite_root = tmp_path / "suite_v1"

    summary = generator.generate_suite(suite_root, accepted_target=4, nt_train=21, nt_ood=9, nx=25)
    report = verify_fxt_heat_suite_root(suite_root, min_accepted=4)

    assert summary["accepted_count"] == 4
    assert report["ok"] is True
    assert report["legacy_evidence_used"] is False
    assert set(summary["families"]) == {"polynomial", "fourier", "localized", "mixed"}
    assert summary["diversity_diagnostics"]["unique_source_skeletons"] == 4


def test_generated_metadata_is_fxt_only_and_has_no_legacy_evidence(tmp_path: Path) -> None:
    generator = _load_generator()
    suite_root = tmp_path / "suite_v1"
    generator.generate_suite(suite_root, accepted_target=4, nt_train=17, nt_ood=7, nx=21)

    forbidden = ("ID_01", "experiments/06_large_pde", "f(x)-only")
    for meta_path in sorted((suite_root / "json").glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        generation = meta["generation"]
        assert meta["equation_kind"] == "heat"
        assert meta["source_variables"] == ["t", "x"]
        assert "t" in generation["source_formula"] and "x" in generation["source_formula"]
        assert meta["does_not_use_legacy_evidence"] is True
        assert meta["data_source"] == "standalone_strict_fxt_heat_generator_v1"
        for key in ("source_benchmark", "benchmark_evidence", "benchmark_source", "source_dataset"):
            assert key not in meta
        serialized = json.dumps({"data_source": meta["data_source"], "provenance": meta["provenance"]})
        assert not any(token in serialized for token in forbidden)


def test_generator_cli_and_verifier_cli_smoke(tmp_path: Path) -> None:
    suite_root = tmp_path / "suite_v1"
    subprocess.run(
        [
            sys.executable,
            str(GENERATOR_PATH),
            "--output-root",
            str(suite_root),
            "--accepted-target",
            "2",
            "--nt-train",
            "15",
            "--nt-ood",
            "5",
            "--nx",
            "19",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_fxt_heat_suite.py"), str(suite_root), "--min-accepted", "2"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert '"ok": true' in proc.stdout
