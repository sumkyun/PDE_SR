from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "08_fxt_gpu_benchmark"


def _load_report_module():
    path = EXP / "write_smoke_report.py"
    spec = importlib.util.spec_from_file_location("fxt_smoke_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_environment_scaffold_is_conda_style_and_gpu_ready():
    env = (EXP / "environment.yml").read_text(encoding="utf-8")
    setup = (EXP / "setup_env.sh").read_text(encoding="utf-8")

    assert "pdesr-fxt-gpu-benchmark" in env
    assert "pytorch" in env
    assert "pytorch-cuda" in env
    assert "pytest" in env
    assert "micromamba" in setup
    assert "conda env" in setup
    assert "No micromamba, mamba, or conda" in setup


def test_docs_exclude_historical_fx_benchmarks():
    readme = (EXP / "README.md").read_text(encoding="utf-8")
    report = (EXP / "SMOKE_REPORT.md").read_text(encoding="utf-8")

    for text in (readme, report):
        assert "f(t,x)" in text
        assert "q(t,x) = gamma * f(t,x)" in text
        assert "ID_01" in text
        assert "experiments/06_large_pde" in text
        assert "excluded" in text.lower() or "not used" in text.lower()


def test_smoke_report_writer_renders_missing_metrics_template(tmp_path):
    module = _load_report_module()
    output = tmp_path / "SMOKE_REPORT.md"

    rendered = module.write_report(tmp_path / "missing_metrics.json", output)

    assert output.read_text(encoding="utf-8") == rendered
    assert "Status: not_run" in rendered
    assert "oracle_derivative_q_nmse" in rendered
    assert "raw_derivative_q_nmse" in rendered
    assert "ID_01" in rendered
    assert "experiments/06_large_pde" in rendered


def test_smoke_report_writer_cli_accepts_metrics_json(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        '{"status":"smoke_pass","device":"cuda","oracle_derivative_q_nmse":0.01,'
        '"raw_derivative_q_nmse":0.2,"fit_seconds":1.5,"iterations":4,'
        '"unknown_scalar_status":{"alpha":"fit","beta":"fit","lambda":"fit","gamma":"scale_ambiguous"}}',
        encoding="utf-8",
    )
    output = tmp_path / "report.md"

    completed = subprocess.run(
        [
            sys.executable,
            str(EXP / "write_smoke_report.py"),
            "--metrics-json",
            str(metrics),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    report = output.read_text(encoding="utf-8")
    assert "Status: smoke_pass" in report
    assert "| device | cuda |" in report
    assert "| gamma | scale_ambiguous |" in report
    assert "Primary identifiable target" in report
    assert completed.stdout == report + "\n"
