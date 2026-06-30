from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP09 = ROOT / "experiments" / "09_strict_fxt_heat_benchmark"


def test_experiment_09_docs_define_corrected_g001_evidence_root():
    readme = (EXP09 / "README.md").read_text(encoding="utf-8")
    smoke = (EXP09 / "SMOKE_REPORT.md").read_text(encoding="utf-8")

    for text in (readme, smoke):
        assert "f(t,x)" in text
        assert "q(t,x)=gamma*f(t,x)" in text
        assert "scripts/verify_fxt_heat_suite.py" in text
        assert "ID_01" in text
        assert "experiments/06_large_pde" in text
        assert "experiment-08" in text
        assert "legacy `f(x)`" in text

    assert "strict_fxt_heat_v1" in readme
    assert "does_not_use_legacy_evidence" in readme
    assert "accepted" in readme
    assert "rejected" in readme
