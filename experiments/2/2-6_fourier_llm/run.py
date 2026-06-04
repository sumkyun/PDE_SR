"""
Experiment 2-6: Fourier-only constrained SR loop (LLM in the loop).

Hypothesis: The 1차/2-1 failure to recover the TRUE f modes came from the LLM
proposing non-Fourier junk (x0 linear, constant) plus a 5-term cap < 8 GT modes.
If we FORCE Fourier-only terms (np.sin/np.cos(k*np.pi*x0)) and allow up to 8 terms,
the LLM loop should land on the correct mode structure, and an lstsq projection of
the recovered f onto the 8 GT modes should recover the true coefficients far better
than the unconstrained baseline.

Method:
  (a) map .env KEY -> os.environ['OPENROUTER_API_KEY'] BEFORE importing evolution/main.
  (b) monkeypatch utils.validate_terms -> Fourier-only, <=8 terms (keep (is_valid,msg)).
  (c) monkeypatch prompt.make_sampler_ODE_prompt + data_loader.create_describe text to
      instruct: ONLY np.sin(k*np.pi*x0)/np.cos(k*np.pi*x0), up to 8, no x0/poly/constant.
  (d) main.main(problem_name=<problem>, evolution_num=8, max_params=12, num_equations=3, dim=2).
  (e) read newest logs/<problem>/.../report/final_report.json, take best x0_t code+params,
      eval f on xs, project onto 8 Fourier modes (lstsq) -> 8 coeffs, compute NMSE.

This script ONLY reads shared code/data; it monkeypatches in-process (no file edits).
"""

import os
import re
import sys
import json
import glob
import traceback
from pathlib import Path

import numpy as np

# Run from the project root so relative paths (./data, ./logs) resolve.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from experiment_utils import (
    compute_ood_nmse_heat_only,
    gt_fourier_coeffs,
    gt_g_from_meta,
    load_problem_meta,
    parse_problem_arg,
    pde_params_from_meta,
)

ARGS = parse_problem_arg("Experiment 2-6 Fourier-only constrained SR loop")
PROBLEM = ARGS.problem
META = load_problem_meta(PROBLEM)
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Ground truth / PDE params from metadata
# ---------------------------------------------------------------------------
GT_COEFFS = gt_fourier_coeffs(META)
GT_G = gt_g_from_meta(META)
PDE_PARAMS = pde_params_from_meta(META)


def fourier_basis(xs):
    """Return (Nx, 8) design matrix [sin1,cos1,sin2,cos2,sin3,cos3,sin4,cos4]."""
    xs = np.asarray(xs, dtype=float)
    cols = []
    for k in range(1, 5):
        cols.append(np.sin(k * np.pi * xs))
        cols.append(np.cos(k * np.pi * xs))
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------------------
# (a) API key from .env KEY -> OPENROUTER_API_KEY  (BEFORE importing evolution/main)
# ---------------------------------------------------------------------------
from dotenv import dotenv_values

key = dotenv_values(PROJECT_ROOT / ".env").get("KEY")
if key:
    os.environ["OPENROUTER_API_KEY"] = key
    print("[2-6] OPENROUTER_API_KEY set from .env KEY.")
else:
    print("[2-6] WARNING: no KEY found in .env")


# ---------------------------------------------------------------------------
# (b) Fourier-only validate_terms
# ---------------------------------------------------------------------------
# Accept a single term iff it is exactly np.sin(...) or np.cos(...) whose argument
# is k*np.pi*x0 (k a positive integer, with optional np. prefix, * optional around pi).
# We allow the bare forms sin(...)/cos(...) too because terms_to_function_code adds np.
_FOURIER_RE = re.compile(
    r"""^\s*
        (?:np\.)?(?:sin|cos)        # sin or cos (np. optional)
        \(\s*
        (?:                          # argument: k*np.pi*x0  (k integer, optional)
            (?:(\d+)\s*\*\s*)?        # optional integer coefficient k
            (?:np\.)?pi               # pi (np. optional)
            \s*\*\s*x0                # * x0
        )
        \s*\)\s*$
    """,
    re.VERBOSE,
)


def _is_fourier_term(term: str) -> bool:
    t = str(term).strip()
    return bool(_FOURIER_RE.match(t))


def fourier_only_validate_terms(terms, func_name, dim, max_params):
    """Drop-in replacement for utils.validate_terms.

    Rejects a candidate if it has >8 terms OR if ANY term is not a pure
    np.sin/np.cos(k*np.pi*x0) Fourier term. Keeps (is_valid, msg) signature.

    Only the forcing column (x0_t) carries LLM-proposed terms; the boundary
    constant column (x1_t) is auto-filled with ["1"] by parse_candidates, so we
    must let the literal "1" pass for any non-x0 column.
    """
    # Boundary-constant auto column: parse_candidates calls validate_terms only on
    # LLM fields (x0_t). The const col (x1_t) is built directly via
    # terms_to_function_code(["1"], ...) and never validated. So here we only ever
    # see the forcing field. Still, be defensive about the "1" auto term.
    if terms == ["1"]:
        return True, ""

    if len(terms) > 8:
        return False, f"{func_name}: too many terms ({len(terms)} > 8) [Fourier-only cap]"

    if len(terms) == 0:
        return False, f"{func_name}: no terms proposed"

    for term in terms:
        if not _is_fourier_term(term):
            return False, (
                f"{func_name}: non-Fourier term '{term}' rejected "
                f"(only np.sin/np.cos(k*np.pi*x0) allowed)"
            )

    # Reject duplicate modes (same exact term twice) to avoid wasted params.
    norm = [re.sub(r"\s+", "", str(t)) for t in terms]
    if len(set(norm)) != len(norm):
        return False, f"{func_name}: duplicate Fourier terms not allowed"

    return True, ""


# ---------------------------------------------------------------------------
# (c) Prompt / describe overrides: instruct Fourier-only, up to 8.
# ---------------------------------------------------------------------------
import prompt as prompt_mod
import data_loader as dl_mod

_FOURIER_PROMPT = """You are discovering the UNKNOWN forcing term f(x0) of a KNOWN PDE.

# System
{describe}

{previous_attempt}
# Rules (STRICT)
- Propose terms for f ONLY (g is a constant, found automatically).
- Propose ONLY pure Fourier modes: np.sin(k*np.pi*x0) or np.cos(k*np.pi*x0),
  where k is a positive integer (1, 2, 3, 4, ...).
- ABSOLUTELY NO other term types: no "x0", no polynomials, no "1"/constant,
  no products, no exp/log. Such candidates are REJECTED by the validator.
- Terms WITHOUT coefficients; the system attaches a trainable coefficient to each.
  Correct: "np.sin(np.pi*x0)", "np.cos(2*np.pi*x0)".  Wrong: "x0", "1", "0.5*x0".
- Propose UP TO 8 terms. A good guess covers both sin and cos for k = 1..4, e.g.
  sin(pi x0), cos(pi x0), sin(2 pi x0), cos(2 pi x0), sin(3 pi x0), cos(3 pi x0),
  sin(4 pi x0), cos(4 pi x0).
- The spatial variable is x0 (in [0, 1]). Use `import numpy as np` and np.pi only.
- Give a one-line reasoning per term, and differ from the previous attempt.

# Example
{example_section}
"""


def fourier_make_prompt(
    x_cols,
    func_names,
    max_params,
    describe="",
    dim=1,
    previous_attempt_str="",
    field_names=None,
):
    if not field_names:
        field_names = [f"x{i}_t" for i in range(dim)]
    prev = previous_attempt_str if previous_attempt_str else ""
    # Reuse the module's example builder so field formatting stays consistent.
    example_section = prompt_mod._example_section(field_names)
    return _FOURIER_PROMPT.format(
        describe=describe,
        previous_attempt=prev,
        example_section=example_section,
    )


_orig_create_describe = dl_mod.create_describe


def fourier_create_describe(problem_name):
    base = _orig_create_describe(problem_name)
    extra = (
        "\n\nIMPORTANT: f(x0) is a sum of pure Fourier modes only. Propose ONLY "
        "np.sin(k*np.pi*x0) and np.cos(k*np.pi*x0) (k a positive integer), up to 8 "
        "terms. Do NOT propose x0, polynomials, or a constant."
    )
    return base + extra


def install_patches():
    import utils
    utils.validate_terms = fourier_only_validate_terms
    prompt_mod.make_sampler_ODE_prompt = fourier_make_prompt
    dl_mod.create_describe = fourier_create_describe
    # evolution.py does `from prompt import make_sampler_ODE_prompt` — patch the
    # already-imported reference there too if present.
    try:
        import evolution
        if hasattr(evolution, "make_sampler_ODE_prompt"):
            evolution.make_sampler_ODE_prompt = fourier_make_prompt
        if hasattr(evolution, "create_describe"):
            evolution.create_describe = fourier_create_describe
    except Exception as e:
        print(f"[2-6] note: could not patch evolution-level refs: {e}")
    # main.py does `from data_loader import create_describe` — patch its ref too.
    try:
        import main as main_mod
        if hasattr(main_mod, "create_describe"):
            main_mod.create_describe = fourier_create_describe
    except Exception as e:
        print(f"[2-6] note: could not patch main-level create_describe: {e}")
    print("[2-6] Patches installed: validate_terms (Fourier-only<=8), prompt, describe.")


# ---------------------------------------------------------------------------
# Helpers to find newest report and recover f.
# ---------------------------------------------------------------------------
def newest_final_report():
    pattern = os.path.join(PROJECT_ROOT, "logs", PROBLEM, "*", "*", "report", "final_report.json")
    reports = glob.glob(pattern)
    if not reports:
        return None
    reports.sort(key=os.path.getmtime)
    return reports[-1]


def eval_f_from_code(code_str, params, xs):
    """Compile x0_t code and evaluate f on xs (x1 unused -> zeros)."""
    from utils import make_function_from_code
    func = make_function_from_code(code_str, "x0_t")
    xs = np.asarray(xs, dtype=float)
    x1 = np.zeros_like(xs)
    p = np.asarray(params, dtype=float)
    return np.asarray(func(xs, x1, p), dtype=float)


def main():
    result = {
        "name": "2-6_fourier_llm",
        "problem": PROBLEM,
        "ran_ok": False,
        "recovered_coeffs": [0.0] * 8,
        "coeff_rms": float("nan"),
        "g": float("nan"),
        "nmse_ood": None,
        "nmse_final_t": None,
        "notes": "",
        "report_path": None,
        "f_code": None,
        "f_params": None,
    }

    install_patches()

    from data_loader import load_raw_grids
    raw = load_raw_grids(PROBLEM)
    xs_ood = raw["ood"][1]

    # ---- run the LLM loop ----
    llm_ok = False
    llm_note = ""
    try:
        import main as main_mod
        main_mod.main(
            problem_name=PROBLEM,
            evolution_num=8,
            max_params=12,
            num_equations=3,
            dim=2,
        )
        llm_ok = True
    except Exception as e:
        llm_note = f"LLM loop errored: {e}"
        print("[2-6] " + llm_note)
        traceback.print_exc()

    # ---- read newest report ----
    rpt = newest_final_report()
    if rpt is None:
        result["notes"] = (llm_note + " | " if llm_note else "") + "No final_report.json found."
        with open(HERE / f"raw_result_{PROBLEM}.json", "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        return result

    result["report_path"] = rpt
    with open(rpt) as fh:
        report = json.load(fh)

    f_code = report.get("best_code_per_dim", {}).get("x0_t")
    f_params = report.get("best_params_per_dim", {}).get("x0_t")
    g_val = None
    # boundary constant lives in x1_t (single param). Fall back to report nmse g if absent.
    x1_params = report.get("best_params_per_dim", {}).get("x1_t")
    if x1_params:
        g_val = float(x1_params[0])

    result["f_code"] = f_code
    result["f_params"] = f_params

    if not f_code or f_params is None:
        result["notes"] = (
            (llm_note + " | " if llm_note else "")
            + f"Report missing x0_t code/params. Report={rpt}"
        )
        with open(HERE / f"raw_result_{PROBLEM}.json", "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        return result

    # ---- evaluate recovered f and project onto 8 Fourier modes ----
    try:
        f_on_xs = eval_f_from_code(f_code, f_params, xs_ood)
        B = fourier_basis(xs_ood)            # (Nx, 8)
        coeffs, *_ = np.linalg.lstsq(B, f_on_xs, rcond=None)  # project f -> 8 modes
        result["recovered_coeffs"] = [float(c) for c in coeffs]
        result["coeff_rms"] = float(np.sqrt(np.mean((coeffs - GT_COEFFS) ** 2)))
    except Exception as e:
        result["notes"] += f" | projection failed: {e}"
        print("[2-6] projection failed:", e)
        traceback.print_exc()

    if g_val is not None:
        result["g"] = g_val

    # ---- OOD NMSE via eval_report (use recovered f directly on the xs grid) ----
    try:
        import eval_report
        if g_val is None:
            g_val = GT_G  # safety; should not happen
        out = compute_ood_nmse_heat_only(f_on_xs, g_val, raw["ood"], PDE_PARAMS)
        result["nmse_ood"] = out.get("nmse_ood")
        result["nmse_final_t"] = out.get("nmse_final_t")
    except Exception as e:
        result["notes"] += f" | nmse failed: {e}"
        print("[2-6] nmse failed:", e)
        traceback.print_exc()

    result["ran_ok"] = bool(
        llm_ok and result["f_code"] and not np.isnan(result["coeff_rms"])
    )
    if llm_note:
        result["notes"] = (llm_note + " | ") + result["notes"]

    with open(HERE / f"raw_result_{PROBLEM}.json", "w") as fh:
        json.dump(result, fh, indent=2, default=str)

    # Console summary
    print("\n================ 2-6 SUMMARY ================")
    print("report:", rpt)
    print("f_code:", f_code)
    print("f_params:", f_params)
    print("recovered coeffs (sin1,cos1,...,sin4,cos4):")
    print("  ", [round(c, 4) for c in result["recovered_coeffs"]])
    print("GT coeffs:", list(GT_COEFFS))
    print("coeff_rms:", result["coeff_rms"])
    print("g:", result["g"], "(GT", GT_G, ")")
    print("nmse_ood:", result["nmse_ood"], " nmse_final_t:", result["nmse_final_t"])
    print("ran_ok:", result["ran_ok"])
    print("=============================================\n")
    return result


if __name__ == "__main__":
    res = main()
    # Emit a machine-readable line for the orchestrator/agent to parse.
    print("RESULT_JSON_BEGIN")
    print(json.dumps({
        "name": res["name"],
        "coeff_rms": res["coeff_rms"],
        "recovered_coeffs": res["recovered_coeffs"],
        "g": res["g"],
        "nmse_ood": res["nmse_ood"],
        "nmse_final_t": res["nmse_final_t"],
        "ran_ok": res["ran_ok"],
        "notes": res["notes"],
        "problem": res.get("problem"),
    }, default=str))
    print("RESULT_JSON_END")
