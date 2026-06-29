"""
Main entry point for the LLM-guided PDE symbolic-regression experiment.

Discovers, as a coupled 2-equation system:
  - x0_t = f(x0): the spatial forcing term of a heat equation.
  - x1_t = g    : the Robin boundary constant.

The Scientist agent from the original DoLQ codebase has been removed; this runs
the Sampler + numerical-optimizer loop only.
"""

import os
import warnings
import argparse
import inspect
import platform
import sys
from typing import Callable, Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from tqdm import trange

from .evolution import (
    evolution_chain,
    init_score,
    start_runtime_metrics,
    finish_runtime_metrics,
    normalize_sampler_image_inputs,
    summarize_sampler_image_inputs,
)
from .config import (
    DEFAULT_NUM_EQUATIONS,
    DE_TOLERANCE,
    BFGS_TOLERANCE,
    PARALLEL_N_JOBS,
)
from .init_func_str import *
from .data_loader import (
    load_dataframes,
    create_describe,
    create_df_dict,
    load_raw_grids,
)
from . import eval_report
from .io_utils import (
    configure_experiment_logging,
    generate_logs_dir_name,
    get_experiment_logger,
    save_result,
    print_experiment_config,
    save_final_report,
    update_generated_equations,
)
from .compare import is_better_than

warnings.filterwarnings("ignore")
load_dotenv(".env")
LOGGER = get_experiment_logger(__name__)


SAMPLER_FEEDBACK_IMAGE_MODES = ("none", "best_f_plot", "best_f_xt_heatmap")


def _validate_sampler_feedback_inputs(
    sampler_feedback_image_mode: str,
    sampler_image_inputs: List[str],
) -> None:
    """Validate multimodal feedback-mode prerequisites."""
    if (
        sampler_feedback_image_mode in {"best_f_plot", "best_f_xt_heatmap"}
        and not sampler_image_inputs
    ):
        raise ValueError(
            f"sampler_feedback_image_mode={sampler_feedback_image_mode!r} "
            "requires at least one "
            "--sampler_image observed-u train heatmap. This pipeline uses "
            "explicit sampler image paths instead of guessing benchmark images."
        )


def _callable_accepts_keyword(callable_obj: Callable[..., Any], keyword: str) -> bool:
    """Return whether ``callable_obj`` can accept ``keyword``.

    This keeps main.py forward-compatible with evolution.py changes owned by
    another lane while preserving current behavior when the optional parameter
    is not present yet.
    """
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        or (
            parameter.name == keyword
            and parameter.kind
            in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        for parameter in signature.parameters.values()
    )


def _read_linux_cpu_model() -> Optional[str]:
    cpuinfo_path = Path("/proc/cpuinfo")
    if not cpuinfo_path.exists():
        return None
    try:
        for line in cpuinfo_path.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                return value.strip() or None
    except OSError:
        return None
    return None


def _get_total_memory_bytes() -> Optional[int]:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if isinstance(page_size, int) and isinstance(phys_pages, int):
            return page_size * phys_pages
    except (ValueError, OSError, AttributeError):
        pass
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        try:
            for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except (OSError, ValueError):
            return None
    return None


def _get_peak_process_memory_bytes() -> Optional[int]:
    try:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return int(peak_rss)
        return int(peak_rss) * 1024
    except (ImportError, AttributeError, ValueError, OSError):
        return None


def _bytes_to_gib(value: Optional[int]) -> Optional[float]:
    if value is None:
        return None
    return round(value / (1024**3), 3)


def collect_execution_environment() -> Dict[str, Any]:
    logical_cpu_count = os.cpu_count()
    available_cpu_cores = None
    if hasattr(os, "sched_getaffinity"):
        try:
            available_cpu_cores = len(os.sched_getaffinity(0))
        except OSError:
            available_cpu_cores = None

    total_memory_bytes = _get_total_memory_bytes()
    effective_parallel_workers = (
        PARALLEL_N_JOBS if PARALLEL_N_JOBS > 0 else logical_cpu_count
    )

    return {
        "compute_device": "cpu",
        "gpu_used": False,
        "cpu_model": _read_linux_cpu_model() or platform.processor() or None,
        "logical_cpu_count": logical_cpu_count,
        "available_cpu_cores": available_cpu_cores,
        "parallel_n_jobs_config": PARALLEL_N_JOBS,
        "effective_parallel_workers": effective_parallel_workers,
        "total_memory_bytes": total_memory_bytes,
        "total_memory_gib": _bytes_to_gib(total_memory_bytes),
        "os_name": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "numpy_version": np.__version__,
        "peak_process_memory_bytes": None,
        "peak_process_memory_gib": None,
    }


def update_peak_process_memory(resource_usage: Dict[str, Any]) -> Dict[str, Any]:
    peak_memory_bytes = _get_peak_process_memory_bytes()
    return {
        **resource_usage,
        "peak_process_memory_bytes": peak_memory_bytes,
        "peak_process_memory_gib": _bytes_to_gib(peak_memory_bytes),
    }


def print_execution_environment(resource_usage: Dict[str, Any]) -> None:
    lines = [
        "[Execution Environment]",
        f"  Compute device: {resource_usage.get('compute_device')}",
        f"  CPU model: {resource_usage.get('cpu_model')}",
        (
            f"  Logical CPU count: {resource_usage.get('logical_cpu_count')}"
            f" (available to process: {resource_usage.get('available_cpu_cores')})"
        ),
        (
            f"  Parallel workers: config={resource_usage.get('parallel_n_jobs_config')}, "
            f"effective={resource_usage.get('effective_parallel_workers')}"
        ),
        (
            f"  Python: {resource_usage.get('python_version')}"
            f" ({resource_usage.get('python_executable')})"
        ),
        f"  NumPy: {resource_usage.get('numpy_version')}",
    ]
    for line in lines:
        LOGGER.info(line)


def get_configurable(config: RunnableConfig) -> dict:
    """Extract configurable dictionary from RunnableConfig."""
    configurable = {}
    if hasattr(config, "configurable"):
        configurable_attr = config.configurable
        if isinstance(configurable_attr, dict):
            configurable = configurable_attr
        elif configurable_attr is not None:
            try:
                configurable = dict(configurable_attr)
            except (TypeError, ValueError):
                configurable = {}
    elif hasattr(config, "get"):
        configurable = config.get("configurable", {})
    else:
        configurable = getattr(config, "configurable", {})
        if not isinstance(configurable, dict):
            try:
                configurable = dict(configurable) if configurable is not None else {}
            except (TypeError, ValueError):
                configurable = {}
    return configurable


def create_initial_state(
    evo: evolution_chain,
    df_dict: Dict[str, Any],
    init_func_str_list: List[str],
    max_params: int,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Create initial state for evolution."""
    configurable = get_configurable(config)
    describe = configurable.get("describe", "")

    initial_params_list = [np.ones(max_params) for _ in init_func_str_list]
    score = init_score(evo, init_func_str_list, df_dict, initial_params_list)

    return {
        "generated_code": init_func_str_list,
        "params_list": initial_params_list,
        "score": score,
        "describe": describe,
        "use_var_desc": configurable.get("use_var_desc", False),
        "use_differential_evolution": configurable.get(
            "use_differential_evolution", False
        ),
        "total_error_count": 0,
    }


def _load_pde_params_for_report(problem_name: str) -> Dict[str, Any]:
    """Read PDE coefficients {alpha, beta, gamma} from the metadata JSON.

    eval_report.compute_ood_nmse only needs alpha/beta/gamma; s/lam are baked
    into its py-pde Robin BC. We still pass s/lam through for completeness.
    """
    import json

    meta_path = Path("data") / "json" / f"{problem_name}.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    p = meta.get("parameters", {})
    td = meta.get("time_domain", {})
    category = str(meta.get("category", "")).lower()
    eq = " ".join((meta.get("equation") or {}).get("python", []))
    equation_kind = "wave" if "wave" in category or "u_tt" in eq else "heat"
    return {
        "alpha": p.get("alpha"),
        "beta": p.get("beta"),
        "gamma": p.get("gamma"),
        "s": p.get("s_left", 1.0),
        "lam": p.get("lambda_left", 1.0),
        "s_left": p.get("s_left", 1.0),
        "s_right": p.get("s_right", p.get("s_left", 1.0)),
        "lambda_left": p.get("lambda_left", 1.0),
        "lambda_right": p.get("lambda_right", p.get("lambda_left", 1.0)),
        "dt": td.get("dt", 1e-4),
        "initial_velocity": p.get("u_t(x,0)", 0.0),
        "equation_kind": equation_kind,
    }


def _compute_final_ood_nmse(
    best_ode_system: Optional[Dict[str, Any]],
    problem_name: str,
    raw_grids: Optional[Dict[str, Any]] = None,
    raw_grids_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
    pde_params_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
):
    """Compute final-report OOD NMSE via py-pde forward solve.

    From the final best system: compile the x0_t forcing code, evaluate it on the
    OOD spatial grid (x1 = 0) with the fitted params to get f_values; take g as
    the first param of x1_t. Forward-solve the OOD horizon and score.

    Returns (nmse_ood, nmse_final_t); either may be None.
    """
    from .utils import make_function_from_code

    if not best_ode_system:
        LOGGER.warning("No best ODE system available; skipping OOD NMSE.")
        return None, None

    codes = best_ode_system.get("codes", {})
    dim_params = best_ode_system.get("dim_params", {})
    dim_names = sorted(codes.keys())
    if not dim_names:
        LOGGER.warning("Best system has no codes; skipping OOD NMSE.")
        return None, None

    # x0_t = forcing (f), x1_t = boundary (g) by sorted convention.
    forcing_col = dim_names[0]
    boundary_col = dim_names[1] if len(dim_names) > 1 else None

    # Load the OOD raw grid (ts, xs, U).
    grids = raw_grids
    if grids is None:
        grid_loader = raw_grids_loader or load_raw_grids
        grids = grid_loader(problem_name)
    raw_ood = grids["ood"]
    _, xs, _ = raw_ood
    xs = np.asarray(xs, dtype=float)

    joint_params = best_ode_system.get("joint_params")

    # Compile the forcing function and evaluate f/h values on the spatial grid.
    f_code = codes.get(forcing_col, "")
    if joint_params:
        f_params = joint_params.get("eta", [])
    else:
        f_params = dim_params.get(forcing_col, [])
    f_params = np.asarray(f_params, dtype=float)
    f_func = make_function_from_code(f_code, forcing_col)
    x1_zeros = np.zeros_like(xs)
    f_values = np.asarray(f_func(xs, x1_zeros, f_params), dtype=float)
    if f_values.shape != xs.shape:
        f_values = np.full_like(xs, float(f_values))

    # g = fitted boundary constant.
    g = 0.0
    if joint_params:
        g = float(joint_params.get("g", 0.0))
    elif boundary_col is not None:
        g_params = np.asarray(dim_params.get(boundary_col, []), dtype=float)
        if g_params.size > 0:
            g = float(g_params.flat[0])

    param_loader = pde_params_loader or _load_pde_params_for_report
    pde_params = param_loader(problem_name)

    if joint_params:
        # In joint_forward, f_values are the identifiable source h(x)=gamma*f(x).
        # Use recovered scalars and gamma=1 so downstream solvers do not multiply
        # by the metadata/oracle gamma.
        pde_params = dict(pde_params)
        pde_params["alpha"] = float(joint_params.get("alpha", pde_params["alpha"]))
        pde_params["beta"] = float(joint_params.get("beta", pde_params["beta"]))
        pde_params["gamma"] = 1.0
        pde_params["lam"] = float(joint_params.get("lam", pde_params.get("lam", 1.0)))
        try:
            try:
                from . import pde_solver
            except ImportError:
                import pde_solver  # type: ignore

            ts, xs_ood, U_ood = raw_ood
            solver = pde_solver._Solver(
                xs_ood,
                float(np.asarray(ts, dtype=float)[1] - np.asarray(ts, dtype=float)[0]),
                len(ts),
                pde_params["alpha"],
                pde_params["beta"],
                1.0,
                pde_params.get("s", 1.0),
                pde_params["lam"],
                float(pde_params.get("dt", 1e-4)),
            )
            pred = solver.solve(np.asarray(U_ood, dtype=float)[0], f_values, g)
            obs = np.asarray(U_ood, dtype=float)
            denom_all = float(np.sum(obs ** 2))
            denom_final = float(np.sum(obs[-1] ** 2))
            nmse_ood = (
                None
                if denom_all == 0.0
                else float(np.sum((pred - obs) ** 2) / denom_all)
            )
            nmse_final_t = (
                None
                if denom_final == 0.0
                else float(np.sum((pred[-1] - obs[-1]) ** 2) / denom_final)
            )
            return nmse_ood, nmse_final_t
        except Exception as exc:
            LOGGER.warning(
                "joint_forward recovered-scalar OOD solve failed; falling back to eval_report: %s",
                exc,
            )

    result = eval_report.compute_ood_nmse(f_values, g, raw_ood, pde_params)
    return result.get("nmse_ood"), result.get("nmse_final_t")


def run_evolution(
    evo: evolution_chain,
    initial_state: Dict[str, Any],
    config: RunnableConfig,
    evolution_num: int,
    logs_dir: Path,
    iteration_json_dir: Path,
    problem_name: str,
    func_names: List[str] = None,
    config_info: Dict[str, Any] = None,
    raw_grids: Dict[str, Any] = None,
    raw_grids_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
    pde_params_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Execute the evolution process with system-based tracking."""
    start_time_dt = datetime.now()
    result_list = [initial_state]

    best_ode_system: Optional[Dict[str, Any]] = None
    best_iteration: int = 0

    best_scores_per_dim: Dict[str, float] = {}
    best_code_per_dim: Dict[str, str] = {}
    best_params_per_dim: Dict[str, List[float]] = {}
    best_iteration_per_dim: Dict[str, int] = {}

    configurable = get_configurable(config)

    progress_is_interactive = sys.stderr.isatty()
    for index in trange(
        1,
        evolution_num + 1,
        desc="Evolution",
        disable=not progress_is_interactive,
        dynamic_ncols=progress_is_interactive,
    ):
        iteration_runtime_metrics = start_runtime_metrics()
        prev_state = result_list[index - 1]

        input_data = {
            "generated_code": prev_state.get("generated_code"),
            "score": prev_state.get("score"),
            "params_list": prev_state.get("params_list"),
            "describe": configurable.get("describe", ""),
            "use_var_desc": configurable.get("use_var_desc", False),
            "use_differential_evolution": configurable.get(
                "use_differential_evolution", False
            ),
            "total_error_count": prev_state.get("total_error_count", 0),
            # best_ode_system = monotonic global best (for comparison / composite).
            # previous_generation_ode_system = the PREVIOUS iteration's batch best,
            # i.e. what the Sampler actually tried last, shown as "[Previous Attempt]".
            # These must be distinct objects so per-generation feedback is real.
            "best_ode_system": best_ode_system,
            "previous_generation_ode_system": prev_state.get("current_ode_system"),
            "hypothesis_guidance": prev_state.get("hypothesis_guidance", ""),
            "hypothesis_feedback": prev_state.get("hypothesis_feedback"),
            "best_iteration_per_dim": prev_state.get("best_iteration_per_dim"),
            "current_iteration": index,
            "total_iterations": evolution_num,
        }

        evo_node = evo.link_nodes()
        result = None
        try:
            result = evo_node.invoke(input_data, config)
        except Exception as e:
            # A deterministically failing node would otherwise spin until the
            # LangGraph recursion limit and abort the whole run. Skip this
            # iteration instead, carrying the last good state forward.
            LOGGER.exception(
                "[Evolution Error] iteration %s failed; skipping to next: %s", index, e
            )
        finally:
            iteration_runtime_metrics = finish_runtime_metrics(
                iteration_runtime_metrics
            )

        if result is None:
            result_list.append(prev_state)
            continue

        result["iteration_runtime_metrics"] = iteration_runtime_metrics
        result_list.append(result)

        candidates_for_best = []
        if result.get("best_ode_system"):
            candidates_for_best.append(result["best_ode_system"])
        if result.get("current_ode_system"):
            candidates_for_best.append(result["current_ode_system"])

        for candidate in candidates_for_best:
            if is_better_than(candidate, best_ode_system):
                best_ode_system = candidate
                best_iteration = index

        LOGGER.info(
            "[iteration %s/%s] wall=%.3fs cpu=%.3fs started_at=%s ended_at=%s",
            index,
            evolution_num,
            iteration_runtime_metrics.get("elapsed_seconds"),
            iteration_runtime_metrics.get("process_cpu_seconds_delta"),
            iteration_runtime_metrics.get("started_at"),
            iteration_runtime_metrics.get("ended_at"),
        )
        save_result(result, index, logs_dir, iteration_json_dir, problem_name)

        update_generated_equations(
            logs_dir=logs_dir,
            iteration=index,
            evaluated_candidates=result.get("evaluated_candidates", []),
            best_ode_system=best_ode_system,
            iteration_runtime_metrics=iteration_runtime_metrics,
            stage_runtime_metrics=result.get("stage_runtime_metrics"),
        )

    final_state = result_list[-1] if result_list else {}
    if best_ode_system:
        for func_name in func_names:
            best_scores_per_dim[func_name] = best_ode_system["dim_scores"].get(
                func_name, float("inf")
            )
            best_code_per_dim[func_name] = best_ode_system["codes"].get(func_name, "")
            best_params_per_dim[func_name] = best_ode_system["dim_params"].get(
                func_name, []
            )

        state_best_iter = final_state.get("best_iteration_per_dim", {})
        if state_best_iter:
            best_iteration_per_dim.update(state_best_iter)
        else:
            for func_name in func_names:
                best_iteration_per_dim[func_name] = best_iteration

    end_time = datetime.now()
    duration = end_time - start_time_dt
    total_seconds = duration.total_seconds()
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    duration_str = f"{hours}h {minutes}m {seconds}s"

    total_error_count = (
        result_list[-1].get("total_error_count", 0) if result_list else 0
    )
    if config_info is not None:
        resource_usage = config_info.get("resource_usage") or {}
        config_info["resource_usage"] = update_peak_process_memory(resource_usage)
    iteration_runtime_metrics_history = [
        entry.get("iteration_runtime_metrics")
        for entry in result_list[1:]
        if entry.get("iteration_runtime_metrics") is not None
    ]
    stage_runtime_metrics_history = [
        entry.get("stage_runtime_metrics")
        for entry in result_list[1:]
        if entry.get("stage_runtime_metrics") is not None
    ]

    # Final-report OOD generalization metric (py-pde forward solve). Recover the
    # forcing f(x) on the spatial grid and the boundary constant g from the final
    # best system, forward-solve the OOD horizon, and score NMSE. Fully guarded:
    # a missing py-pde / grid / any error yields None instead of crashing.
    nmse_ood = None
    nmse_final_t = None
    try:
        nmse_ood, nmse_final_t = _compute_final_ood_nmse(
            best_ode_system=best_ode_system,
            problem_name=problem_name,
            raw_grids=raw_grids,
            raw_grids_loader=raw_grids_loader,
            pde_params_loader=pde_params_loader,
        )
    except Exception as e:
        LOGGER.warning("OOD NMSE computation failed: %s", e)

    save_final_report(
        logs_dir=logs_dir,
        problem_name=problem_name,
        evolution_num=evolution_num,
        duration_str=duration_str,
        total_error_count=total_error_count,
        config_info=config_info,
        best_scores_per_dim=best_scores_per_dim,
        best_iteration_per_dim=best_iteration_per_dim,
        best_code_per_dim=best_code_per_dim,
        best_params_per_dim=best_params_per_dim,
        best_iteration=best_iteration,
        iteration_runtime_metrics_history=iteration_runtime_metrics_history,
        stage_runtime_metrics_history=stage_runtime_metrics_history,
        nmse_ood=nmse_ood,
        nmse_final_t=nmse_final_t,
        joint_params=(best_ode_system or {}).get("joint_params"),
    )

    LOGGER.info("Final report saved to %s", logs_dir)
    return result_list, None


def main(
    problem_name: str,
    max_params: int,
    dim: int,
    evolution_num: int,
    use_var_desc: bool = True,
    use_differential_evolution: bool = True,
    recursion_limit: int = 15,
    timeout: int = 180,
    max_retries: int = 2,
    sampler_model_name: str = "google/gemini-2.5-flash-lite",
    num_equations: int = DEFAULT_NUM_EQUATIONS,
    de_tolerance: float = DE_TOLERANCE,
    bfgs_tolerance: float = BFGS_TOLERANCE,
    eval_mode: str = "residual",
    dataframes_loader: Optional[Callable[..., Any]] = None,
    describe_loader: Optional[Callable[[str], str]] = None,
    raw_grids_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
    pde_params_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
    sampler_node: Optional[Callable[..., Dict[str, Any]]] = None,
    sampler_prompt_builder: Optional[Callable[..., str]] = None,
    validate_terms_fn: Optional[Callable[..., tuple[bool, str]]] = None,
    post_select_best_hook: Optional[Callable[..., Dict[str, Any]]] = None,
    sampler_api_key: Optional[str] = None,
    sampler_image_inputs: Optional[List[str]] = None,
    sampler_feedback_image_mode: str = "none",
) -> None:
    """Main execution function."""
    configure_experiment_logging()
    LOGGER.info("Using device: cpu")
    start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    if sampler_feedback_image_mode not in SAMPLER_FEEDBACK_IMAGE_MODES:
        raise ValueError(
            "sampler_feedback_image_mode must be one of "
            f"{', '.join(SAMPLER_FEEDBACK_IMAGE_MODES)}"
        )
    sampler_image_inputs = normalize_sampler_image_inputs(
        sampler_image_inputs,
        base_dir=Path.cwd(),
    )
    _validate_sampler_feedback_inputs(
        sampler_feedback_image_mode,
        sampler_image_inputs,
    )

    dataframes_loader = dataframes_loader or load_dataframes
    describe_loader = describe_loader or create_describe
    raw_grids_loader = raw_grids_loader or load_raw_grids

    df_train, df_test_id, df_test_ood = dataframes_loader(problem_name, dim)
    df_dict = create_df_dict(df_train, df_test_id, df_test_ood)

    describe = ""
    if use_var_desc:
        try:
            describe = describe_loader(problem_name)
        except ValueError:
            LOGGER.warning("Variable description not found, continuing without it.")

    init_func_str_list = eval(f"init_func_str_{dim}D")

    # Load the raw 2D solution grids. Needed for forward eval mode AND for the
    # final-report OOD NMSE (py-pde forward solve). Guarded so a missing grid
    # file does not crash a residual run.
    raw_grids = None
    try:
        raw_grids = raw_grids_loader(problem_name)
    except Exception as e:
        LOGGER.warning("Could not load raw grids for %s: %s", problem_name, e)

    evolution_kwargs = {
        "df_train": df_train,
        "df_test_id": df_test_id,
        "df_test_ood": df_test_ood,
        "max_params": max_params,
        "dim": dim,
        "num_equations": num_equations,
        "de_tolerance": de_tolerance,
        "bfgs_tolerance": bfgs_tolerance,
        "sampler_model_name": sampler_model_name,
        "eval_mode": eval_mode,
        "raw_grids": raw_grids,
        "problem_name": problem_name,
        "pde_params_loader": pde_params_loader,
        "sampler_node": sampler_node,
        "sampler_prompt_builder": sampler_prompt_builder,
        "validate_terms_fn": validate_terms_fn,
        "post_select_best_hook": post_select_best_hook,
        "sampler_api_key": sampler_api_key,
        "sampler_image_inputs": sampler_image_inputs,
    }
    if _callable_accepts_keyword(evolution_chain, "sampler_feedback_image_mode"):
        evolution_kwargs["sampler_feedback_image_mode"] = sampler_feedback_image_mode
    evo = evolution_chain(**evolution_kwargs)

    config = RunnableConfig(
        recursion_limit=recursion_limit,
        configurable={
            "timeout": timeout,
            "max_retries": max_retries,
            "describe": describe,
            "use_var_desc": use_var_desc,
            "use_differential_evolution": use_differential_evolution,
        },
    )

    logs_dir_name = generate_logs_dir_name(
        use_var_desc,
        use_differential_evolution,
        start_time,
    )

    model_name_safe = sampler_model_name.replace("/", "_")
    problem_logs_dir = Path("logs") / problem_name / model_name_safe
    problem_logs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = problem_logs_dir / logs_dir_name
    logs_dir.mkdir(parents=True, exist_ok=True)
    iteration_json_dir = logs_dir / "iteration_json"
    iteration_json_dir.mkdir(parents=True, exist_ok=True)
    configure_experiment_logging(logs_dir)
    sampler_feedback_dir = logs_dir / "sampler_feedback_images"
    set_sampler_feedback_dir = getattr(evo, "set_sampler_feedback_dir", None)
    if callable(set_sampler_feedback_dir):
        set_sampler_feedback_dir(sampler_feedback_dir)

    print_experiment_config(
        problem_name,
        dim,
        max_params,
        evolution_num,
        recursion_limit,
        timeout,
        max_retries,
        sampler_model_name,
        use_var_desc,
        use_differential_evolution,
        logs_dir,
        start_time,
        de_tolerance=de_tolerance,
        bfgs_tolerance=bfgs_tolerance,
        num_equations=num_equations,
    )
    resource_usage = collect_execution_environment()
    print_execution_environment(resource_usage)

    initial_state = create_initial_state(
        evo, df_dict, init_func_str_list, max_params, config
    )

    config_info = {
        "use_var_desc": use_var_desc,
        "use_differential_evolution": use_differential_evolution,
        "problem_name": problem_name,
        "max_params": max_params,
        "dim": dim,
        "evolution_num": evolution_num,
        "recursion_limit": recursion_limit,
        "timeout": timeout,
        "max_retries": max_retries,
        "sampler_model_name": sampler_model_name,
        "sampler_image_inputs": summarize_sampler_image_inputs(sampler_image_inputs),
        "sampler_feedback_image_mode": sampler_feedback_image_mode,
        "sampler_feedback_dir": str(sampler_feedback_dir),
        "num_equations": num_equations,
        "de_tolerance": de_tolerance,
        "bfgs_tolerance": bfgs_tolerance,
        "eval_mode": eval_mode,
        "run_metadata": {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "process_id": os.getpid(),
            "log_directory": str(logs_dir),
            "iteration_json_directory": str(iteration_json_dir),
            "run_log": str(logs_dir / "run.log"),
        },
        "resource_usage": resource_usage,
    }

    result_list, _ = run_evolution(
        evo,
        initial_state,
        config,
        evolution_num,
        logs_dir,
        iteration_json_dir,
        problem_name,
        evo.get_func_names(),
        config_info=config_info,
        raw_grids=raw_grids,
        raw_grids_loader=raw_grids_loader,
        pde_params_loader=pde_params_loader,
    )

    LOGGER.info("Evolution completed! Total %s results saved.", len(result_list))
    LOGGER.info("Log directory: %s", logs_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PDE symbolic-regression experiment")

    parser.add_argument(
        "--problem_name", type=str, default="ID_01", help="Problem name (default: ID_01)"
    )
    parser.add_argument(
        "--max_params", type=int, default=10, help="Maximum number of parameters (default: 10)"
    )
    parser.add_argument("--dim", type=int, default=2, help="Dimension (default: 2)")
    parser.add_argument(
        "--evolution_num", type=int, default=20, help="Number of evolution iterations (default: 20)"
    )
    parser.add_argument(
        "--use_var_desc",
        type=lambda x: str(x).lower() in ["true", "1", "yes", "y"],
        default=True,
        help="Whether to use variable description (true/false, default: true)",
    )
    parser.add_argument(
        "--use_differential_evolution",
        type=lambda x: str(x).lower() in ["true", "1", "yes", "y"],
        default=True,
        help="Whether to use Differential Evolution (true/false, default: true)",
    )
    parser.add_argument(
        "--recursion_limit", type=int, default=15, help="Recursion limit (default: 15)"
    )
    parser.add_argument(
        "--timeout", type=int, default=180, help="Timeout in seconds (default: 180)"
    )
    parser.add_argument(
        "--max_retries", type=int, default=2, help="Maximum retry count (default: 2)"
    )
    parser.add_argument(
        "--sampler_model_name",
        type=str,
        default="google/gemini-2.5-flash-lite",
        help="Model name for Sampler LLM (default: google/gemini-2.5-flash-lite)",
    )
    parser.add_argument(
        "--num_equations",
        type=int,
        default=DEFAULT_NUM_EQUATIONS,
        help=f"Number of candidate systems to generate (default: {DEFAULT_NUM_EQUATIONS})",
    )
    parser.add_argument(
        "--de_tolerance", type=float, default=DE_TOLERANCE, help="Tolerance for Differential Evolution"
    )
    parser.add_argument(
        "--bfgs_tolerance", type=float, default=BFGS_TOLERANCE, help="Tolerance for BFGS Optimization"
    )
    parser.add_argument(
        "--eval_mode",
        type=str,
        choices=["residual", "forward", "joint_forward"],
        default="residual",
        help=(
            "Candidate evaluation mode: residual (default), forward (PDE solve "
            "with metadata scalars), or joint_forward (fit PDE scalars plus "
            "identifiable source h=gamma*f)."
        ),
    )
    parser.add_argument(
        "--sampler_image",
        "--sampler-image",
        dest="sampler_image",
        action="append",
        default=[],
        help=(
            "Attach an image to each sampler LLM call. May be repeated. "
            "Accepts a local PNG/JPEG/GIF/WebP path, an http(s) image URL, "
            "or a data:image URL. Use a vision-capable model."
        ),
    )
    parser.add_argument(
        "--sampler_feedback_image_mode",
        "--sampler-feedback-image-mode",
        choices=SAMPLER_FEEDBACK_IMAGE_MODES,
        default="none",
        help=(
            "Sampler feedback image mode. 'none' preserves text-only/default "
            "and explicit --sampler_image behavior; 'best_f_plot' opts into "
            "dynamic best-f plot feedback; 'best_f_xt_heatmap' opts into a "
            "candidate-derived train-grid f(t,x0)-style heatmap. Feedback "
            "modes require an explicit observed-u --sampler_image."
        ),
    )

    args = parser.parse_args()

    main(
        use_var_desc=args.use_var_desc,
        use_differential_evolution=args.use_differential_evolution,
        problem_name=args.problem_name,
        max_params=args.max_params,
        dim=args.dim,
        evolution_num=args.evolution_num,
        recursion_limit=args.recursion_limit,
        timeout=args.timeout,
        max_retries=args.max_retries,
        sampler_model_name=args.sampler_model_name,
        num_equations=args.num_equations,
        de_tolerance=args.de_tolerance,
        bfgs_tolerance=args.bfgs_tolerance,
        eval_mode=args.eval_mode,
        sampler_image_inputs=args.sampler_image,
        sampler_feedback_image_mode=args.sampler_feedback_image_mode,
    )
