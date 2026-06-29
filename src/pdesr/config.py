"""
Configuration constants for the PDE symbolic-regression loop.

Scientist-agent settings have been removed; only the Sampler LLM and the
numerical optimizer are configured here.
"""


# ==============================================================================
# Optimization Constants
# ==============================================================================
PENALTY_VALUE = 1e10  # Large penalty for invalid/failed evaluations

MAX_OPTIMIZATION_ITERATIONS = 400
DE_TOLERANCE = 1e-5
BFGS_TOLERANCE = 1e-9

DE_MAXITER = 1000
DE_POPSIZE = 20

DIFFERENTIAL_EVOLUTION_CONFIG = {
    'strategy': 'best1bin',
    'maxiter': DE_MAXITER,
    'popsize': DE_POPSIZE,
    'tol': DE_TOLERANCE,
    'atol': DE_TOLERANCE,
    'mutation': (0.5, 1),
    'recombination': 0.7,
    'disp': False,
    'polish': False,
    'seed': 42,
}

# Parallel Processing Configuration
# PARALLEL_N_JOBS: Workers for candidate evaluation loop (-1 = all cores, 1 = sequential)
PARALLEL_N_JOBS = -1

DE_BOUNDS = (-100.0, 100.0)
MAX_PARAMS = 10

# Default heat-1D bounds for the joint_forward MVP. These are intentionally
# conservative and explicit: the first slice reports identifiability status
# rather than claiming coefficient recovery from a low forward error alone.
HEAT_JOINT_FORWARD_DEFAULT_BOUNDS = {
    "alpha": (1e-6, 0.2),
    "beta": (-1.0, 1.0),
    "lam": (0.05, 5.0),
    "g": (-5.0, 5.0),
    "eta": (-10.0, 10.0),
}

HEAT_JOINT_FORWARD_DEFAULT_INITIAL = {
    "alpha": 0.02,
    "beta": 0.0,
    "lam": 1.0,
}


# ==============================================================================
# LLM Configuration (Sampler only)
# ==============================================================================
# Sampler Model Config
SAMPLER_MAX_TOKENS = 3000
SAMPLER_TEMPERATURE = 0.9

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


# ==============================================================================
# Evolution Configuration
# ==============================================================================
DEFAULT_NUM_EQUATIONS = 3
