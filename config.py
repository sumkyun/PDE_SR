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
