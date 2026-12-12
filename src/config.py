"""Shared configuration for the Social Informatics project.

Link Prediction and Network Impact on the SNAP ego-Facebook network.
Every path and every random seed used by the pipeline is defined here so the
whole project can be reproduced with a single command (see run_all.py).
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
LOG_DIR = OUT_DIR / "logs"
REPORT_DIR = PROJECT_ROOT / "report"

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
DATASET_NAME = "ego-Facebook"
DATASET_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
RAW_FILE = RAW_DIR / "facebook_combined.txt"

# ----------------------------------------------------------------------------
# Experimental settings (the proposal leaves these open; each is stated as an
# assumption in the report)
# ----------------------------------------------------------------------------
SEED = 42                    # master seed, used by every stochastic component
LAYOUT_ITERATIONS = 50       # spring layout iterations, part of the layout cache key
HIDDEN_FRACTION = 0.10       # 10% of the edges are hidden as positives
NEGATIVE_FRACTION = 0.10     # an equal number of non-edges are sampled as negatives
PRECISION_AT = 10            # Precision@10, averaged over users with >= 1 hidden edge

P_MAIN = 0.05                # Independent Cascade transmission probability
P_SENSITIVITY = (0.01, 0.05, 0.10)
MC_RUNS = 200                # Monte Carlo runs per (strategy, k, p)
SPLIT_SEEDS = (42, 43, 44, 45, 46)   # five independent 90/10 splits
K_MAX = 20                   # k = 1 .. 20 seeds
K_REPORT = 10                # k used for the reported table

N_REWIRES = 10               # degree-preserving rewired graphs for the null model
IMPACT_FRACTION = 0.01       # share of edges added in the recommender experiment
DIVERSITY_QUOTA = 0.5        # share of the budget the G3 policy spends on bridging edges
SENSITIVITY_BUDGETS = (0.005, 0.01, 0.02)
QUOTA_GRID = (0.0, 0.25, 0.5, 0.75)

# ----------------------------------------------------------------------------
# Course lecture numbering as used in the student's own files
# (one ahead of the proposal's numbering)
# ----------------------------------------------------------------------------
LECTURE_LINK_PREDICTION = 6
LECTURE_GRAPH_THEORY = 8
LECTURE_CENTRALITY = 9
LECTURE_COMMUNITIES = 10


def ensure_dirs():
    """Create every output directory the pipeline writes to."""
    for d in (RAW_DIR, PROC_DIR, FIG_DIR, TAB_DIR, LOG_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
