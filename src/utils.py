"""Small helpers shared by every step of the pipeline.

Kept deliberately dependency-light: numpy / pandas / networkx / scipy only.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


# ----------------------------------------------------------------------------
# Logging: print to the terminal *and* keep a copy for the report screenshots
# ----------------------------------------------------------------------------
class Logger:
    """Prints to stdout and saves the same text to outputs/logs/<name>.log.

    The saved log is what the report renders as the "screenshot" of each step,
    so it is the real console output of the real run, not a retyped summary.
    """

    def __init__(self, name):
        config.ensure_dirs()
        self.name = name
        self.path = config.LOG_DIR / f"{name}.log"
        self.lines = []

    def __call__(self, *parts):
        msg = " ".join(str(p) for p in parts)
        print(msg)
        self.lines.append(msg)

    def banner(self, title, char="="):
        width = 78
        self(char * width)
        self(title)
        self(char * width)

    def table(self, df, index=False, float_format="%.4f"):
        fmt = (lambda v: float_format % v) if isinstance(float_format, str) else float_format
        self(df.to_string(index=index, float_format=fmt))

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.path


def timer(label, log=None):
    """Context manager that reports how long a block took."""

    class _T:
        def __enter__(self):
            self.t0 = time.perf_counter()
            return self

        def __exit__(self, *exc):
            self.dt = time.perf_counter() - self.t0
            if log is not None:
                log(f"    [{label} took {self.dt:.1f} s]")
            return False

    return _T()


# ----------------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------------
def save_csv(df, name, log=None, folder=None):
    config.ensure_dirs()
    path = (folder or config.TAB_DIR) / f"{name}.csv"
    df.to_csv(path, index=False)
    if log is not None:
        log(f"    -> wrote {path.relative_to(config.PROJECT_ROOT)}  ({len(df)} rows)")
    return path


def save_json(obj, name, log=None):
    config.ensure_dirs()
    path = config.TAB_DIR / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    if log is not None:
        log(f"    -> wrote {path.relative_to(config.PROJECT_ROOT)}")
    return path


def save_json_path(obj, path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def load_json_path(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_json(name):
    return json.loads((config.TAB_DIR / f"{name}.json").read_text(encoding="utf-8"))


def load_csv(name):
    return pd.read_csv(config.TAB_DIR / f"{name}.csv")


def save_fig(fig, name, log=None):
    config.ensure_dirs()
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    if log is not None:
        log(f"    -> wrote {path.relative_to(config.PROJECT_ROOT)}")
    return path


# ----------------------------------------------------------------------------
# Graph loading / representation
# ----------------------------------------------------------------------------
def load_graph(path):
    """Load an undirected graph from a two-column CSV (u,v)."""
    import networkx as nx

    df = pd.read_csv(path)
    G = nx.Graph()
    G.add_nodes_from(sorted(set(df["u"]).union(df["v"])))
    G.add_edges_from(zip(df["u"], df["v"]))
    return G


def edge_index(G):
    """Return (node_list, index_of_node, edges as an (m,2) int array)."""
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    edges = np.array([(idx[u], idx[v]) for u, v in G.edges()], dtype=np.int32)
    if edges.size:
        edges = np.sort(edges, axis=1)
    return nodes, idx, edges


def csr_adjacency(G):
    """Symmetric CSR adjacency matrix of G, plus the node ordering."""
    from scipy.sparse import csr_matrix

    nodes, idx, edges = edge_index(G)
    n = len(nodes)
    if len(edges) == 0:
        return csr_matrix((n, n)), nodes
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    # int32, not int8: products and sums of this matrix are counts of common
    # neighbours, and a node here can have up to 1,045 neighbours, so an int8
    # accumulator overflows past 127 and silently corrupts every count.
    data = np.ones(len(rows), dtype=np.int32)
    return csr_matrix((data, (rows, cols)), shape=(n, n)), nodes


def path_stats(G):
    """Exact average shortest-path length and diameter using a C implementation.

    Returns (avg_path_length, diameter, n_pairs_unreachable).
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    A, _ = csr_adjacency(G)
    D = shortest_path(csr_matrix(A), unweighted=True, directed=False)
    finite = np.isfinite(D)
    np.fill_diagonal(finite, False)          # excludes the diagonal from the path lengths
    vals = D[finite]
    unreachable_mask = ~np.isfinite(D)       # the diagonal is inf here, so it must be cleared
    np.fill_diagonal(unreachable_mask, False)
    unreachable = int(unreachable_mask.sum() // 2)
    avg = float(vals.mean()) if vals.size else float("nan")
    diameter = float(vals.max()) if vals.size else float("nan")
    return avg, diameter, unreachable


# ----------------------------------------------------------------------------
# Plot styling
# ----------------------------------------------------------------------------
# Project palette. Predictive measurements are drawn in the navy/blue family and
# structural measurements in the teal/amber family, so a reader can tell which
# experiment a chart belongs to before reading its title.
NAVY = "#102B46"
BLUE = "#356B9C"
TEAL = "#21867A"
AMBER = "#C2803A"
SLATE = "#6C7B8B"
MIST = "#DCE3EA"
GREEN = "#4C8C4A"

PALETTE = [NAVY, BLUE, TEAL, AMBER, SLATE, "#6B5B95", "#8FA8C8", "#B7791F"]

METHOD_COLORS = {"adamic_adar": NAVY, "common_neighbors": BLUE, "jaccard": TEAL,
                 "degree_product": SLATE, "random": "#B9C2CC"}
METHOD_LABEL = {"adamic_adar": "Adamic-Adar", "common_neighbors": "Common Neighbors",
                "jaccard": "Jaccard", "degree_product": "degree product",
                "random": "random"}
SCENARIO_COLORS = {"G0": NAVY, "G1": BLUE, "G2": AMBER, "G3": TEAL, "uniform": "#6B5B95"}
SCENARIO_LABEL = {"G0": "G0 original", "G1": "G1 standard recommender",
                  "G2": "G2 random two-hop candidate", "G3": "G3 diversity quota",
                  "uniform": "uniform random control"}
STRATEGY_COLORS = {"top_degree": NAVY, "top_betweenness": BLUE,
                   "community_proportional": TEAL, "random": AMBER}

# 14 communities: a single-hue family extended with teal, green and amber
CATEGORICAL = ["#102B46", "#1D4370", "#356B9C", "#4A86B8", "#6FA3CC",
               "#8FA8C8", "#21867A", "#2FA391", "#57BFAE", "#4C8C4A",
               "#7BA86B", "#C2803A", "#D9A15C", "#6B5B95"]


def plt_style():
    """Return pyplot with the project style applied. Every figure calls this."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 9.5,
        "axes.labelcolor": "#1F2A36",
        "axes.edgecolor": "#9AA7B4",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": "#E3E9EF",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#33414F",
        "ytick.color": "#33414F",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.7,
    })
    return plt
