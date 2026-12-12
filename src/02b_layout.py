#!/usr/bin/env python3
"""Compute and cache the spring layout used by every network drawing.

Split out of step 2 so that a segmented run can produce it separately: the
layout costs about half a minute and step 2 already contains the most expensive
computation in the pipeline (exact betweenness). The cache is keyed by a checksum
of the edge list, the seed and the iteration count, so a stale layout can never be
reused silently.
"""
import hashlib
import os
import sys

import networkx as nx
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils


def edge_checksum(G):
    return hashlib.sha256(
        "|".join(f"{min(u, v)}-{max(u, v)}" for u, v in sorted(G.edges())).encode()).hexdigest()


def main():
    log = utils.Logger("02b_layout")
    log.banner("CACHING THE SPRING LAYOUT")
    config.ensure_dirs()
    G = utils.load_graph(config.PROC_DIR / "edges_full.csv")
    checksum = edge_checksum(G)
    csv_path = config.PROC_DIR / "layout_spring.csv"
    meta_path = config.PROC_DIR / "layout_spring.json"

    if csv_path.exists() and meta_path.exists():
        meta = utils.load_json_path(meta_path)
        if (meta.get("graph_sha256") == checksum and meta.get("seed") == config.SEED
                and meta.get("iterations") == config.LAYOUT_ITERATIONS):
            log(f"cache is valid for graph checksum {checksum[:16]} (seed {config.SEED}, "
                f"{config.LAYOUT_ITERATIONS} iterations)")
            log.save()
            return

    with utils.timer("spring_layout", log):
        pos = nx.spring_layout(G, seed=config.SEED, iterations=config.LAYOUT_ITERATIONS)
    pd.DataFrame([{"node": k, "x": v[0], "y": v[1]} for k, v in pos.items()]).to_csv(
        csv_path, index=False)
    utils.save_json_path({"graph_sha256": checksum, "seed": config.SEED,
                          "iterations": config.LAYOUT_ITERATIONS}, meta_path)
    log(f"wrote {csv_path.relative_to(config.PROJECT_ROOT)} for checksum {checksum[:16]}")
    log.save()


if __name__ == "__main__":
    main()
