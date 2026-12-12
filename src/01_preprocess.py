#!/usr/bin/env python3
"""Step 0b - Preprocessing (proposal section 2, "Preprocessing (all teams)").

  1. Remove self-loops and duplicate edges.
  2. Keep the largest (weakly) connected component.
  3. Keep the edge direction -- not applicable: ego-Facebook is undirected.
  4. Hide 10% of the edges as positives, keeping the remaining graph connected.
     Sample an equal number of non-edges as negatives. Fixed random seed.

The hidden edges are chosen only from edges that are *not* part of a spanning
tree of the graph.  Removing non-tree edges can never disconnect the graph, so
the "keep the remaining graph connected" requirement holds by construction
rather than by retrying until it happens.
"""
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import splits
import utils


def main():
    log = utils.Logger("01_preprocess")
    log.banner("STEP 0 - PREPROCESSING")
    config.ensure_dirs()
    rng = np.random.default_rng(config.SEED)

    # -- 1. read and clean -------------------------------------------------
    raw = pd.read_csv(config.RAW_FILE, sep=r"\s+", header=None, names=["u", "v"])
    log(f"Raw edge list rows: {len(raw):,}")

    self_loops = int((raw["u"] == raw["v"]).sum())
    # explicit removal, not just counting: a self-loop would inflate the degree of
    # its node and create a one-node triangle in every triangle count
    cleaned = [(int(a), int(b)) for a, b in raw.itertuples(index=False) if int(a) != int(b)]
    canon = [tuple(sorted(t)) for t in cleaned]
    counts = Counter(canon)
    duplicates = sum(c - 1 for c in counts.values() if c > 1)
    edges = sorted(counts)

    assert all(a != b for a, b in edges), "self-loops survived the filter"
    assert len(set(edges)) == len(edges), "duplicate edges survived the filter"
    assert sum(counts.values()) == len(cleaned)

    log(f"Self-loops removed:          {self_loops}  (explicitly filtered, then asserted)")
    log(f"Duplicate edges removed:     {duplicates}")
    log(f"Unique undirected edges:     {len(edges):,}")

    G = nx.Graph()
    G.add_edges_from(edges)
    log(f"Graph after cleaning:        n = {G.number_of_nodes():,}  m = {G.number_of_edges():,}")

    # -- 2. largest connected component ------------------------------------
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    log(f"Connected components:        {len(comps)}  (sizes: {[len(c) for c in comps][:5]})")
    if len(comps) > 1:
        G = G.subgraph(comps[0]).copy()
        log(f"Kept largest component:      n = {G.number_of_nodes():,}  m = {G.number_of_edges():,}")
    else:
        log("The graph is already connected: nothing to drop in step 2.")
    log("Edge direction: none to keep, ego-Facebook is undirected.")

    # -- 3. hide 10% of the edges, keeping the graph connected -------------
    m = G.number_of_edges()
    log("")
    log("The split itself lives in src/splits.py so that every step uses one rule. Five")
    log("independent splits are built here (seeds 42-46) and written to data/processed/;")
    log("seed 42 is the canonical one that the rest of the pipeline reads.")
    splits_dir = config.PROC_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    built = {}
    for seed in config.SPLIT_SEEDS:
        G_train_s, hidden_s, negatives_s, info = splits.build_split(G, seed, config.HIDDEN_FRACTION)
        built[seed] = (G_train_s, hidden_s, negatives_s, info)
        pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in G_train_s.edges()),
                     columns=["u", "v"]).to_csv(splits_dir / f"train_{seed}.csv", index=False)
        pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in hidden_s),
                     columns=["u", "v"]).to_csv(splits_dir / f"hidden_{seed}.csv", index=False)
        pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in negatives_s),
                     columns=["u", "v"]).to_csv(splits_dir / f"negatives_{seed}.csv", index=False)
    log(f"     wrote {len(config.SPLIT_SEEDS)} splits to {splits_dir.relative_to(config.PROJECT_ROOT)}")

    G_train, hidden, negatives, info = built[config.SEED]
    n_hide = info["n_hide"]
    log("")
    log(f"Spanning tree edges (never hidden): {info['spanning_tree_edges']:,}")
    log(f"Removable (non-tree) edges:         {info['n_candidates']:,}")
    log(f"Target number of hidden edges:      {n_hide:,}  (10% of {m:,})")
    log(f"Training graph:  n = {G_train.number_of_nodes():,}  m = {G_train.number_of_edges():,}"
        f"   connected = {nx.is_connected(G_train)}")
    log(f"Hidden positives: {len(hidden):,}")
    log(f"Sampled negatives: {len(negatives):,} non-edges (1 positive : 1 negative)")
    log("Sampling bias, stated rather than hidden: protecting the spanning tree removes the")
    log("edges that are structurally load-bearing, and bridge-like ties are exactly the ones")
    log("link prediction finds hardest, so the hidden set under-represents them and is easier")
    log("than an unbiased hold-out would be. The correct reading is a potentially OPTIMISTIC bias,")
    log("not a pessimistic one; the protected edges also make the training graph more informative,")
    log("which pulls the other way, so the size of the effect is unknown. Reported as a bias in an")
    log("unresolved direction.")

    # -- 4b. assertions on the split ---------------------------------------
    full_set = {frozenset(e) for e in G.edges()}
    train_set = {frozenset(e) for e in G_train.edges()}
    hidden_set = {frozenset(e) for e in hidden}
    assert not (train_set & hidden_set), "a hidden edge is still in the training graph"
    assert (train_set | hidden_set) == full_set, "train + hidden must reconstruct the network"
    assert len(negatives & full_set) == 0, "a sampled negative is actually an edge"
    assert len(hidden_set) == len(negatives), "positives and negatives must be balanced"
    assert len(hidden_set) == n_hide
    assert nx.number_of_selfloops(G_train) == 0
    log("")
    log("Assertions passed: train and hidden are disjoint, their union is the full cleaned")
    log("network, no negative is an edge, positives and negatives are equal in number, and")
    log("the training graph has no self-loops.")

    # -- 5. persist --------------------------------------------------------
    full_df = pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in G.edges()),
                           columns=["u", "v"])
    train_df = pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in G_train.edges()),
                            columns=["u", "v"])
    pos_df = pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in hidden), columns=["u", "v"])
    neg_df = pd.DataFrame(sorted((min(u, v), max(u, v)) for u, v in negatives), columns=["u", "v"])

    utils.save_csv(full_df, "edges_full", log, folder=config.PROC_DIR)
    utils.save_csv(train_df, "train_edges", log, folder=config.PROC_DIR)
    utils.save_csv(pos_df, "hidden_positives", log, folder=config.PROC_DIR)
    utils.save_csv(neg_df, "negatives", log, folder=config.PROC_DIR)
    utils.save_csv(pd.DataFrame({"node": sorted(G.nodes())}), "nodes", log, folder=config.PROC_DIR)

    import hashlib
    sha = hashlib.sha256(config.RAW_FILE.read_bytes()).hexdigest()
    log("")
    log(f"Dataset: {config.DATASET_NAME}  <{config.DATASET_URL}>")
    log(f"SHA-256 of data/raw/facebook_combined.txt: {sha}")

    summary = {
        "dataset": config.DATASET_NAME,
        "dataset_url": config.DATASET_URL,
        "sha256": sha,
        "split_seeds": list(config.SPLIT_SEEDS),
        "raw_rows": int(len(raw)),
        "self_loops_removed": self_loops,
        "duplicate_edges_removed": int(duplicates),
        "n_nodes": int(G.number_of_nodes()),
        "n_edges": int(m),
        "n_components_after_cleaning": int(len(comps)),
        "n_candidates": int(info["n_candidates"]),
        "spanning_tree_edges": int(info["spanning_tree_edges"]),
        "hidden_positives": int(n_hide),
        "train_edges": int(G_train.number_of_edges()),
        "negatives": int(len(negatives)),
        "hidden_fraction": float(n_hide / m),
        "train_connected": bool(nx.is_connected(G_train)),
        "seed": config.SEED,
    }
    utils.save_json(summary, "summary_01_preprocess", log)

    log("")
    log("Preprocessing summary")
    log.table(pd.DataFrame(list(summary.items()), columns=["item", "value"]))
    log.save()


if __name__ == "__main__":
    main()
