#!/usr/bin/env python3
"""Step 1 - Model the network as a graph (proposal Step 1, Lectures 1 and 7).

Outputs
  * outputs/tables/network_stats.csv
  * outputs/tables/adjacency_repr_comparison.csv
  * outputs/figures/fig01_degree_distribution.png
  * the numbers behind the "network vs. platform" paragraph
"""
import os
import sys
import time
import tracemalloc

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils


def main():
    log = utils.Logger("02_graph_model")
    log.banner("STEP 1 - MODEL THE NETWORK AS A GRAPH  (lecture 8)")
    config.ensure_dirs()

    G = utils.load_graph(config.PROC_DIR / "edges_full.csv")
    n, m = G.number_of_nodes(), G.number_of_edges()
    deg = np.array([d for _, d in G.degree()])
    log(f"G = (V, E) built with NetworkX:  |V| = {n:,}   |E| = {m:,}")

    # ------------------------------------------------------------------
    # Adjacency list vs. sparse adjacency matrix
    # ------------------------------------------------------------------
    log("")
    log("1.1  Adjacency list vs. sparse adjacency matrix")
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}

    tracemalloc.start()
    adj_list = {u: list(G.neighbors(u)) for u in G.nodes()}
    peak_list = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    tracemalloc.start()
    rows, cols = [], []
    for u, v in G.edges():
        i, j = idx[u], idx[v]
        rows += [i, j]
        cols += [j, i]
    A = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    peak_mat = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    log(f"     adjacency list : {peak_list/1e6:8.2f} MB   ({sum(len(v) for v in adj_list.values()):,} neighbour entries)")
    log(f"     CSR matrix     : {peak_mat/1e6:8.2f} MB   ({A.nnz:,} non-zeros)")
    log("     What these two numbers count: the peak of tracemalloc during construction, i.e. the")
    log("     bytes allocated for the container plus its contents, excluding the graph object")
    log("     itself (which both representations share) and excluding the interpreter's baseline.")
    log("     They are not sys.getsizeof() sums, which would miss the per-integer and per-pointer")
    log("     overhead that dominates a Python list of lists.")

    # timings: best of five runs each, because a single call is mostly noise
    def bench(fn, reps=5):
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    rng = np.random.default_rng(config.SEED)
    pairs = rng.integers(0, n, size=(50_000, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    member_sample = pairs[:20000]
    cn_sample = pairs[:2000]

    t_list = bench(lambda: sum(len(v) for v in adj_list.values()))
    t_mat = bench(lambda: int(A.sum()))
    t_member_list = bench(lambda: sum(int(nodes[j] in adj_list[nodes[i]])
                                      for i, j in member_sample)) / len(member_sample)
    t_member_mat = bench(lambda: sum(int(A[i, j] != 0) for i, j in member_sample)) / len(member_sample)
    t_cn_list = bench(lambda: [len(set(adj_list[nodes[i]]) & set(adj_list[nodes[j]]))
                               for i, j in cn_sample]) / len(cn_sample)
    t_cn_mat = bench(lambda: [A[i].multiply(A[j]).sum() for i, j in cn_sample]) / len(cn_sample)

    comp = pd.DataFrame([
        {"operation": "memory footprint", "adjacency_list": f"{peak_list/1e6:.2f} MB",
         "sparse_csr_matrix": f"{peak_mat/1e6:.2f} MB",
         "better": "list" if peak_list < peak_mat else "CSR"},
        {"operation": "sum of degrees (1 call)", "adjacency_list": f"{t_list*1e3:.3f} ms",
         "sparse_csr_matrix": f"{t_mat*1e3:.3f} ms",
         "better": "list" if t_list < t_mat else "CSR"},
        {"operation": "neighbour test (per query)", "adjacency_list": f"{t_member_list*1e6:.2f} us",
         "sparse_csr_matrix": f"{t_member_mat*1e6:.2f} us",
         "better": "list" if t_member_list < t_member_mat else "CSR"},
        {"operation": "common neighbours (per pair)", "adjacency_list": f"{t_cn_list*1e6:.2f} us",
         "sparse_csr_matrix": f"{t_cn_mat*1e6:.2f} us",
         "better": "list" if t_cn_list < t_cn_mat else "CSR"},
    ])
    comp["measurement"] = ["single build", "best of 5", "best of 5", "best of 5"]
    log.table(comp)
    utils.save_csv(comp, "adjacency_repr_comparison", log)

    # ------------------------------------------------------------------
    # Network statistics
    # ------------------------------------------------------------------
    log("")
    log("1.2  Network statistics")
    avg_path, diameter, unreachable = utils.path_stats(G)
    triangles = sum(nx.triangles(G).values()) / 3
    clust = nx.average_clustering(G)
    trans = nx.transitivity(G)
    assort = nx.degree_assortativity_coefficient(G)
    p_random = 2 * m / (n * (n - 1))
    giant = len(max(nx.connected_components(G), key=len))

    log("     Adaptation for an undirected network: strong and weak connectivity are notions for")
    log("     directed graphs, so neither is used here. The graph is undirected, so plain connected")
    log(f"     components are reported: there is {len(list(nx.connected_components(G)))} of them,")
    log(f"     holding all {giant:,} nodes.")

    stats = [
        ("nodes |V|", f"{n:,}", "people in the network"),
        ("edges |E|", f"{m:,}", "friendship pairs (undirected)"),
        ("density", f"{2*m/(n*(n-1)):.6f}", "share of possible pairs that are edges"),
        ("average degree <k>", f"{deg.mean():.3f}", "mean friends per person"),
        ("median degree", f"{np.median(deg):.1f}", "half the people have fewer"),
        ("min / max degree", f"{deg.min()} / {deg.max()}",
         f"the biggest hub is node {sorted(G.degree(), key=lambda x: -x[1])[0][0]}, with {deg.max()} friends"),
        ("degree standard deviation", f"{deg.std():.2f}", "spread around the mean"),
        ("average clustering coefficient", f"{clust:.4f}", "mean share of a person's friends who are friends"),
        ("global transitivity", f"{trans:.4f}", "closed triangles / connected triples"),
        ("triangles", f"{int(triangles):,}", "closed friend triangles"),
        ("degree assortativity", f"{assort:.4f}", "tendency of similar-degree nodes to link"),
        ("connected components", f"{len(list(nx.connected_components(G)))}", f"largest holds {giant:,} nodes"),
        ("average shortest path", f"{avg_path:.3f}", "mean hops between reachable pairs"),
        ("diameter", f"{int(diameter)}", "longest shortest path"),
        ("expected clustering of a G(n,p) graph", f"{p_random:.5f}", "same n and m, edges placed at random"),
        ("clustering / random expectation", f"{clust/p_random:.1f}x", "how far the graph is from random mixing"),
    ]
    stats_df = pd.DataFrame(stats, columns=["metric", "value", "note"])
    log.table(stats_df)
    utils.save_csv(stats_df, "network_stats", log)

    # ------------------------------------------------------------------
    # Degree distribution figure
    # ------------------------------------------------------------------
    plt = utils.plt_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    bins = np.logspace(np.log10(deg.min()), np.log10(deg.max()), 28)
    counts, edges_ = np.histogram(deg, bins=bins)
    centres = np.sqrt(edges_[:-1] * edges_[1:])
    keep = counts > 0
    ax.scatter(centres[keep], counts[keep], s=26, color="#1f77b4", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("degree k (log scale)")
    ax.set_ylabel("number of nodes (log scale)")
    ax.set_title("(a) Degree distribution, log-binned")
    # least-squares slope of the tail (k >= 10) as a descriptive exponent
    tail = keep & (centres >= 10)
    if tail.sum() > 2:
        slope, intercept = np.polyfit(np.log10(centres[tail]), np.log10(counts[tail]), 1)
        xs = np.logspace(np.log10(10), np.log10(centres[keep].max()), 20)
        ax.plot(xs, 10 ** (intercept + slope * np.log10(xs)), "--", color="#d62728", lw=1.4,
                label=f"tail fit, slope = {slope:.2f}")
        ax.legend(loc="lower left")

    ax = axes[1]
    srt = np.sort(deg)[::-1]
    ccdf = np.arange(1, len(srt) + 1) / len(srt)
    ax.plot(srt, ccdf, color="#2ca02c", lw=1.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("degree k (log scale)")
    ax.set_ylabel("P(K >= k) (log scale)")
    ax.set_title("(b) Complementary cumulative distribution")
    ax.axvline(deg.mean(), color="grey", ls=":", lw=1.2)
    ax.annotate(f"<k> = {deg.mean():.1f}", xy=(deg.mean(), 0.5), xytext=(deg.mean() * 1.4, 0.55),
                fontsize=9, color="dimgrey")
    fig.suptitle("ego-Facebook: heavy-tailed degree distribution", fontsize=12, fontweight="bold")
    fig.tight_layout()
    utils.save_fig(fig, "fig01_degree_distribution", log)
    plt.close(fig)

    log("")
    log(f"Interpretation: the distribution is heavy-tailed (no formal power-law test is claimed;")
    log(f"the log-binned slope is descriptive) -- most people have")
    log(f"{int(np.median(deg))} friends or fewer while a handful reach {deg.max()},")
    log(f"so the mean degree ({deg.mean():.1f}) is far above the median. The slope of the")
    log(f"log-log tail is {slope:.2f} for k >= 10: a few hubs carry a large share of the edges,")
    log(f"which is why a degree-based seed strategy is worth testing in Step 5.")

    # ------------------------------------------------------------------
    # Numbers behind the "network vs. platform" paragraph
    # ------------------------------------------------------------------
    top1 = np.percentile(deg, 99)
    share_edges_top1 = sum(deg[deg >= top1]) / (2 * m)
    ego_deg = G.degree(sorted(G.nodes())[0])
    log("")
    log("1.3  Numbers behind the network-vs-platform paragraph")
    log(f"     clustering {clust:.3f} vs {p_random:.5f} expected at random  ->  {clust/p_random:.0f}x")
    log(f"     degree assortativity {assort:+.3f} (positive: popular people link to popular people)")
    log(f"     the top 1% of nodes (degree >= {top1:.0f}) touch {share_edges_top1*100:.1f}% of all edge endpoints")
    hub_node, hub_deg = sorted(G.degree(), key=lambda x: -x[1])[0]
    log(f"     the file is a union of 10 ego networks: node 0 is one ego with degree {ego_deg},")
    log(f"     while the biggest hub is node {hub_node} with {hub_deg}. The ten neighbourhoods overlap,")
    log(f"     so 'who is central' partly reflects how the sample was drawn, not only friendship.")
    log(f"     average shortest path {avg_path:.2f} hops, diameter {int(diameter)}: the graph is a small world")

    utils.save_json({
        "n_nodes": int(n), "n_edges": int(m), "density": float(2 * m / (n * (n - 1))),
        "avg_degree": float(deg.mean()), "median_degree": float(np.median(deg)),
        "max_degree": int(deg.max()), "min_degree": int(deg.min()),
        "avg_clustering": float(clust), "transitivity": float(trans),
        "assortativity": float(assort), "triangles": int(triangles),
        "avg_path_length": float(avg_path), "diameter": int(diameter),
        "random_clustering": float(p_random), "clustering_ratio": float(clust / p_random),
        "tail_slope": float(slope), "top1pct_edge_endpoint_share": float(share_edges_top1),
        "ego_degree": int(ego_deg),
        "mem_list_mb": float(peak_list / 1e6), "mem_csr_mb": float(peak_mat / 1e6),
    }, "summary_02_graph_model", log)
    log.save()


if __name__ == "__main__":
    main()
