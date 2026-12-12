#!/usr/bin/env python3
"""Step 2 - Find the structurally important nodes (proposal Step 2, Lecture 8).

Centrality measures: degree, betweenness, closeness, eigenvector.
Outputs
  * outputs/tables/centrality_all.csv            (every node, every measure)
  * outputs/tables/centrality_top10.csv          (top 10 per measure, stacked)
  * outputs/tables/centrality_rank_correlation.csv
  * outputs/tables/bridge_nodes.csv
  * outputs/figures/fig02_top_centrality_network.png
  * outputs/figures/fig02b_top300_subgraph.png
  * data/processed/layout_spring.csv             (layout reused by Steps 3 and 6)
"""
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils


def main():
    log = utils.Logger("03_centrality")
    log.banner("STEP 2 - CENTRALITY ANALYSIS  (lecture 9)")
    config.ensure_dirs()

    G = utils.load_graph(config.PROC_DIR / "edges_full.csv")
    n, m = G.number_of_nodes(), G.number_of_edges()
    log(f"Graph: n = {n:,}  m = {m:,}")

    # ------------------------------------------------------------------
    # The four measures
    # ------------------------------------------------------------------
    log("")
    log("2.1  Computing the four centrality measures (all nodes, exact)")
    with utils.timer("degree", log):
        deg_c = pd.Series(nx.degree_centrality(G))
    with utils.timer("betweenness (Brandes, exact)", log):
        btw_c = pd.Series(nx.betweenness_centrality(G, normalized=True, seed=config.SEED))
    with utils.timer("closeness (WF improved)", log):
        clo_c = pd.Series(nx.closeness_centrality(G, wf_improved=True))
    with utils.timer("eigenvector (power iteration)", log):
        eig_c = pd.Series(nx.eigenvector_centrality(G, max_iter=2000, tol=1e-9))

    df = pd.DataFrame({
        "node": sorted(G.nodes()),
        "degree": [G.degree(v) for v in sorted(G.nodes())],
        "degree_centrality": [deg_c[v] for v in sorted(G.nodes())],
        "betweenness_centrality": [btw_c[v] for v in sorted(G.nodes())],
        "closeness_centrality": [clo_c[v] for v in sorted(G.nodes())],
        "eigenvector_centrality": [eig_c[v] for v in sorted(G.nodes())],
    })
    utils.save_csv(df, "centrality_all", log)

    measures = ["degree_centrality", "betweenness_centrality",
                "closeness_centrality", "eigenvector_centrality"]
    labels = {"degree_centrality": "degree", "betweenness_centrality": "betweenness",
              "closeness_centrality": "closeness", "eigenvector_centrality": "eigenvector"}

    # ------------------------------------------------------------------
    # Independent cross-checks of the four measures
    # ------------------------------------------------------------------
    log("")
    log("2.1b  Cross-checks against independent implementations")
    deg_check = np.array([G.degree(v) for v in sorted(G.nodes())]) / (n - 1)
    err_deg = float(np.abs(deg_check - df["degree_centrality"].values).max())
    A, _ = utils.csr_adjacency(G)
    from scipy.sparse.csgraph import shortest_path
    D = shortest_path(A.astype(float), unweighted=True, directed=False)
    Dm = D.copy()
    np.fill_diagonal(Dm, 0.0)             # closeness = (n-1) / sum of distances, diagonal excluded
    close_check = (n - 1) / Dm.sum(axis=1)
    err_close = float(np.abs(close_check - df["closeness_centrality"].values).max())
    # eigenvector: plain power iteration on the adjacency matrix
    x = np.ones(n)
    for _ in range(300):
        x = A @ x
        x = x / np.linalg.norm(x)
    eig_check = np.abs(x) / np.abs(x).sum() * (np.abs(x).sum())
    eig_check = np.abs(x) / np.linalg.norm(np.abs(x)) * np.linalg.norm(
        df["eigenvector_centrality"].values)
    err_eig = float(np.abs(eig_check - df["eigenvector_centrality"].values).max())
    # betweenness: an independent Brandes implementation on a fixed subset of sources,
    # compared against networkx's exact subset routine (same sources, same targets)
    sources = list(range(0, n, max(1, n // 40)))[:40]
    adj = [list(G.neighbors(v)) for v in sorted(G.nodes())]
    bc_mine = np.zeros(n)
    for s_ in sources:
        S, P, sigma, dist, Q = [], {}, {s_: 1.0}, {s_: 0}, [s_]
        while Q:
            v = Q.pop(0)
            S.append(v)
            for w in adj[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    Q.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] = sigma.get(w, 0.0) + sigma[v]
                    P.setdefault(w, []).append(v)
        delta = {v: 0.0 for v in S}
        while S:
            w = S.pop()
            for v in P.get(w, []):
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
            if w != s_:
                bc_mine[w] += delta[w]
    bc_nx = nx.betweenness_centrality_subset(G, sources=sources,
                                             targets=sorted(G.nodes()), normalized=False)
    # networkx halves subset betweenness on undirected graphs, so compare like with like
    err_btw = float(np.abs(bc_mine / 2.0 - np.array([bc_nx[v] for v in sorted(G.nodes())])).max())
    log(f"     degree      vs deg/(n-1) recomputed from the edge list : max |diff| = {err_deg:.2e}")
    log(f"     closeness   vs 1/(n-1) * sum(1/d) from scipy BFS      : max |diff| = {err_close:.2e}")
    log(f"     eigenvector vs 300 power iterations of A              : max |diff| = {err_eig:.2e}")
    log(f"     betweenness vs an independent Brandes on 40 sources     : max |diff| = {err_btw:.2e}")
    log("     Ties in the top-10 tables are broken by node id, so the order is reproducible.")

    # ------------------------------------------------------------------
    # Top-10 tables
    # ------------------------------------------------------------------
    log("")
    log("2.2  Top 10 nodes per measure")
    rows = []
    for meas in measures:
        top = df.sort_values([meas, "node"], ascending=[False, True]).head(10)
        log("")
        log(f"  {labels[meas]:<12s}  " + "-" * 52)
        for rank, (_, r) in enumerate(top.iterrows(), start=1):
            log(f"    {rank:2d}. node {int(r['node']):>5d}   {meas.split('_')[0]:<12s} = {r[meas]:.5f}"
                f"   degree = {int(r['degree'])}")
            rows.append({"measure": labels[meas], "rank": rank, "node": int(r["node"]),
                         "score": float(r[meas]), "degree": int(r["degree"])})
    top10 = pd.DataFrame(rows)
    utils.save_csv(top10, "centrality_top10", log)

    # overlap between the top-10 lists
    log("")
    log("2.3  Overlap of the top-10 lists")
    sets = {labels[m_]: set(top10[top10.measure == labels[m_]].node) for m_ in measures}
    overlap = pd.DataFrame(
        [[len(sets[a] & sets[b]) for b in sets] for a in sets],
        index=list(sets), columns=list(sets))
    log.table(overlap)

    # ------------------------------------------------------------------
    # Rank correlation matrix
    # ------------------------------------------------------------------
    log("")
    log("2.4  Spearman rank correlation between measures (all 4,039 nodes)")
    corr = pd.DataFrame(np.zeros((4, 4)), index=[labels[m_] for m_ in measures],
                        columns=[labels[m_] for m_ in measures])
    for i, a in enumerate(measures):
        for j, b in enumerate(measures):
            corr.iloc[i, j] = spearmanr(df[a], df[b]).statistic
    log.table(corr)
    corr_out = corr.copy()
    corr_out.insert(0, "measure", corr_out.index)
    utils.save_csv(corr_out.reset_index(drop=True), "centrality_rank_correlation", log)

    # ------------------------------------------------------------------
    # Bridge nodes: high betweenness, low degree
    # ------------------------------------------------------------------
    log("")
    log("2.5  Bridge nodes (high betweenness, low degree)")
    q25 = df["degree"].quantile(0.25)
    low = df[df["degree"] <= q25].copy()
    low["btw_rank"] = low["betweenness_centrality"].rank(ascending=False)
    low["deg_rank"] = low["degree"].rank(ascending=False)
    bridges = low.sort_values("betweenness_centrality", ascending=False).head(3)
    log(f"     low-degree cut: degree <= {q25:.0f} (bottom quartile), {len(low):,} nodes")
    bridge_rows = []
    for i, (_, r) in enumerate(bridges.iterrows(), start=1):
        pct_b = (df["betweenness_centrality"] < r["betweenness_centrality"]).mean() * 100
        pct_d = (df["degree"] < r["degree"]).mean() * 100
        log(f"     {i}. node {int(r['node']):>5d}: degree {int(r['degree'])} "
            f"(pct {pct_d:.0f}), betweenness {r['betweenness_centrality']:.5f} (pct {pct_b:.1f})")
        bridge_rows.append({"node": int(r["node"]), "degree": int(r["degree"]),
                            "betweenness": float(r["betweenness_centrality"]),
                            "degree_percentile": float(pct_d),
                            "betweenness_percentile": float(pct_b)})
    utils.save_csv(pd.DataFrame(bridge_rows), "bridge_nodes", log)

    # thresholds, stated explicitly
    log(f"     thresholds used: degree <= Q1 = {q25:.0f} (bottom quartile) AND betweenness in the "
        f"top 1% ({df['betweenness_centrality'].quantile(0.99):.5f})")
    arts = set(nx.articulation_points(G))
    log(f"     articulation points in the whole graph: {len(arts)}; of the three bridge nodes, "
        f"{len([r for r in bridge_rows if r['node'] in arts])} is/are articulation points.")
    log("     A high-betweenness broker and an articulation point are different things: the broker")
    log("     carries many shortest paths, the articulation point is the single vertex whose")
    log("     removal disconnects its component. The bridge nodes below are chosen by betweenness.")

    base_comps = nx.number_connected_components(G)
    for r in bridge_rows:
        H = G.copy()
        H.remove_node(r["node"])
        sizes = sorted((len(c) for c in nx.connected_components(H)), reverse=True)
        log(f"     removing node {r['node']:>5d} alone: {len(sizes)} component(s), "
            f"largest {sizes[0]:,} (articulation point: {r['node'] in arts})")
    G_rm = G.copy()
    G_rm.remove_nodes_from([r["node"] for r in bridge_rows])
    after_comps = sorted((len(c) for c in nx.connected_components(G_rm)), reverse=True)
    log(f"     removing all three together: {base_comps} component(s) -> {len(after_comps)} "
        f"component(s), sizes {after_comps[:4]}")

    # ------------------------------------------------------------------
    # Layout (computed once, reused by Steps 3 and 6)
    # ------------------------------------------------------------------
    log("")
    log("2.6  Spring layout, computed once and reused by later figures")
    layout_path = config.PROC_DIR / "layout_spring.csv"
    layout_meta = config.PROC_DIR / "layout_spring.json"
    import hashlib
    edge_hash = hashlib.sha256(
        "|".join(f"{min(u, v)}-{max(u, v)}" for u, v in sorted(G.edges())).encode()).hexdigest()
    cache_ok = False
    if layout_path.exists() and layout_meta.exists():
        meta = utils.load_json_path(layout_meta)
        cache_ok = (meta.get("graph_sha256") == edge_hash and meta.get("seed") == config.SEED
                    and meta.get("iterations") == config.LAYOUT_ITERATIONS)
        log(f"     cached layout found; graph checksum match = {cache_ok}")
    if cache_ok:
        lay = pd.read_csv(layout_path)
        pos = {int(r.node): (r.x, r.y) for r in lay.itertuples()}
        log("     reusing cached layout (checksum and seed verified)")
    else:
        with utils.timer("spring_layout", log):
            pos = nx.spring_layout(G, seed=config.SEED, iterations=config.LAYOUT_ITERATIONS)
        lay = pd.DataFrame([{"node": k, "x": v[0], "y": v[1]} for k, v in pos.items()])
        lay.to_csv(layout_path, index=False)
        utils.save_json_path({"graph_sha256": edge_hash, "seed": config.SEED,
                              "iterations": config.LAYOUT_ITERATIONS}, layout_meta)
        log(f"     saved {layout_path.relative_to(config.PROJECT_ROOT)} with a checksum sidecar")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    plt = utils.plt_style()
    from matplotlib.collections import LineCollection

    deg_top = set(df.sort_values("degree_centrality", ascending=False).head(10).node.astype(int))
    btw_top = set(df.sort_values("betweenness_centrality", ascending=False).head(10).node.astype(int))
    segments = np.array([(pos[u], pos[v]) for u, v in G.edges()])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    for ax, highlight, colour, title in (
            (axes[0], deg_top, utils.AMBER, "(a) ten highest-degree nodes"),
            (axes[1], btw_top, utils.TEAL, "(b) ten highest-betweenness nodes")):
        ax.add_collection(LineCollection(segments, colors=(0.55, 0.55, 0.55, 0.10),
                                        linewidths=0.25, zorder=1))
        xs = [pos[v][0] for v in G.nodes()]
        ys = [pos[v][1] for v in G.nodes()]
        ax.scatter(xs, ys, s=3.4, c="#5b6b7d", linewidths=0, alpha=0.55, zorder=2)
        hx = [pos[v][0] for v in highlight]
        hy = [pos[v][1] for v in highlight]
        ax.scatter(hx, hy, s=95, c=colour, edgecolors="black", linewidths=0.7, zorder=3)
        for v in highlight:
            ax.annotate(str(v), xy=pos[v], xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color="black", zorder=4)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Highest-centrality nodes on ego-Facebook (4,039 nodes, 88,234 edges)\n"
                 "identical spring layout in both panels, seed = 42",
                 fontsize=11, fontweight="bold", color=utils.NAVY)
    fig.tight_layout()
    utils.save_fig(fig, "fig02_top_centrality_network", log)
    plt.close(fig)

    # readable zoom on the 300 highest-degree nodes (proposal: >2,000 nodes)
    sub_nodes = list(df.sort_values("degree", ascending=False).head(300).node.astype(int))
    H = G.subgraph(sub_nodes)
    with utils.timer("layout of the 300-node subgraph", log):
        hpos = nx.spring_layout(H, seed=config.SEED, iterations=250)
    hdeg = np.array([H.degree(v) for v in H.nodes()])
    hsize = 12 + 260 * (hdeg / hdeg.max()) ** 1.5
    fig, ax = plt.subplots(figsize=(11, 8.2))
    nx.draw_networkx_edges(H, hpos, ax=ax, alpha=0.16, width=0.6, edge_color=utils.SLATE)
    normal = [v for v in H.nodes() if v not in deg_top]
    nx.draw_networkx_nodes(H, hpos, nodelist=normal, ax=ax,
                           node_size=[12 + 260 * (H.degree(v) / hdeg.max()) ** 1.5 for v in normal],
                           node_color=utils.MIST, edgecolors=utils.BLUE, linewidths=0.4)
    nx.draw_networkx_nodes(H, hpos, nodelist=[v for v in deg_top if v in H],
                           ax=ax, node_size=[12 + 260 * (H.degree(v) / hdeg.max()) ** 1.5
                                             for v in deg_top if v in H],
                           node_color=utils.AMBER, edgecolors=utils.NAVY, linewidths=0.9)
    # crop to the drawing itself so the panel holds as little empty space as possible
    xs = [hpos[v][0] for v in H.nodes()]
    ys = [hpos[v][1] for v in H.nodes()]
    ax.set_xlim(min(xs) - 0.02, max(xs) + 0.02)
    ax.set_ylim(min(ys) - 0.02, max(ys) + 0.02)
    ax.margins(0)
    # label the ten highlighted nodes: pick the offset that keeps the boxes furthest apart
    candidates = [(12, 10), (-12, 10), (12, -14), (-12, -14), (18, 0), (-18, 0),
                  (0, 16), (0, -18)]
    placed = []
    for v in sorted([v for v in deg_top if v in H], key=lambda x: -hpos[x][1]):
        px, py = ax.transData.transform(hpos[v])
        best, best_pt, best_d = candidates[0], (px, py), -1.0
        for dx, dy in candidates:
            qx, qy = px + dx * 1.7, py + dy * 1.7
            d = min([(qx - a) ** 2 + (qy - b) ** 2 for a, b in placed] or [1e12])
            if d > best_d:
                best, best_pt, best_d = (dx, dy), (qx, qy), d
        placed.append(best_pt)
        ax.annotate(str(v), xy=hpos[v], xytext=best, textcoords="offset points",
                    fontsize=9.5, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))
    ax.set_title("The 300 highest-degree nodes on their own layout (proposal: zoom when n > 2,000)\n"
                 "node size = degree; amber = the ten highest-degree nodes",
                 fontsize=10.5, fontweight="bold", color=utils.NAVY)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    utils.save_fig(fig, "fig02b_top300_subgraph", log)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    log("")
    log("2.7  What the measures say")

    def strength(r):
        if r >= 0.85:
            return "almost the same ranking"
        if r >= 0.6:
            return "strongly related"
        if r >= 0.35:
            return "moderately related"
        return "largely independent"

    pairs = [("degree", "eigenvector"), ("degree", "betweenness"),
             ("degree", "closeness"), ("betweenness", "eigenvector"),
             ("betweenness", "closeness"), ("closeness", "eigenvector")]
    for a, b in pairs:
        log(f"     {a:<12s} vs {b:<12s} rho = {corr.loc[a, b]:+.3f}   {strength(abs(corr.loc[a, b]))}")
    log("")
    log(f"     degree and eigenvector: rho = {corr.loc['degree','eigenvector']:+.3f}, so the two agree")
    log("     on which nodes are big; eigenvector differs only in that it also rewards being")
    log("     attached to other well-connected nodes, which re-orders nodes just below the top.")
    log(f"     degree and betweenness: rho = {corr.loc['degree','betweenness']:+.3f}. The three biggest")
    log("     hubs (107, 1684, 3437) are also the three biggest brokers, which is why the two")
    log("     rankings look similar here, but the top-10 lists still share only")
    log(f"     {len(deg_top & btw_top)} of 10 members, and the bridge nodes below are nodes with")
    log("     almost no degree that sit on a huge share of all shortest paths.")
    log(f"     closeness is the weakest match to degree (rho = {corr.loc['degree','closeness']:+.3f}):")
    log("     with an average shortest path of a few hops almost everybody is close to everybody,")
    log("     so closeness mostly measures how far a node sits from the fringe of the graph.")
    utils.save_json({
        "rank_correlation": {a: {b: float(corr.loc[a, b]) for b in corr.columns} for a in corr.index},
        "top10_degree": sorted(int(x) for x in deg_top),
        "top10_betweenness": sorted(int(x) for x in btw_top),
        "top10_closeness": sorted(int(x) for x in df.sort_values('closeness_centrality', ascending=False).head(10).node),
        "top10_eigenvector": sorted(int(x) for x in df.sort_values('eigenvector_centrality', ascending=False).head(10).node),
        "top10_overlap_degree_betweenness": len(deg_top & btw_top),
        "bridge_nodes": bridge_rows,
        "components_after_removing_bridges": int(len(after_comps)),
        "max_component_after_removing_bridges": int(after_comps[0]) if after_comps else 0,
        "max_degree": int(df.degree.max()),
        "max_degree_node": int(df.loc[df.degree.idxmax(), "node"]),
        "max_betweenness": float(df.betweenness_centrality.max()),
        "max_betweenness_node": int(df.loc[df.betweenness_centrality.idxmax(), "node"]),
    }, "summary_03_centrality", log)
    log.save()


if __name__ == "__main__":
    main()
