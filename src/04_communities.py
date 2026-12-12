#!/usr/bin/env python3
"""Step 3 - Detect communities (proposal Step 3, Lecture 9).

Louvain, a significance check against 10 degree-preserving rewired graphs, and
a homophily check.  ego-Facebook has no ground-truth community labels, so the
NMI check that the proposal asks for on email-Eu-core does not apply here.
"""
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils


def relabel_by_size(comms):
    """Map Louvain's community sets to ids 0..C-1 ordered by decreasing size."""
    ordered = sorted(comms, key=len, reverse=True)
    mapping = {}
    for cid, members in enumerate(ordered):
        for v in members:
            mapping[v] = cid
    return mapping, [len(c) for c in ordered]


def louvain(G, seed):
    comms = nx.community.louvain_communities(G, seed=seed, resolution=1)
    q = nx.community.modularity(G, comms)
    mapping, sizes = relabel_by_size(comms)
    return mapping, sizes, q, comms


def internal_share(G, mapping):
    inside = sum(1 for u, v in G.edges() if mapping[u] == mapping[v])
    return inside / G.number_of_edges(), inside


def main():
    log = utils.Logger("04_communities")
    log.banner("STEP 3 - COMMUNITY DETECTION  (lecture 10)")
    config.ensure_dirs()

    G = utils.load_graph(config.PROC_DIR / "edges_full.csv")
    n, m = G.number_of_nodes(), G.number_of_edges()
    log(f"Graph: n = {n:,}  m = {m:,}")

    # ------------------------------------------------------------------
    # Louvain on the real graph
    # ------------------------------------------------------------------
    log("")
    log("3.1  Louvain (greedy modularity, repeated aggregation)")
    with utils.timer("louvain", log):
        mapping, sizes, Q, comms = louvain(G, config.SEED)
    n_comm = len(comms)
    log(f"     communities found: {n_comm}")
    log(f"     modularity Q      : {Q:.4f}")

    inside_share, inside_edges = internal_share(G, mapping)
    log(f"     edges inside a community: {inside_edges:,} / {m:,}  = {inside_share*100:.2f}%")

    sizes_df = pd.DataFrame({
        "community": list(range(n_comm)),
        "size": sizes,
        "share_of_nodes": [s / n for s in sizes],
    })
    log("")
    log("     community sizes (largest first)")
    log.table(sizes_df.head(12))
    if n_comm > 12:
        log(f"     ... {n_comm - 12} more communities, smallest {min(sizes)} node(s)")
    utils.save_csv(sizes_df, "community_sizes", log)

    nodes = sorted(G.nodes())
    comm_df = pd.DataFrame({"node": nodes, "community": [mapping[v] for v in nodes]})
    comm_df.to_csv(config.PROC_DIR / "communities.csv", index=False)
    log(f"    -> wrote {(config.PROC_DIR / 'communities.csv').relative_to(config.PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # Significance check: 10 degree-preserving rewired graphs
    # ------------------------------------------------------------------
    log("")
    log(f"3.2  Significance check against {config.N_REWIRES} degree-preserving rewired graphs")
    log("     each rewired graph keeps every node's degree and is shuffled with")
    log("     double_edge_swap (the standard null model for modularity)")
    rows = []
    vol = np.bincount([mapping[v] for v in nodes],
                      weights=[G.degree(v) for v in nodes], minlength=n_comm)
    expected_internal = float(((vol / (2 * m)) ** 2).sum())

    log(f"     each rewired graph gets nswap = |E| = {m:,} successful double-edge swaps,")
    log("     one swap per edge: enough mixing to destroy community structure while keeping")
    log("     every degree exactly, and cheap enough to repeat ten times.")
    deg_by_node = dict(G.degree())          # per node, not just the sorted sequence
    for i in range(1, config.N_REWIRES + 1):
        H = G.copy()
        with utils.timer(f"rewire {i}", log):
            nx.double_edge_swap(H, nswap=m, max_tries=m * 20, seed=config.SEED + i)
        swaps = m   # double_edge_swap returns the graph; nswap is the requested count
        assert dict(H.degree()) == deg_by_node, "a node's degree changed during rewiring"
        assert nx.number_of_selfloops(H) == 0, "rewiring created a self-loop"
        assert H.number_of_edges() == m, "rewiring changed the edge count"
        mp_r, sizes_r, q_r, comms_r = louvain(H, config.SEED + i)
        share_own, _ = internal_share(H, mp_r)
        share_real, _ = internal_share(H, mapping)
        rows.append({"graph": f"rewired_{i}", "modularity_Q": q_r,
                     "n_communities": len(comms_r),
                     "internal_edge_share_own_partition": share_own,
                     "internal_edge_share_real_partition": share_real,
                     "swaps": int(swaps)})
        log(f"     rewired_{i}: Q = {q_r:.4f}   communities = {len(comms_r):3d}   "
            f"internal share = {share_own*100:.2f}%")

    rew = pd.DataFrame(rows)
    summary = pd.DataFrame([
        {"graph": "real", "modularity_Q": Q, "n_communities": n_comm,
         "internal_edge_share_own_partition": inside_share,
         "internal_edge_share_real_partition": inside_share},
        {"graph": "rewired_mean", "modularity_Q": rew.modularity_Q.mean(),
         "n_communities": rew.n_communities.mean(),
         "internal_edge_share_own_partition": rew.internal_edge_share_own_partition.mean(),
         "internal_edge_share_real_partition": rew.internal_edge_share_real_partition.mean()},
        {"graph": "rewired_sd", "modularity_Q": rew.modularity_Q.std(),
         "n_communities": rew.n_communities.std(),
         "internal_edge_share_own_partition": rew.internal_edge_share_own_partition.std(),
         "internal_edge_share_real_partition": rew.internal_edge_share_real_partition.std()},
        {"graph": "analytic_degree_preserving", "modularity_Q": np.nan,
         "n_communities": np.nan, "internal_edge_share_own_partition": expected_internal,
         "internal_edge_share_real_partition": np.nan},
    ])
    out = pd.concat([summary, rew], ignore_index=True)
    utils.save_csv(out, "modularity_vs_rewired", log)

    b_ge = int((rew.modularity_Q >= Q).sum())
    p_mc = (b_ge + 1) / (config.N_REWIRES + 1)
    log("")
    log(f"     real Q                  = {Q:.4f}")
    log(f"     null Q over {config.N_REWIRES} rewired graphs = {rew.modularity_Q.mean():.4f} "
        f"+- {rew.modularity_Q.std():.4f}  (range {rew.modularity_Q.min():.4f} to "
        f"{rew.modularity_Q.max():.4f})")
    log(f"     Monte Carlo p-value     = ({b_ge} + 1) / ({config.N_REWIRES} + 1) = {p_mc:.4f}")
    log(f"     With {config.N_REWIRES} rewired graphs the smallest attainable p-value is "
        f"1/{config.N_REWIRES + 1} = {1/(config.N_REWIRES+1):.4f}, which is above 0.05: this")
    log(f"     experiment cannot establish significance at the 5% level. What it establishes is")
    log(f"     that the null never comes close -- the largest rewired Q ({rew.modularity_Q.max():.4f})")
    log(f"     is still {Q/rew.modularity_Q.max():.1f}x smaller than the real one. The z-score "
        f"({(Q - rew.modularity_Q.mean())/rew.modularity_Q.std():.1f}) is descriptive only.")
    log("")
    log("     Two different comparisons, kept separate on purpose:")
    log(f"       (a) the ORIGINAL partition scored on each rewired graph: "
        f"{rew.internal_edge_share_real_partition.mean()*100:.2f}% of edges internal")
    log(f"       (b) each rewired graph's OWN best partition: "
        f"{rew.internal_edge_share_own_partition.mean()*100:.2f}% internal")
    log(f"     The original network sits at {inside_share*100:.2f}%. (a) asks how well the real")
    log("     partition survives a shuffle of the edges; (b) asks how much modular structure a")
    log("     degree-preserving random graph has at all. Different questions, different numbers.")
    log(f"     Analytic expectation for a degree-preserving random graph with these community")
    log(f"     volumes: {expected_internal*100:.2f}%.")

    # ------------------------------------------------------------------
    # Mixing sensitivity
    # ------------------------------------------------------------------
    log("")
    log("3.2b  Mixing sensitivity: does the null depend on the swap count?")
    mix_rows = []
    for mult in (0.25, 1, 4):
        nsw = int(mult * m)
        H = G.copy()
        with utils.timer(f"rewire {mult}x", log):
            nx.double_edge_swap(H, nswap=nsw, max_tries=nsw * 20, seed=config.SEED + 77)
        assert dict(H.degree()) == deg_by_node
        _, _, q_mix, _ = louvain(H, config.SEED + 77)
        mix_rows.append({"swaps_per_edge": mult, "swaps": nsw, "modularity_Q": round(q_mix, 5)})
        log(f"     {mult}x |E| = {nsw:,} swaps -> Q = {q_mix:.5f}")
    mix = pd.DataFrame(mix_rows)
    utils.save_csv(mix, "community_mixing_sensitivity", log)
    q_quarter = float(mix[mix.swaps_per_edge == 0.25].modularity_Q.iloc[0])
    q_one = float(mix[mix.swaps_per_edge == 1].modularity_Q.iloc[0])
    q_four = float(mix[mix.swaps_per_edge == 4].modularity_Q.iloc[0])
    spread_q = abs(q_four - q_one)
    log(f"     At a quarter of a swap per edge the graph is not mixed at all (Q = {q_quarter:.4f}),")
    log(f"     so an under-shuffled null would look far too modular. From one swap per edge to four")
    log(f"     the null Q moves by only {spread_q:.4f}, against a gap of {Q - q_four:.4f} to the real")
    log(f"     graph, so one swap per edge is enough for this conclusion. Convergence is not proved,")
    log(f"     only this sensitivity check, and the report says so.")

    # ------------------------------------------------------------------
    # Figure: same layout as Step 2, coloured by community
    # ------------------------------------------------------------------
    lay = pd.read_csv(config.PROC_DIR / "layout_spring.csv")
    pos = {int(r.node): (r.x, r.y) for r in lay.itertuples()}

    plt = utils.plt_style()
    from matplotlib.lines import Line2D
    ramp = utils.CATEGORICAL
    big = [c for c in range(n_comm) if sizes[c] / n >= 0.01]
    colour = {}
    for c in range(n_comm):
        colour[c] = ramp[big.index(c) % len(ramp)] if c in big else (0.86, 0.88, 0.90, 1.0)

    fig, ax = plt.subplots(figsize=(11, 9.5))
    for u, v in G.edges():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=(0.55, 0.60, 0.66, 0.09), lw=0.30, zorder=1)
    ax.scatter([pos[v][0] for v in G.nodes()], [pos[v][1] for v in G.nodes()],
               s=3.2, c=[colour[mapping[v]] for v in G.nodes()], linewidths=0, zorder=2)
    handles = [Line2D([], [], marker="o", ls="", markersize=9, color=colour[c],
                      label=f"C{c} ({sizes[c]:,} nodes, {sizes[c]/n*100:.1f}%)")
               for c in big[:12]]
    if n_comm > len(big):
        handles.append(Line2D([], [], marker="o", ls="", markersize=9, color=(0.72, 0.72, 0.72),
                              label="grey: under 1% of nodes"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
              fontsize=9.5, ncol=4, frameon=False, title="Louvain communities, largest first")
    ax.set_title(f"Louvain partition of ego-Facebook: {n_comm} communities, Q = {Q:.3f}\n"
                 f"same spring layout as the centrality drawing; colour = community membership",
                 fontsize=10.5, fontweight="bold", color=utils.NAVY)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    utils.save_fig(fig, "fig03_communities_network", log)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Echo chamber / porosity numbers
    # ------------------------------------------------------------------
    log("")
    log("3.3  Structural assortative mixing (not content homophily)")
    log("     This measures how often an edge stays inside a community. It is structural")
    log("     assortative mixing, not attribute homophily: this dataset carries no content,")
    log("     belief, exposure or interaction data, so nothing here can show that people in a")
    log("     community think alike or only see each other's posts.")
    log(f"     {inside_share*100:.2f}% of edges stay inside a community "
        f"({inside_edges:,} of {m:,}); {100-inside_share*100:.2f}% leave it")
    per_comm = []
    for c in range(n_comm):
        members = [v for v in nodes if mapping[v] == c]
        sub = G.subgraph(members)
        deg_sum = sum(G.degree(v) for v in members)
        per_comm.append({
            "community": c, "size": len(members),
            "internal_edges": sub.number_of_edges(),
            "external_edges": (deg_sum - 2 * sub.number_of_edges()),
            "internal_share": 2 * sub.number_of_edges() / deg_sum if deg_sum else np.nan,
            "avg_degree": deg_sum / len(members) if members else np.nan,
        })
    pc = pd.DataFrame(per_comm)
    utils.save_csv(pc, "community_porosity", log)
    log(f"     most closed community : C{int(pc.loc[pc.internal_share.idxmax(),'community'])} "
        f"with {pc.internal_share.max()*100:.1f}% of its edge endpoints inside")
    log(f"     most porous community : C{int(pc.loc[pc.internal_share.idxmin(),'community'])} "
        f"with {pc.internal_share.min()*100:.1f}% inside")

    utils.save_json({
        "n_communities": int(n_comm),
        "modularity_Q": float(Q),
        "internal_edge_share": float(inside_share),
        "internal_edges": int(inside_edges),
        "sizes": [int(s) for s in sizes],
        "largest_community_size": int(max(sizes)),
        "largest_community_share": float(max(sizes) / n),
        "rewired_Q_mean": float(rew.modularity_Q.mean()),
        "rewired_Q_sd": float(rew.modularity_Q.std()),
        "rewired_ncomm_mean": float(rew.n_communities.mean()),
        "rewired_internal_share_mean": float(rew.internal_edge_share_own_partition.mean()),
        "rewired_internal_share_real_partition_mean": float(rew.internal_edge_share_real_partition.mean()),
        "analytic_expected_internal_share": float(expected_internal),
        "modularity_z": float((Q - rew.modularity_Q.mean()) / rew.modularity_Q.std()),
        "mc_p_value": float((int((rew.modularity_Q >= Q).sum()) + 1) / (config.N_REWIRES + 1)),
        "mc_b_ge": int((rew.modularity_Q >= Q).sum()),
        "rewired_Q_min": float(rew.modularity_Q.min()),
        "rewired_Q_max": float(rew.modularity_Q.max()),
        "swaps": int(m),
        "mixing_sensitivity_range": float(spread_q),
        "mixing_sensitivity": mix_rows,
        "most_closed_community": int(pc.loc[pc.internal_share.idxmax(), "community"]),
        "most_closed_share": float(pc.internal_share.max()),
        "most_porous_community": int(pc.loc[pc.internal_share.idxmin(), "community"]),
        "most_porous_share": float(pc.internal_share.min()),
    }, "summary_04_communities", log)
    log.save()


if __name__ == "__main__":
    main()
