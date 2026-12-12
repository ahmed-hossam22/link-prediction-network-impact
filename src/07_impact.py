#!/usr/bin/env python3
"""Step 6 - Experiment B: structural impact of following the recommendations.

Scenarios, each adding exactly the same number of unique new edges:

  G0  original network, nothing added (reference)
  G1  standard recommender: the top-N pairs by the winning score of step 4
  G2  random TWO-HOP-CANDIDATE baseline: N random pairs drawn from the same
      Adamic-Adar candidate pool, i.e. pairs that already share at least one
      neighbour. This is deliberately restricted and is labelled as such
      everywhere: it is not a uniform random non-edge control.
  G3  diversity-aware policy: a configurable quota of the N edges is spent on
      pairs that cross a community boundary, the rest on the standard ranking.

A supplementary, separately labelled control adds N uniformly random non-edges
drawn from the non-edges of the network rather than from the candidate pool. It
also excludes the canonical evaluation negatives of step 4, so it is uniform over
the remaining pairs, not over every non-edge without exception. It is
reported beside the four scenarios because it answers a different question (what
does a genuinely unrestricted random policy do) and it is never called G2.

Everything structural is measured on the complete network. Prediction quality is
not measured here at all: that is experiment A in step 4.

Two modularities are reported for every scenario, because they isolate different
things:
  * recomputed modularity: Louvain is re-run on the scenario graph, so the number
    mixes the change in the graph with the change in the partition;
  * fixed-partition modularity: the ORIGINAL partition from step 3 is scored on
    the scenario graph, so only the graph changes and the partition is held fixed.
"""
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import diffusion_lib as dl
import utils

NINE = ["edges", "density", "average_degree", "average_clustering", "transitivity",
        "average_shortest_path", "modularity_Q", "n_communities", "largest_community_share"]


def louvain_summary(G, seed):
    comms = nx.community.louvain_communities(G, seed=seed, resolution=1)
    q = nx.community.modularity(G, comms)
    sizes = sorted((len(c) for c in comms), reverse=True)
    mapping = {}
    for cid, members in enumerate(sorted(comms, key=len, reverse=True)):
        for v in members:
            mapping[v] = cid
    return mapping, sizes, q


def gini(values):
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def measure(G, seed, orig_partition, light=False):
    """Nine metrics, extra indicators, and the fixed-partition quantities.

    light=True skips the expensive all-pairs statistics (average shortest path,
    diameter, triangles, assortativity). It is used for the sensitivity grids,
    where the quantities that matter are modularity and clustering.
    """
    n, m = G.number_of_nodes(), G.number_of_edges()
    if light:
        avg_path, diam = float("nan"), float("nan")
    else:
        avg_path, diam, _ = utils.path_stats(G)
    mapping, sizes, q = louvain_summary(G, seed)
    inside = sum(1 for u, v in G.edges() if mapping[u] == mapping[v])
    deg = np.array([d for _, d in G.degree()])

    q_fixed = nx.community.modularity(G, orig_partition)
    orig_of = {v: c for c, members in enumerate(orig_partition) for v in members}
    fixed_inside = sum(1 for u, v in G.edges() if orig_of[u] == orig_of[v])

    nine = {
        "edges": m,
        "density": 2 * m / (n * (n - 1)),
        "average_degree": 2 * m / n,
        "average_clustering": nx.average_clustering(G),
        "transitivity": nx.transitivity(G),
        "average_shortest_path": avg_path,
        "modularity_Q": q,
        "n_communities": len(sizes),
        "largest_community_share": sizes[0] / n,
    }
    extra = {"gini_degree": gini(deg), "max_degree": int(deg.max()), "diameter": diam,
             "degree_assortativity": (float("nan") if light
                                      else nx.degree_assortativity_coefficient(G)),
             "triangles": (float("nan") if light
                           else int(sum(nx.triangles(G).values()) / 3)),
             "internal_edge_share_recomputed_partition": inside / m,
             "fixed_partition_modularity": q_fixed,
             "fixed_partition_internal_edge_share": fixed_inside / m,
             "fixed_partition_cross_edge_share": 1 - fixed_inside / m}
    return nine, extra


def build_candidates(G, idx, nodes, neg, comm):
    n = len(nodes)
    A, _ = utils.csr_adjacency(G)
    deg = np.asarray(A.sum(axis=1)).ravel().astype(float)
    inv_log = np.zeros(n)
    msk = deg > 1
    inv_log[msk] = 1.0 / np.log(deg[msk])
    B = A.multiply(inv_log).tocsr()
    S = (B @ A.T).tocoo()
    u, v, s = S.row, S.col, S.data
    keep = u < v
    u, v, s = u[keep], v[keep], s[keep]
    blocked = {int(min(a, b)) * n + int(max(a, b))
               for a, b in [(idx[x], idx[y]) for x, y in G.edges()]}
    blocked |= {int(min(idx[a], idx[b])) * n + int(max(idx[a], idx[b]))
                for a, b in zip(neg.u, neg.v)}
    keys = u.astype(np.int64) * n + v
    blk = np.array(sorted(blocked), dtype=np.int64)
    pos_in = np.minimum(np.searchsorted(blk, keys), len(blk) - 1)
    keep = blk[pos_in] != keys
    u, v, s = u[keep], v[keep], s[keep]
    intra = comm[u] == comm[v]
    return u, v, s, intra, deg, blocked


def uniform_non_edges(G, idx, nodes, blocked, n_add, seed):
    """Uniformly random non-edges over ALL non-edges, not from the candidate pool."""
    rng = np.random.default_rng(seed)
    n = len(nodes)
    out = set()
    tries = 0
    while len(out) < n_add and tries < n_add * 200:
        tries += 1
        a, b = rng.integers(0, n, 2)
        if a == b:
            continue
        lo, hi = int(min(a, b)), int(max(a, b))
        key = lo * n + hi
        if key in blocked or (lo, hi) in out:
            continue
        out.add((lo, hi))
    if len(out) != n_add:
        raise RuntimeError(f"uniform sampler produced {len(out)} of {n_add}")
    return sorted(out)


def scenario_edges(u, v, s, intra, n_add, quota, seed, blocked, nodes):
    order = np.argsort(-s, kind="stable")
    rng = np.random.default_rng(seed)

    g1 = list(order[:n_add])
    g2 = list(rng.choice(np.arange(len(u)), size=n_add, replace=False))

    n_cross = int(round(quota * n_add))
    cross_order = order[~intra[order]]
    intra_order = order[intra[order]]
    g3 = list(cross_order[:n_cross]) + list(intra_order[:n_add - n_cross])

    uni = uniform_non_edges(None, None, nodes, blocked, n_add, seed + 1)
    g4 = []
    n = len(nodes)
    for lo, hi in uni:
        # map the pair back to a candidate index if it has one, else keep it as a pair
        g4.append((lo, hi))

    for name, sel in (("G1", g1), ("G2", g2), ("G3", g3)):
        pairs = {(int(min(u[i], v[i])), int(max(u[i], v[i]))) for i in sel}
        if len(pairs) != n_add:
            raise AssertionError(f"{name} does not have {n_add} unique edges")
    if len(set(g4)) != n_add:
        raise AssertionError("the uniform control does not have the requested number of edges")
    return {"G1": g1, "G2": g2, "G3": g3}, g4


def main():
    log = utils.Logger("07_impact")
    log.banner("STEP 6 - EXPERIMENT B: STRUCTURAL IMPACT OF THE RECOMMENDATIONS")
    config.ensure_dirs()

    G = utils.load_graph(config.PROC_DIR / "edges_full.csv")
    nodes, idx, edges = utils.edge_index(G)
    n = len(nodes)
    neg = pd.read_csv(config.PROC_DIR / "negatives.csv")

    s5 = utils.load_json("summary_05_link_prediction")
    method = s5["best_method"]
    comm_df = pd.read_csv(config.PROC_DIR / "communities.csv").set_index("node")
    comm = np.array([comm_df.loc[x, "community"] for x in nodes])
    n_comm = int(comm.max()) + 1
    orig_partition = [set(np.flatnonzero(comm == c).tolist()) for c in range(n_comm)]
    orig_partition = [{nodes[i] for i in part} for part in orig_partition]

    log(f"Graph: n = {n:,}  m = {len(edges):,}   communities (original partition): {n_comm}")
    log(f"Winning score from step 4: {method} (AUC {s5['best_auc_mean']:.4f} +- "
        f"{s5['best_auc_sd']:.4f} across splits, sd)")
    log("Budget: 1% of |E| = 882 edges. That is a design assumption for the experiment, not a")
    log("requirement in the proposal; the sensitivity tables cover 0.5% and 2%.")
    log("G2 is a random TWO-HOP-CANDIDATE baseline: it draws from the Adamic-Adar candidate")
    log("pool, so every one of its edges already shares a neighbour. It is not a uniform")
    log("random non-edge policy; a separate uniform control is reported beside it.")

    u, v, s, intra, deg, blocked = build_candidates(G, idx, nodes, neg, comm)
    n_add = int(round(config.IMPACT_FRACTION * len(edges)))
    log("")
    log(f"6.1  {len(s):,} candidate pairs after removing existing edges and evaluation pairs")
    log(f"     edges per scenario: {n_add}")
    picks, uniform_edges = scenario_edges(u, v, s, intra, n_add, config.DIVERSITY_QUOTA,
                                          config.SEED, blocked, nodes)

    node_arr = np.array(nodes)
    rows = []
    for name, sel in picks.items():
        rows.append({"scenario": name, "n": len(sel),
                     "cross_community": int((~intra[sel]).sum()),
                     "intra_community": int(intra[sel].sum())})
    cross_uni = sum(1 for a, b in uniform_edges if comm[a] != comm[b])
    rows.append({"scenario": "uniform control", "n": len(uniform_edges),
                 "cross_community": cross_uni, "intra_community": len(uniform_edges) - cross_uni})
    log.table(pd.DataFrame(rows))

    rec_rows = []
    for name, sel in picks.items():
        for i in sel:
            rec_rows.append({"scenario": name, "u": int(nodes[u[i]]), "v": int(nodes[v[i]]),
                             "score": float(s[i]), "same_community": bool(intra[i])})
    for a, b in uniform_edges:
        rec_rows.append({"scenario": "uniform_control", "u": int(nodes[a]), "v": int(nodes[b]),
                         "score": float("nan"), "same_community": bool(comm[a] == comm[b])})
    utils.save_csv(pd.DataFrame(rec_rows), "impact_recommended_edges", log)

    cent = pd.read_csv(config.TAB_DIR / "centrality_all.csv").set_index("node")
    btw = np.array([cent.loc[x, "betweenness_centrality"] for x in nodes])
    orders = {"top_degree": dl.degree_order(deg),
              "top_betweenness": dl.betweenness_order(btw),
              "community_proportional": dl.community_proportional_order(deg, comm, n_comm,
                                                                       config.K_MAX)}

    # ------------------------------------------------------------------
    # Structural metrics for every scenario
    # ------------------------------------------------------------------
    log("")
    log("6.2  Structural metrics, one row per scenario")
    scenarios = {"G0": G.copy()}
    for name, sel in picks.items():
        H = G.copy()
        H.add_edges_from((nodes[u[i]], nodes[v[i]]) for i in sel)
        scenarios[name] = H
    H = G.copy()
    H.add_edges_from((nodes[a], nodes[b]) for a, b in uniform_edges)
    scenarios["UNI"] = H

    metric_rows = []
    nine_by, extra_by = {}, {}
    for name, H in scenarios.items():
        nine, extra = measure(H, config.SEED, orig_partition)
        nine_by[name], extra_by[name] = nine, extra
        for k in NINE:
            metric_rows.append({"scenario": name, "metric": k, "value": round(nine[k], 6)})
        for k, val in extra.items():
            metric_rows.append({"scenario": name, "metric": k, "value": round(val, 6)})
    met = pd.DataFrame(metric_rows)
    wide = met.pivot(index="metric", columns="scenario", values="value")
    wide = wide[[c for c in ["G0", "G1", "G2", "G3", "UNI"] if c in wide.columns]]
    wide = wide.rename(columns={"UNI": "uniform"})
    log.table(wide.reset_index())
    utils.save_csv(wide.reset_index(), "impact_scenarios", log)

    # ------------------------------------------------------------------
    # Diffusion: common random numbers, identical seeds, paired differences
    # ------------------------------------------------------------------
    log("")
    log("6.3  Diffusion under every scenario (common random numbers, identical seed sets)")
    log("     Identical initial seeds for all scenarios, identical p, one shared activation draw")
    log("     per original edge in a given run (independent draws only for added edges), and no")
    log("     original edge removed. The activated set of every scenario must therefore contain")
    log("     G0's in every trial, and the code asserts it for every strategy, k and p.")
    spread_rows = []
    for p in config.P_SENSITIVITY:
        seed = config.SEED + int(p * 1000)
        real = dl.Realizations(edges, n, p, config.MC_RUNS, seed, comm, n_comm)
        base = dl.evaluate(real.pattern(key="G0"), orders, config.K_MAX, n_comm)
        per_scen = {"G0": base}
        for name, sel in picks.items():
            new_edges = np.array([(u[i], v[i]) for i in sel], dtype=np.int32)
            per_scen[name] = dl.evaluate(real.pattern(new_edges=new_edges, key=name),
                                         orders, config.K_MAX, n_comm)
        uni_arr = np.array([(a, b) for a, b in uniform_edges], dtype=np.int32)
        per_scen["uniform"] = dl.evaluate(real.pattern(new_edges=uni_arr, key="uniform"),
                                          orders, config.K_MAX, n_comm)
        for name in ["G1", "G2", "G3", "uniform"]:
            for strat in orders:
                for k in range(1, config.K_MAX + 1):
                    dl.assert_monotone(per_scen[name][(strat, k)]["spread"],
                                       per_scen["G0"][(strat, k)]["spread"],
                                       label=f"{name}/{strat}/k={k}/p={p}")
        log(f"     p = {p}: monotonicity holds in every paired trial")
        for k in ([config.K_REPORT] if p != config.P_MAIN else range(1, config.K_MAX + 1)):
            for strat in orders:
                ref = per_scen["G0"][(strat, k)]["spread"]
                for name in ["G0", "G1", "G2", "G3", "uniform"]:
                    arr = per_scen[name][(strat, k)]
                    summ = dl.summarise(arr, n_comm, config.MC_RUNS)
                    d = dl.paired_difference(arr["spread"], ref)
                    spread_rows.append({
                        "p": p, "strategy": strat, "k": k, "scenario": name,
                        "mean_spread": round(summ["mean"], 2),
                        "ci95_halfwidth_of_mean": round(summ["ci"], 2),
                        "coverage": round(summ["coverage"], 4),
                        "paired_diff_vs_G0": round(d["mean"], 3),
                        "paired_ci95_halfwidth": round(d["ci"], 3),
                        "paired_significant": d["significant"]})
    spread = pd.DataFrame(spread_rows)
    utils.save_csv(spread, "impact_spread_paired", log)
    k10 = spread[(spread.k == config.K_REPORT) & (spread.strategy == "top_degree")]
    log("")
    log("     k = 10, seeds = top degree. CI columns are the half-width of the 95% CI of the")
    log("     mean (1.96*sd/sqrt(200)); paired columns use the same estimator on the per-trial")
    log("     differences. The significance flag is that interval excluding zero, nothing more.")
    log.table(k10[["p", "scenario", "mean_spread", "ci95_halfwidth_of_mean", "coverage",
                   "paired_diff_vs_G0", "paired_ci95_halfwidth", "paired_significant"]])

    # ------------------------------------------------------------------
    # Sensitivity
    # ------------------------------------------------------------------
    log("")
    log("6.4  Sensitivity of the structural effect")
    budget_rows = []
    for frac in config.SENSITIVITY_BUDGETS:
        n_b = int(round(frac * len(edges)))
        sel = list(np.argsort(-s, kind="stable")[:n_b])
        H = G.copy()
        H.add_edges_from((nodes[u[i]], nodes[v[i]]) for i in sel)
        nine, extra = measure(H, config.SEED, orig_partition, light=True)
        budget_rows.append({"budget": frac, "edges_added": n_b,
                            "modularity_recomputed": round(nine["modularity_Q"], 5),
                            "modularity_fixed_partition": round(extra["fixed_partition_modularity"], 5),
                            "average_clustering": round(nine["average_clustering"], 5),
                            "transitivity": round(nine["transitivity"], 5),
                            "average_shortest_path": round(nine["average_shortest_path"], 5),
                            "gini_degree": round(extra["gini_degree"], 5),
                            "max_degree": extra["max_degree"]})
    bud = pd.DataFrame(budget_rows)
    log.table(bud)
    utils.save_csv(bud, "impact_sensitivity_budget", log)

    quota_rows = []
    order_all = np.argsort(-s, kind="stable")
    cross_order = order_all[~intra[order_all]]
    intra_order = order_all[intra[order_all]]
    for q in config.QUOTA_GRID:
        n_cross = int(round(q * n_add))
        sel = list(cross_order[:n_cross]) + list(intra_order[:n_add - n_cross])
        H = G.copy()
        H.add_edges_from((nodes[u[i]], nodes[v[i]]) for i in sel)
        nine, extra = measure(H, config.SEED, orig_partition, light=True)
        quota_rows.append({"quota": q, "edges_added": len(sel),
                           "cross_edges": int((~intra[sel]).sum()),
                           "modularity_recomputed": round(nine["modularity_Q"], 5),
                           "modularity_fixed_partition": round(extra["fixed_partition_modularity"], 5),
                           "average_clustering": round(nine["average_clustering"], 5),
                           "transitivity": round(nine["transitivity"], 5),
                           "internal_edge_share_fixed": round(extra["fixed_partition_internal_edge_share"], 5)})
    quo = pd.DataFrame(quota_rows)
    log("")
    log("     quota sensitivity at the 1% budget (quota 0 is the standard policy)")
    log.table(quo)
    utils.save_csv(quo, "impact_sensitivity_quota", log)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    lay = pd.read_csv(config.PROC_DIR / "layout_spring.csv")
    pos_xy = {int(r.node): (r.x, r.y) for r in lay.itertuples()}
    plt = utils.plt_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 13))
    for ax, name in zip(axes.ravel(), ["G0", "G1", "G2", "G3"]):
        ax.add_collection(plt.matplotlib.collections.LineCollection(
            [((pos_xy[x][0], pos_xy[x][1]), (pos_xy[y][0], pos_xy[y][1])) for x, y in G.edges()],
            colors=(0.55, 0.60, 0.66, 0.05), linewidths=0.20, zorder=1))
        ax.scatter([pos_xy[x][0] for x in nodes], [pos_xy[x][1] for x in nodes],
                   s=2.0, c=utils.MIST, edgecolors=utils.SLATE, linewidths=0.15,
                   alpha=0.75, zorder=2)
        if name != "G0":
            for i in picks[name]:
                col = utils.BLUE if intra[i] else utils.TEAL
                xa, ya = pos_xy[nodes[u[i]]]
                xb, yb = pos_xy[nodes[v[i]]]
                ax.plot([xa, xb], [ya, yb], color=col, lw=0.7, alpha=0.8, zorder=3)
        label = {"G0": "(a) G0: original network", "G1": "(b) G1: standard recommender",
                 "G2": "(c) G2: random two-hop candidate",
                 "G3": f"(d) G3: diversity quota {int(config.DIVERSITY_QUOTA*100)}%"}[name]
        ax.set_title(f"{label}  ({scenarios[name].number_of_edges():,} edges)")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0, 1].plot([], [], color=utils.BLUE, lw=1.6, label="added edge inside a community")
    axes[0, 1].plot([], [], color=utils.TEAL, lw=1.6, label="added edge across communities")
    axes[0, 1].legend(loc="lower left", fontsize=8.5)
    fig.suptitle("The four scenarios on one layout: grey = original edges, colour = the 882 "
                 "added edges", fontsize=11, fontweight="bold", color=utils.NAVY)
    fig.tight_layout()
    utils.save_fig(fig, "fig06_network_before_after", log)
    plt.close(fig)

    sub = spread[(spread.p == config.P_MAIN) & (spread.strategy == "top_degree")].sort_values("k")
    fig, ax = plt.subplots(figsize=(8.4, 5))
    colours = dict(utils.SCENARIO_COLORS)
    labels = dict(utils.SCENARIO_LABEL)
    labels["G3"] = f"G3 diversity quota {int(config.DIVERSITY_QUOTA*100)}%"
    for name in ["G0", "G1", "G2", "G3", "uniform"]:
        sb = sub[sub.scenario == name]
        ax.plot(sb.k, sb.mean_spread, marker="o", ms=3.2, lw=1.7, color=colours[name],
                label=labels[name])
        ax.fill_between(sb.k, sb.mean_spread - sb.ci95_halfwidth_of_mean,
                        sb.mean_spread + sb.ci95_halfwidth_of_mean,
                        color=colours[name], alpha=0.12)
    ax.set_xlabel("number of seeds k")
    ax.set_ylabel("expected activated nodes")
    ax.set_title(f"Expected spread by scenario at p = {config.P_MAIN}, seeds = top degree\n"
                 f"band = 95% CI half-width of the mean, paired at the run level",
                 fontweight="bold", fontsize=10.5, color=utils.NAVY)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(fontsize=8.2)
    fig.tight_layout()
    utils.save_fig(fig, "fig06b_spread_scenarios", log)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(quo.quota * 100, quo.internal_edge_share_fixed * 100, marker="o",
                 color=utils.TEAL)
    axes[0].set_xlabel("share of the budget spent on cross-community edges (%)")
    axes[0].set_ylabel("internal edge share, fixed partition (%)")
    axes[0].set_title("(a) Internal edge share against the quota")
    axes[1].plot(quo.quota * 100, quo.modularity_fixed_partition, marker="s",
                 color=utils.NAVY)
    axes[1].set_xlabel("share of the budget spent on cross-community edges (%)")
    axes[1].set_ylabel("modularity of the original partition")
    axes[1].set_title("(b) Fixed-partition modularity against the quota")
    fig.suptitle("Effect of the diversity quota at the 1% budget (fixed partition)",
                 fontsize=10.5, fontweight="bold", color=utils.NAVY)
    fig.tight_layout()
    utils.save_fig(fig, "fig06c_quota_sensitivity", log)
    plt.close(fig)

    # Modularity under the two definitions, side by side. The axis starts at 0.82 and
    # every bar is labelled, so the size of the difference is visible and not implied.
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    names = ["G0", "G1", "G2", "G3", "uniform"]
    fixed = [float(wide.loc["fixed_partition_modularity", n]) for n in names]
    recomputed = [float(wide.loc["modularity_Q", n]) for n in names]
    xs = np.arange(len(names))
    b1 = ax.bar(xs - 0.19, fixed, width=0.38, color=utils.NAVY,
                label="fixed partition (original partition scored on the new graph)")
    b2 = ax.bar(xs + 0.19, recomputed, width=0.38, color=utils.TEAL,
                label="recomputed (Louvain re-run on the new graph)")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.5f}",
                        xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7.6, color="#33414F")
    ax.axhline(fixed[0], color=utils.SLATE, ls=":", lw=1.0)
    ax.annotate("G0 baseline", xy=(len(names) - 0.55, fixed[0]), xytext=(0, 4),
                textcoords="offset points", fontsize=7.6, color=utils.SLATE, ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels([utils.SCENARIO_LABEL[n].replace(" candidate", "") for n in names],
                       fontsize=8.4)
    ax.set_ylabel("modularity")
    ax.set_ylim(0.820, 0.838)
    ax.set_title("Modularity under the two definitions, 882 edges added per scenario",
                 fontsize=10.5, fontweight="bold", color=utils.NAVY)
    ax.legend(loc="lower left", fontsize=7.8, ncol=1)
    fig.tight_layout()
    utils.save_fig(fig, "fig06d_modularity_definitions", log)
    plt.close(fig)

    # ------------------------------------------------------------------
    log("")
    log("6.5  Reading the impact")
    for k in ("modularity_Q", "fixed_partition_modularity",
              "average_clustering", "transitivity", "average_shortest_path", "gini_degree"):
        row = wide.loc[k]
        log(f"     {k:<32s} " + "   ".join(f"{c} {row[c]:.5f}" for c in wide.columns))
    row = k10[(k10.scenario == "G1") & (k10.p == config.P_MAIN)].iloc[0]
    log(f"     expected spread at k = 10, p = {config.P_MAIN}: G1 - G0 = "
        f"{row.paired_diff_vs_G0:+.2f} nodes (95% CI half-width {row.paired_ci95_halfwidth:.2f})")
    log("     The recomputed and fixed-partition modularities answer different questions: the")
    log("     first moves if either the graph or the partition changes, the second moves only if")
    log("     the graph does, because the partition is held at the step-3 solution.")

    utils.save_json({
        "method": method, "n_added": int(n_add), "n_candidates": int(len(s)),
        "quota": config.DIVERSITY_QUOTA,
        "scenario_edges": {k: int(len(v)) for k, v in picks.items()},
        "scenario_cross_edges": {k: int((~intra[v]).sum()) for k, v in picks.items()},
        "uniform_control_cross_edges": int(cross_uni),
        "metrics": {name: {**{k: float(vv) for k, vv in nine_by[name].items()},
                           **{k: float(vv) for k, vv in extra_by[name].items()}}
                    for name in nine_by},
        "spread_k10_p005": k10[k10.p == config.P_MAIN].to_dict(orient="records"),
        "budget_sensitivity": bud.to_dict(orient="records"),
        "quota_sensitivity": quo.to_dict(orient="records"),
        "top1_hub_share": {name: float(((deg[u[sel]] >= np.percentile(deg, 99)) |
                                        (deg[v[sel]] >= np.percentile(deg, 99))).sum() / len(sel))
                           for name, sel in picks.items()},
    }, "summary_07_impact", log)
    log.save()


if __name__ == "__main__":
    main()
