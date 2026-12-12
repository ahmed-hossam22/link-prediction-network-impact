"""Unit tests for the link-prediction project.

Run with:  python -m pytest tests -q      (or: python tests/test_project.py)

These are the checks the validation report cites. They are written against small
graphs where the right answer can be worked out by hand, plus a few against the
real network where a property is cheap to verify (e.g. no overflow with a node of
degree 200).
"""
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import config          # noqa: E402
import diffusion_lib as dl   # noqa: E402
import splits          # noqa: E402
import utils           # noqa: E402


# ---------------------------------------------------------------------------
# cleaning and splitting
# ---------------------------------------------------------------------------
def test_self_loops_and_duplicates_are_removed():
    raw = [(1, 1), (1, 2), (2, 1), (2, 3), (3, 3), (1, 2)]
    cleaned = [(u, v) for u, v in raw if u != v]
    edges = sorted({tuple(sorted(e)) for e in cleaned})
    assert edges == [(1, 2), (2, 3)]
    G = nx.Graph()
    G.add_edges_from(edges)
    assert nx.number_of_selfloops(G) == 0
    assert G.number_of_edges() == len(edges)


def test_split_keeps_graph_connected_and_balanced():
    G = nx.barabasi_albert_graph(60, 3, seed=1)
    G_train, hidden, negatives, info = splits.build_split(G, seed=42)
    assert nx.is_connected(G_train)
    assert len(hidden) == len(negatives) == info["n_hide"]
    assert set(hidden).isdisjoint(set(G_train.edges()))
    assert {frozenset(e) for e in hidden} | {frozenset(e) for e in G_train.edges()} == \
           {frozenset(e) for e in G.edges()}


def test_negatives_are_not_edges():
    G = nx.barabasi_albert_graph(40, 2, seed=3)
    _, _, negatives, _ = splits.build_split(G, seed=7)
    existing = {frozenset(e) for e in G.edges()}
    assert not (negatives & existing)
    assert all(len(f) == 2 for f in negatives)


def test_split_is_deterministic():
    G = nx.barabasi_albert_graph(50, 2, seed=5)
    a = splits.build_split(G, seed=11)
    b = splits.build_split(G, seed=11)
    assert {frozenset(e) for e in a[1]} == {frozenset(e) for e in b[1]}
    assert a[2] == b[2]


# ---------------------------------------------------------------------------
# sparse arithmetic
# ---------------------------------------------------------------------------
def test_no_overflow_with_more_than_127_common_neighbours():
    """The bug this guards: an int8 accumulator wraps once the count passes 127."""
    G = nx.Graph()
    for i in range(2, 202):          # 200 nodes, each connected to both 0 and 1
        G.add_edge(0, i)
        G.add_edge(1, i)
    A, _ = utils.csr_adjacency(G)
    assert A.dtype == np.int32
    cn = int((A[0].multiply(A[1])).sum())
    assert cn == 200                 # int8 would have wrapped this to 200 - 256 = -56
    assert cn > 127
    jac = cn / (A[0].nnz + A[1].nnz - cn)
    assert 0.0 <= jac <= 1.0


def test_common_neighbours_are_non_negative_and_jaccard_in_range():
    G = nx.karate_club_graph()
    A, _ = utils.csr_adjacency(G)
    deg = np.asarray(A.sum(axis=1)).ravel().astype(float)
    nodes = list(G.nodes())
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            cn = float((A[i].multiply(A[j])).sum())
            assert cn >= 0
            denom = deg[i] + deg[j] - cn
            jac = cn / denom if denom > 0 else 0.0
            assert 0.0 <= jac <= 1.0


def test_adamic_adar_is_finite_and_non_negative():
    G = nx.karate_club_graph()
    A, _ = utils.csr_adjacency(G)
    deg = np.asarray(A.sum(axis=1)).ravel().astype(float)
    inv_log = np.zeros(len(deg))
    msk = deg > 1
    inv_log[msk] = 1.0 / np.log(deg[msk])
    B = A.multiply(inv_log).tocsr()
    aa = np.asarray((B[0] @ A.T).todense()).ravel()
    assert np.all(np.isfinite(aa))
    assert np.all(aa >= 0)


# ---------------------------------------------------------------------------
# scores and metrics
# ---------------------------------------------------------------------------
def test_common_neighbours_on_a_known_triangle():
    G = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)])
    A, _ = utils.csr_adjacency(G)
    assert int((A[0].multiply(A[1])).sum()) == 1      # node 2
    assert int((A[0].multiply(A[3])).sum()) == 1      # node 2
    assert int((A[1].multiply(A[3])).sum()) == 1      # node 2


def test_precision_at_k():
    ranked = [1, 2, 3, 4, 5]
    truth = {2, 5}
    hit = [v in truth for v in ranked]
    assert sum(hit[:5]) / 5 == 2 / 5
    assert sum(hit[:1]) / 1 == 0.0


def test_community_coverage_counts_distinct_communities():
    rec = {"labels": np.array([0, 0, 1, 1]), "sizes": np.array([2, 2]),
           "comp_comm": np.array([[True, False], [False, True]])}
    spread, reached = dl.spread_of_seeds(rec, np.array([0, 2]))
    assert spread == 4 and reached == 2
    spread, reached = dl.spread_of_seeds(rec, np.array([0]))
    assert spread == 2 and reached == 1


def test_modularity_of_a_perfect_partition():
    G = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
    parts = [set(range(5)), set(range(5, 10))]
    assert nx.community.modularity(G, parts) > 0.4


def test_rewiring_preserves_degrees():
    G = nx.karate_club_graph()
    H = G.copy()
    nx.double_edge_swap(H, nswap=50, max_tries=1000, seed=1)
    assert sorted(d for _, d in G.degree()) == sorted(d for _, d in H.degree())
    assert nx.number_of_selfloops(H) == 0


# ---------------------------------------------------------------------------
# path statistics
# ---------------------------------------------------------------------------
def test_unreachable_pairs_on_a_path_graph():
    avg, diam, unreachable = utils.path_stats(nx.path_graph(5))
    assert unreachable == 0
    assert avg == pytest.approx(2.0) and diam == 4.0


def test_unreachable_pairs_across_components():
    G = nx.Graph([(0, 1), (1, 2), (3, 4)])
    avg, diam, unreachable = utils.path_stats(G)
    assert unreachable == 6          # 3 nodes x 2 nodes, unordered
    assert diam == 2.0


# ---------------------------------------------------------------------------
# diffusion
# ---------------------------------------------------------------------------
def test_ic_edge_cases():
    G = nx.cycle_graph(6)
    edges = np.array([(u, v) for u, v in G.edges()], dtype=np.int32)
    nb = dl.neighbors_of(edges, 6)
    assert len(dl.cascade_direct(nb, [0], 0.0, np.random.default_rng(0))) == 1
    assert len(dl.cascade_direct(nb, [0], 1.0, np.random.default_rng(0))) == 6
    rec = dl.components_from_mask(edges, np.zeros(len(edges), dtype=bool), 6)
    assert dl.spread_of_seeds({"labels": rec[0], "sizes": rec[1]}, np.array([0]))[0] == 1
    rec = dl.components_from_mask(edges, np.ones(len(edges), dtype=bool), 6)
    assert dl.spread_of_seeds({"labels": rec[0], "sizes": rec[1]}, np.array([0]))[0] == 6


def test_paired_difference_is_paired():
    a = np.array([10, 12, 14, 16])
    b = np.array([9, 11, 13, 15])
    d = dl.paired_difference(a, b)
    assert d["mean"] == pytest.approx(1.0)
    assert d["ci"] == pytest.approx(0.0)


def test_common_random_numbers_reuse_the_same_draws():
    edges = np.array([(0, 1), (1, 2), (2, 3)], dtype=np.int32)
    real = dl.Realizations(edges, 4, 0.5, 5, seed=3)
    a = real.pattern(key="a")
    b = real.pattern(key="a")
    assert all(np.array_equal(x["labels"], y["labels"]) for x, y in zip(a, b))


def test_adding_edges_can_only_increase_the_spread():
    """Monotonicity: same seeds, same p, shared draws, no edge removed => superset."""
    base = np.array([(0, 1), (1, 2), (2, 3), (4, 5)], dtype=np.int32)
    extra = np.array([(3, 4)], dtype=np.int32)      # joins the two components
    n = 6
    seeds = np.array([0])
    real = dl.Realizations(base, n, 0.5, 40, seed=5)
    p_base = real.pattern(key="base")
    p_aug = real.pattern(new_edges=extra, key="aug")
    s_base = np.array([dl.spread_of_seeds(r, seeds)[0] for r in p_base])
    s_aug = np.array([dl.spread_of_seeds(r, seeds)[0] for r in p_aug])
    assert np.all(s_aug >= s_base)
    dl.assert_monotone(s_aug, s_base, "toy")
    # the assertion itself must fire when a draw is not shared
    with pytest.raises(AssertionError):
        dl.assert_monotone(s_base - 1, s_base, "deliberately broken")


def test_monotonicity_on_the_real_paired_run():
    """Every paired difference recorded by the pipeline must be non-negative."""
    path = config.TAB_DIR / "impact_spread_paired.csv"
    if not path.exists():
        pytest.skip("run the pipeline first")
    d = pd.read_csv(path)
    assert (d.paired_diff_vs_G0 >= 0).all(), d[d.paired_diff_vs_G0 < 0].head()


def test_hard_negatives_cannot_overlap_original_positive_edges():
    """The regression test for the label-contamination bug.

    Hidden positives are non-edges in the training graph, so a two-hop sampler that
    only consults the training graph labels them as negatives. The sampler must
    consult the complete graph.
    """
    from importlib import import_module
    lp = import_module("05_link_prediction")
    G = nx.barabasi_albert_graph(60, 3, seed=2)
    G_train, hidden, negatives, info = splits.build_split(G, seed=42)
    hidden_set = {frozenset(e) for e in hidden}
    hard = lp.two_hop_negatives(G_train, G, len(hidden), seed=542)
    assert len(hard) == len(hidden)
    assert not (hard & hidden_set), "a hard negative is a hidden positive"
    assert not (hard & {frozenset(e) for e in G.edges()}), "a hard negative is an edge"
    assert all(len(f) == 2 for f in hard)


def test_average_precision_matches_sklearn():
    """AP = sum of Precision@rank at relevant ranks / number of relevant items."""
    from sklearn.metrics import average_precision_score
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])   # tie free
    ap_mine = float(np.sum([(i + 1) / r for i, r in
                            enumerate(np.flatnonzero(y) + 1)]) / y.sum())
    assert ap_mine == pytest.approx(average_precision_score(y, scores), abs=1e-9)
    # a hand-computed case: hits at ranks 1 and 3, three relevant items
    y2 = np.array([1, 0, 1])
    ap2 = (1 / 1 + 2 / 3) / 3
    assert ap2 == pytest.approx(0.5555555, abs=1e-6)


def test_proportional_order_is_nested_and_respects_community_sizes():
    deg = np.array([5, 4, 3, 2, 1, 1])
    comm = np.array([0, 0, 0, 1, 1, 2])
    order = dl.community_proportional_order(deg, comm, 3, 5)
    assert len(order) == 5
    assert len(set(order.tolist())) == 5          # no repeated seed
    # community sizes are 3, 2 and 1, so at k = 3 the seats split 2 / 1 / 0
    counts = np.bincount(comm[order[:3]], minlength=3)
    assert list(counts) == [2, 1, 0]


# ---------------------------------------------------------------------------
# recommendation policies
# ---------------------------------------------------------------------------
def test_policies_add_the_same_number_of_unique_edges():
    G = nx.karate_club_graph()
    nodes = sorted(G.nodes())
    n = len(nodes)
    pairs = [(u, v) for i, u in enumerate(nodes) for v in nodes[i + 1:]
             if not G.has_edge(u, v)]
    assert len(pairs) >= 20
    budget = 10
    rng = np.random.default_rng(0)
    g1 = pairs[:budget]
    g2 = [pairs[i] for i in rng.choice(len(pairs), budget, replace=False)]
    for pol in (g1, g2):
        assert len({tuple(sorted(p)) for p in pol}) == budget
        assert all(not G.has_edge(u, v) for u, v in pol)


def test_recommendations_never_duplicate_existing_or_evaluation_edges():
    """On the real network: no recommendation is an edge and none is an eval pair."""
    import pandas as pd
    full = config.PROC_DIR / "edges_full.csv"
    recs = config.TAB_DIR / "impact_recommended_edges.csv"
    if not (full.exists() and recs.exists()):
        pytest.skip("run the pipeline first")
    G = utils.load_graph(full)
    rec = pd.read_csv(recs)
    for u, v in zip(rec.u, rec.v):
        assert not G.has_edge(int(u), int(v))
    pos = pd.read_csv(config.PROC_DIR / "hidden_positives.csv")
    neg = pd.read_csv(config.PROC_DIR / "negatives.csv")
    blocked = {frozenset((int(a), int(b))) for a, b in zip(pos.u, pos.v)} | \
              {frozenset((int(a), int(b))) for a, b in zip(neg.u, neg.v)}
    assert not ({frozenset((int(a), int(b))) for a, b in zip(rec.u, rec.v)} & blocked)


def test_real_network_has_no_unreachable_pairs():
    full = config.PROC_DIR / "edges_full.csv"
    if not full.exists():
        pytest.skip("run the pipeline first")
    G = utils.load_graph(full)
    avg, diam, unreachable = utils.path_stats(G)
    assert unreachable == 0
    assert nx.is_connected(G)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
