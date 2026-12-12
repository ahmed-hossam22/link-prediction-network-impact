"""One implementation of the 90/10 split, used by every step that needs it.

Keeping this in a single place is deliberate: the split decides which edges are
the answer key, so a second, slightly different copy of the rule would silently
make two steps disagree.

Rule
----
1. A spanning tree of the graph is computed once. Only edges outside that tree
   are candidates for hiding, so removing them can never disconnect the graph.
   Connectivity is therefore guaranteed by construction instead of being retried.
2. `round(10% * |E|)` of the candidates are hidden, chosen by a seeded
   permutation of a *sorted* candidate list (sorted so the result cannot depend
   on the order in which the graph object happened to store its edges).
3. The same number of non-edges of the full network is sampled uniformly as
   negatives, with the same generator, so positives and negatives are balanced.

Sampling bias, stated rather than hidden: protecting the 4,038 spanning-tree
edges removes the edges that are structurally load-bearing, and those are
slightly more likely to be the "weak" ties that hold the graph together. The
hidden set is therefore a mildly biased sample of the edge population, biased
away from bridges. The direction of the resulting bias is not guaranteed. Bridge-like edges are the
hardest ones to predict, so hiding fewer of them can make the evaluation look
better than an unbiased hold-out would; but the protected edges also make the
training graph more informative, which can work the other way. It is stated as an
unresolved bias rather than as a conservative or neutral choice.
"""
import numpy as np
import networkx as nx


def build_split(G, seed, hidden_fraction=0.10):
    rng = np.random.default_rng(seed)
    m = G.number_of_edges()
    n_hide = int(round(hidden_fraction * m))

    tree = nx.bfs_tree(G, source=min(G.nodes()))
    tree_edges = {frozenset(e) for e in tree.edges()}
    candidates = sorted(e for e in G.edges() if frozenset(e) not in tree_edges)
    perm = rng.permutation(len(candidates))
    hidden = [candidates[i] for i in perm[:n_hide]]

    G_train = G.copy()
    G_train.remove_edges_from(hidden)
    if not nx.is_connected(G_train):
        raise AssertionError("hiding non-tree edges disconnected the graph")

    existing = {frozenset(e) for e in G.edges()}
    nodes = np.array(sorted(G.nodes()))
    negatives = set()
    guard = 0
    while len(negatives) < n_hide:
        guard += 1
        if guard > 100 * n_hide:
            raise RuntimeError("negative sampling is not converging")
        a, b = rng.integers(0, len(nodes), 2)
        if a == b:
            continue
        key = frozenset((int(nodes[a]), int(nodes[b])))
        if key in existing or key in negatives:
            continue
        negatives.add(key)

    info = {"n_hide": n_hide, "n_candidates": len(candidates),
            "spanning_tree_edges": len(tree_edges)}
    return G_train, hidden, negatives, info
