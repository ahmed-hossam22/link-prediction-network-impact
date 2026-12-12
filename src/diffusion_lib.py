"""Independent Cascade on an undirected network, in two implementations.

1. `percolation` - the fast one.
   On an undirected network the Independent Cascade process is exactly bond
   percolation: give every edge one Bernoulli draw (open with probability p,
   closed otherwise) and the set of nodes a seed set activates is the connected
   component of the open-edge subgraph that contains the seeds. Proof sketch:
   IC makes one independent attempt per edge per direction; on an undirected edge
   used in both directions with the same probability, the event "the edge ever
   transmits" is a single Bernoulli(p), and activation is reachability over the
   open edges, which is connectivity. Drawing one open/closed pattern per run and
   reading components off it is therefore the same experiment, and it costs
   milliseconds instead of seconds.

2. `cascade_direct` - the literal one.
   The textbook loop: queue of newly activated nodes, one fresh Bernoulli attempt
   per neighbour. Used to verify (1) on toy graphs and on samples of the real
   graph, and kept in the repository so the shortcut is auditable.

Common random numbers
---------------------
`Realizations` draws the open/closed pattern for the *original* edge list once
per run and keeps it. Every scenario then reuses those draws for the edges it
shares with the original graph and draws separately only for the edges it adds,
so a paired comparison between two scenarios isolates the effect of the added
edges rather than the effect of a different random seed.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------------------
# Literal implementation
# ---------------------------------------------------------------------------
def cascade_direct(neighbors, seeds, p, rng):
    """Node-by-node Independent Cascade. Returns the set of activated nodes."""
    active = set(int(s) for s in seeds)
    frontier = list(active)
    while frontier:
        nxt = []
        for u in frontier:
            for v in neighbors[u]:
                if v not in active and rng.random() < p:
                    active.add(v)
                    nxt.append(v)
        frontier = nxt
    return active


def neighbors_of(edges, n):
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[int(u)].append(int(v))
        nb[int(v)].append(int(u))
    return nb


# ---------------------------------------------------------------------------
# Fast implementation
# ---------------------------------------------------------------------------
def components_from_mask(edges, mask, n):
    e = edges[mask]
    if len(e):
        A = csr_matrix((np.ones(len(e), dtype=np.int32), (e[:, 0], e[:, 1])), shape=(n, n))
    else:
        A = csr_matrix((n, n), dtype=np.int32)
    ncomp, labels = connected_components(A, directed=False)
    return labels, np.bincount(labels, minlength=ncomp), ncomp


class Realizations:
    """Open/closed patterns for the original edges, reusable across scenarios."""

    def __init__(self, edges, n, p, runs, seed, comm=None, n_comm=None):
        rng = np.random.default_rng(seed)
        self.p = p
        self.edges = edges
        self.n = n
        self.runs = runs
        self.draws = rng.random((runs, len(edges))) < p
        self.rng = rng
        self.comm = comm
        self.n_comm = n_comm
        self._cache = {}

    def pattern(self, new_edges=None, key=None):
        """Yield (labels, sizes, ncomp, comp_comm) for every run."""
        if key is not None and key in self._cache:
            return self._cache[key]
        out = []
        for r in range(self.runs):
            mask = self.draws[r].copy()
            if new_edges is not None and len(new_edges):
                extra = self.rng.random(len(new_edges)) < self.p
                e_all = np.vstack([self.edges, np.asarray(new_edges)])
                mask = np.r_[mask, extra]
            else:
                e_all = self.edges
            labels, sizes, ncomp = components_from_mask(e_all, mask, self.n)
            rec = {"labels": labels, "sizes": sizes, "ncomp": ncomp}
            if self.comm is not None:
                touched = np.zeros((ncomp, self.n_comm), dtype=bool)
                touched[labels, self.comm] = True
                rec["comp_comm"] = touched
            out.append(rec)
        if key is not None:
            self._cache[key] = out
        return out


def spread_of_seeds(rec, seeds):
    """Cascade size (seeds count as activated) and number of communities reached."""
    comps = np.unique(rec["labels"][seeds])
    spread = int(rec["sizes"][comps].sum())
    reached = int(rec["comp_comm"][comps].any(axis=0).sum()) if "comp_comm" in rec else 0
    return spread, reached


def evaluate(patterns, orders, k_max, n_comm, random_perms=None):
    """Per-run spreads for every strategy and k, so paired tests are possible.

    Returns {(strategy, k): {"spread": np.array, "reached": np.array}}.
    """
    out = {}
    for strat, order in orders.items():
        for k in range(1, k_max + 1):
            spreads, reaches = [], []
            for i, rec in enumerate(patterns):
                seeds = order[:k]
                s, r = spread_of_seeds(rec, seeds)
                spreads.append(s)
                reaches.append(r)
            out[(strat, k)] = {"spread": np.array(spreads), "reached": np.array(reaches)}
    if random_perms is not None:
        for k in range(1, k_max + 1):
            spreads, reaches = [], []
            for i, rec in enumerate(patterns):
                s, r = spread_of_seeds(rec, random_perms[i][:k])
                spreads.append(s)
                reaches.append(r)
            out[("random", k)] = {"spread": np.array(spreads), "reached": np.array(reaches)}
    return out


def summarise(arrays, n_comm, runs):
    """Mean, sd and the half-width of the 95% CI of the mean.

    The estimator is the normal approximation 1.96 * sd / sqrt(runs) over the
    Monte Carlo runs: this is a confidence-interval half-width, not a standard
    deviation and not a standard error.
    """
    s = arrays["spread"].astype(float)
    r = arrays["reached"].astype(float) / n_comm
    half = 1.96 * s.std(ddof=1) / np.sqrt(runs) if runs > 1 else 0.0
    half_r = 1.96 * r.std(ddof=1) / np.sqrt(runs) if runs > 1 else 0.0
    return {"mean": float(s.mean()), "sd": float(s.std(ddof=1)), "ci": float(half),
            "coverage": float(r.mean()), "coverage_ci": float(half_r)}


def assert_monotone(spread_aug, spread_base, label=""):
    """Adding edges to a graph with fixed seeds and shared draws can only help.

    Under Independent Cascade, if the augmented graph contains every edge of the
    base graph, the seeds are identical, p is identical and every shared edge gets
    the same activation draw, then the open-edge set of the augmented graph is a
    superset of the base one. Reachability can only grow, so the activated set is
    a superset and the per-trial spread difference is >= 0. A negative difference
    means one of those four conditions is broken.
    """
    diff = np.asarray(spread_aug, dtype=float) - np.asarray(spread_base, dtype=float)
    bad = np.flatnonzero(diff < 0)
    if len(bad):
        raise AssertionError(
            f"monotonicity violated for {label}: {len(bad)} trial(s), worst "
            f"{diff[bad].min():.1f}. Check identical seeds, identical p, shared draws "
            f"for shared edges, and that no original edge was removed.")
    return diff


def paired_difference(a, b):
    """Mean of the per-run differences a - b, with the half-width of its 95% CI.

    Common random numbers: the two arrays are the same runs, so the difference is
    paired. The interval is 1.96 * sd(differences) / sqrt(runs), the normal
    approximation to the 95% CI of the mean paired difference.
    """
    d = a.astype(float) - b.astype(float)
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return {"mean": float(d.mean()), "ci": float(half),
            "significant": bool(abs(d.mean()) > half and len(d) > 1)}


# ---------------------------------------------------------------------------
# Seed orderings
# ---------------------------------------------------------------------------
def degree_order(deg):
    return np.argsort(-deg, kind="stable")


def betweenness_order(btw):
    return np.argsort(-btw, kind="stable")


def community_proportional_order(deg, comm, n_comm, k_max):
    """Nested proportional allocation of seed seats to communities.

    For a target k the number of seats a community should hold is
    k * (size of the community) / (number of nodes). The rule below picks, for
    every position in the sequence, the community whose deficit against that
    target is largest, and gives the seat to its highest-degree unseeded member.

    Consequence for small k: when k is below the number of communities the
    deficits are all fractional and the seats go to the k largest communities
    first, one each, so the strategy spreads out instead of piling up.
    For large k every community holds at least its integer share, and the
    remainder goes to the largest communities, so the allocation converges to
    strict proportionality. The sequence is nested: the prefix of length k is a
    valid proportional allocation for that k, which is what makes the curve
    against k comparable across k.
    """
    sizes = np.bincount(comm, minlength=n_comm)
    share = sizes / sizes.sum()
    members = {c: [] for c in range(n_comm)}
    for node in np.argsort(-deg, kind="stable"):
        members[int(comm[node])].append(int(node))
    assigned = np.zeros(n_comm, dtype=int)
    seq = []
    for i in range(1, k_max + 1):
        deficit = share * i - assigned
        chosen = None
        for c in np.argsort(-deficit, kind="stable"):
            c = int(c)
            if assigned[c] < len(members[c]):
                chosen = c
                break
        if chosen is None:
            break
        seq.append(members[chosen][assigned[chosen]])
        assigned[chosen] += 1
    return np.array(seq)
