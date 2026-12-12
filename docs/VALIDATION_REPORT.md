# Validation report

Revision 4. Everything below was executed on the delivered code, in this
container, on 12-13 December 2026. Where a claim could not be verified it says
so instead of asserting it.

## 1. Defects found in earlier revisions and their status

### 1.1 int8 overflow in the adjacency matrix (fixed)

`src/utils.py: csr_adjacency()` built the ones matrix with `dtype=np.int8`.
Common-neighbour counts are sums of products of that matrix, so any pair sharing
more than 127 neighbours wrapped to a negative or wrong value. With a node of
degree 1,045 this was reachable.

* Fix: `dtype=np.int32`, with a comment explaining why.
* Audit of the other sparse constructions: the open-edge matrix in
  `diffusion_lib.components_from_mask` is used only by `connected_components`
  (no arithmetic); `A_tr + E` in the old impact step is gone; the current impact
  step builds graphs in NetworkX. No int8 accumulator remains anywhere.
* Test: `tests/test_project.py::test_no_overflow_with_more_than_127_common_neighbours`
  builds two nodes with 200 shared neighbours and asserts the count is 200.
  Result: **pass**.
* Effect on results: Common Neighbors Precision@10 moved 0.2441 -> 0.2511 and
  Jaccard 0.2419 -> 0.2483 in the split that was current at the time. Adamic-Adar
  was unaffected because it multiplies the adjacency by the float weight
  1/ln(degree) before the product, which promotes the whole computation to
  float64. Adamic-Adar remains the winner after the fix, on all five splits.

### 1.2 Self-loops counted but not filtered (fixed)

`01_preprocess.py` logged self-loops as removed without filtering them.

* Fix: the edge list is filtered explicitly (`a != b`) before deduplication, and
  three assertions run afterwards: no self-loop survives, no duplicate survives,
  and the filtered row count reconciles.
* Result on this dataset: 0 self-loops and 0 duplicates, so no number moved.

### 1.3 Unreachable-pair count: the first review was wrong (corrected)

The first audit reported that `path_stats` counted diagonal entries as
unreachable pairs, and the first review of that item concluded the code was
correct because it calls `np.fill_diagonal(finite, False)`. **That first review
was wrong and the audit was right.**

The bug is subtler than it looked: `finite` is `np.isfinite(D)`, and `D` has
zeros on the diagonal, so `np.isfinite` is `True` there. Setting
`finite[i, i] = False` therefore *adds* the diagonal to `~finite`, and
`(~finite).sum() // 2` counted every diagonal entry as an unreachable pair. For a
connected graph of 4,039 nodes that is 4,039 // 2 = 2,019, which is exactly the
number the earlier revisions reported. Average path length and diameter were
never affected, because `vals = D[finite]` excludes the diagonal correctly.

* Fix, as specified:

```python
unreachable_mask = ~np.isfinite(D)
np.fill_diagonal(unreachable_mask, False)
unreachable = int(unreachable_mask.sum() // 2)
```

* Tests, with actual output:

| case | expected | got |
| --- | --- | --- |
| `nx.path_graph(5)` | 0 unreachable pairs, avg 2.0, diameter 4 | `(2.0, 4.0, 0)` |
| two components of 3 and 2 nodes | 6 unordered cross-component pairs | `(1.25, 2.0, 6)` |
| `nx.cycle_graph(6)` | 0 | `(1.8, 3.0, 0)` |
| the real ego-Facebook graph | 0 | `0` |

  Also covered by
  `test_unreachable_pairs_on_a_path_graph`, `test_unreachable_pairs_across_components`
  and `test_real_network_has_no_unreachable_pairs`. Result: **all pass**.

## 2. Test suite

`python -m pytest tests -q` -> **25 passed in 5.93s**.

| area | test |
| --- | --- |
| self-loop and duplicate removal | `test_self_loops_and_duplicates_are_removed` |
| connected split, balanced counts, union property | `test_split_keeps_graph_connected_and_balanced` |
| negative correctness | `test_negatives_are_not_edges` |
| split determinism | `test_split_is_deterministic` |
| safe sparse arithmetic above 127 | `test_no_overflow_with_more_than_127_common_neighbours` |
| CN non-negative, Jaccard in [0,1] | `test_common_neighbours_are_non_negative_and_jaccard_in_range` |
| AA finite and non-negative | `test_adamic_adar_is_finite_and_non_negative` |
| CN on a known triangle | `test_common_neighbours_on_a_known_triangle` |
| Precision@K | `test_precision_at_k` |
| community coverage | `test_community_coverage_counts_distinct_communities` |
| modularity of a known partition | `test_modularity_of_a_perfect_partition` |
| degree-preserving rewiring | `test_rewiring_preserves_degrees` |
| unreachable pairs, connected and disconnected | three path tests above |
| IC edge cases (p = 0, p = 1) | `test_ic_edge_cases` |
| paired diffusion difference | `test_paired_difference_is_paired` |
| common random numbers reuse draws | `test_common_random_numbers_reuse_the_same_draws` |
| proportional seed order | `test_proportional_order_is_nested_and_respects_community_sizes` |
| policy budgets | `test_policies_add_the_same_number_of_unique_edges` |
| no existing or evaluation edge among recommendations | `test_recommendations_never_duplicate_existing_or_evaluation_edges` |

Two tests failed on their first run and both failures were my test expectations,
not the code: I asserted `CN(1,2) == 2` on a graph where the correct answer is 1,
and I asserted a seed-order set that ignored the largest community correctly
receiving a second seat at k = 3. Both tests were corrected to state the right
expectation; the implementations were not changed.

## 3. Cross-checks against independent implementations

Run inside `03_centrality.py`, printed in the log, maximum absolute difference
over all 4,039 nodes:

| measure | independent computation | max abs difference |
| --- | --- | --- |
| degree | `deg/(n-1)` rebuilt from the edge list | 5.55e-17 |
| closeness | `(n-1)/sum(d)` from a scipy all-pairs BFS | 0.00e+00 |
| eigenvector | 300 plain power iterations of the adjacency matrix | 9.34e-08 |
| betweenness | my own Brandes over 40 sources vs `betweenness_centrality_subset` | 2.27e-13 |

The betweenness comparison needed one calibration: NetworkX halves subset
betweenness on undirected graphs, so the comparison divides my accumulator by 2.
That was verified on `path_graph(5)`, `cycle_graph(6)`, `petersen_graph()` and a
two-component graph, where the ratio was exactly 2.000 in every case.

## 4. Statistical checks

* Null model: 10 degree-preserving rewired graphs, `double_edge_swap`, 88,234
  swaps each, each verified to preserve the exact degree sequence, to have no
  self-loops and to keep the edge count. Real Q = 0.8347, null 0.1150 +- 0.0013,
  range 0.1128 to 0.1171, Monte Carlo p = (0+1)/(10+1) = **0.0909**. That is the
  smallest attainable value with ten graphs and the report says so.
* Diffusion: 200 runs per point, 95% CIs reported, and every cross-strategy
  comparison is paired with common random numbers.
* Policy comparison: each scenario adds exactly 882 unique edges, asserted in
  code, and the diffusion comparison shares the open/closed draw on the original
  edges across scenarios.

## 5. Not verified, and stated as such

* No formal power-law test was run. The degree distribution is described as
  heavy-tailed; the log-binned slope (-1.44) is reported as descriptive.
* No temporal split is possible with this dataset (single snapshot, no
  timestamps), so link prediction is evaluated on a random hold-out.
* The report now uses the reviewer's 13-section list verbatim (see section 6
  below). Reproducibility moved into the conclusion as subsection 12.2, so the
  section count stays at 13.
* The diversity quota is evaluated at 0, 25, 50 and 75 percent, not optimised.
* The report's PDF depends on LibreOffice being installed; if the conversion
  fails the DOCX is still written and the failure is logged.


## 6. Report structure (reviewer's list, verbatim)

1. Introduction and central research question
2. Dataset description
3. Preprocessing
4. Graph modeling
5. Centrality analysis
6. Community detection
7. Link prediction
8. Information diffusion
9. Network impact across all policies
10. Results and interpretation
11. Limitations
12. Conclusion
13. References

An appendix of supplementary tables follows section 13.

## 7. Paired diffusion: monotonicity

The reviewer's argument is correct: under Independent Cascade, if the augmented
graph contains every edge of the base graph, the initial seeds are identical, p is
identical and every shared edge receives the same activation draw, then the open
edge set of the augmented graph is a superset of the base one, reachability can
only grow, and the per-trial paired spread difference must be >= 0.

Conditions verified in the code:

* identical initial seed sets: the seed orderings are computed once from the
  original graph and passed unchanged to every scenario;
* identical p: one value per experiment, reused across scenarios;
* shared draws: `Realizations` draws one open/closed pattern per run for the
  original edge list and reuses it for every scenario, drawing independently only
  for the edges a scenario adds;
* no original edge removed: every scenario is `G0` plus edges;
* edge-id alignment: the added edges are appended to the end of the edge array in
  the same order their draws are generated.

Enforcement: `diffusion_lib.assert_monotone` runs on every paired trial, for every
strategy, every k and every p, and raises with the count and worst case if it
fails. Test `test_adding_edges_can_only_increase_the_spread` checks the property
on a toy graph and also checks that the assertion fires when it is deliberately
broken; `test_monotonicity_on_the_real_paired_run` re-reads the pipeline's own
paired table and asserts no recorded difference is negative.

**Correction of the record.** The "-1.1" quoted in the previous message was my
error, not a pipeline result: I carried it over from the earlier revision, where
each scenario drew its own independent activation pattern. In that earlier setup
the comparison was the independent-draw comparison and negative differences were
possible. In the current fixed-seed paired setup every one of the 264 recorded
paired differences is >= 0. The corrected numbers at k = 10, p = 0.05, seeds = top
degree are:

| scenario | mean spread | 95% CI half-width | paired diff vs G0 | paired CI half-width |
| --- | --- | --- | --- | --- |
| G0 | 2156.36 | 6.42 | 0 | 0 |
| G1 standard | 2156.41 | 6.42 | +0.04 | 0.03 |
| G2 random | 2188.82 | 6.52 | +32.45 | 1.76 |
| G3 diversity (50%) | 2157.43 | 6.43 | +1.06 | 0.22 |

Estimator, stated everywhere it appears: every "+-" in this project is the
half-width of a 95% confidence interval of the mean, computed as
1.96 * sd / sqrt(200) over the Monte Carlo runs, and for paired differences as
1.96 * sd(differences) / sqrt(200). It is not a standard deviation and not a
standard error.

No "recomputed-seed on the augmented graph" comparison is reported anywhere: that
would be a different experiment and it is not run.

## 8. Reproducibility manifest

`outputs/reproducibility_manifest.json` was produced by a real clean run: the
`outputs/` and `data/processed/` directories were deleted first, then
`run_all.py --steps ...` executed every phase in order in one session, merging each
segment into one manifest. No phase in the delivered manifest was copied from an
earlier build.

Contents of the delivered manifest:

* run id `2026-12-12T17:13:06`, 5 segments, `clean_run: true`, `all_phases_ok: true`,
  no missing phase;
* 9 of 9 phases, each with status and runtime: 00_download_data.py (0.2 s),
  01_preprocess.py (3.0 s), 02_graph_model.py (12.0 s), 02b_layout.py (37.1 s),
  03_centrality.py (100.6 s), 04_communities.py (64.9 s), 05_link_prediction.py
  (44.9 s), 06_diffusion.py (2.6 s), 07_impact.py (79.8 s);
* the five segments in order: 00,01,02,02b (52.9 s); 03 (101.2 s); 04 (65.7 s);
  05,06 (48.0 s); 07 (80.3 s);
* dataset SHA-256 `f41c026ed8af3cc3359f1ca5573d0605fb09ae0eefa34544b820fd8c6e2ef296`;
* 22 parameters, library versions (python 3.10.12, numpy 2.2.6, pandas 2.3.3,
  scipy 1.15.3, networkx 3.4.2, scikit-learn 1.7.2, matplotlib 3.10.9), and the
  external dependencies (LibreOffice, an Arabic font, pytest).

The manifest does not claim that a rerun is identical in every byte. Across two
full clean runs, 28 of the 30 table files came out byte-identical; the two that
differed hold measured timings only (`adjacency_repr_comparison.csv`, and the
`mem_csr_mb` reading in `summary_02_graph_model.json`). Every scientific number was
reproduced exactly, which is what the report's tables and the study guide's data
inputs depend on.

## 9. Revision 4 corrections

### 9.1 Hard-negative label contamination (fixed)

`two_hop_negatives()` excluded training edges but not hidden positives. Hidden
positives are non-edges in the training graph, so a sampler that only consults the
training graph labelled real positives as negatives: with seed 542, 563 of the
8,823 "negatives" were hidden positives, about 6.38% wrong labels, which flattered
the two-hop AUC.

* Fix: a candidate is accepted only if it is not an edge of the COMPLETE original
  graph (which contains the hidden positives), not a self-loop, unique, and exactly
  two hops apart in the training graph. The full graph is used for label validation
  only; every score is still computed on the training graph.
* Regression test: `test_hard_negatives_cannot_overlap_original_positive_edges`.
* Corrected results (my own run, not the reviewer's): Adamic-Adar 0.8694, Common
  Neighbors 0.8616, Jaccard 0.8297, degree product 0.7989, random 0.4976. The
  ordering is unchanged and the gap to the baselines is much narrower than the
  contaminated run suggested.
* Documented limitation: the sampler is a random walk u -> v -> w, so a pair with
  many common neighbours has more length-2 paths and is more likely to be drawn.
  It is not a uniform sample over valid two-hop non-edges, and the report says so.

### 9.2 Average precision double normalisation (fixed)

`user_average_precision` averaged the precision at relevant ranks and then divided
by the number of relevant items again. Corrected to
AP = sum(Precision@rank at relevant ranks) / number of relevant items.
Tests: `test_average_precision_matches_sklearn` compares against
`sklearn.metrics.average_precision_score` on a tie-free example and against a
hand-computed case (hits at ranks 1 and 3 of three relevant items -> 0.5556).
Adamic-Adar user-level AP is 0.4518 (it was 0.1756 with the double normalisation).
ROC-AUC and Precision@K were not touched.

### 9.3 The random policy was not uniform (relabelled, and a real control added)

G2 draws from the Adamic-Adar candidate pool (1,356,586 pairs out of 8,066,507
non-edges), so every one of its 882 edges already shares a neighbour. It is now
labelled "random two-hop-candidate baseline" everywhere, and a separate uniform
random non-edge control is reported beside the four scenarios, with the same
budget, the same fixed seeds and the same paired protocol. The control crosses a
community boundary 797 times out of 882, against 457 for G2, and moves paired
spread at k = 10 by +79.62 nodes against +32.46 for G2 and +0.04 for G1. G2 is
never described as connecting distant nodes.

### 9.4 Fixed-partition modularity (added)

Every scenario now reports `fixed_partition_modularity`,
`fixed_partition_internal_edge_share` and `fixed_partition_cross_edge_share`
against the original partition, alongside the recomputed Louvain values. The
recomputed number moves if the graph or the partition changes; the fixed one moves
only if the graph does. Values: fixed-partition modularity G0 0.834731,
G1 0.833755, G2 0.830483, G3 0.829267, uniform 0.826831; recomputed G0 0.834731,
G1 0.833553, G2 0.830694, G3 0.830843, uniform 0.827032. These reproduce the
reviewer's reference values.

### 9.5 Null-model mixing (checked, not assumed)

A swap-count sensitivity check was added: 0.25x, 1x and 4x |E| swaps give null
Q = 0.48225, 0.11495 and 0.11359. A quarter of a swap per edge is not mixed at all,
which is why the check matters; from one to four swaps per edge the null moves by
0.0014 against a gap of 0.7205 to the real graph. Convergence is not proved, only
this sensitivity check, and the report says so. Every rewired graph is verified to
keep each node's degree exactly (`dict(H.degree()) == dict(G.degree())`), not just
the sorted sequence. The Monte Carlo p-value of 0.0909 is above 0.05, so the report
explicitly says the experiment cannot establish significance at the 5% level; what
it establishes is that the null never comes close.

### 9.6 Interpretation corrections applied

Spanning-tree protection is reported as an unresolved bias whose direction is not
guaranteed, never as conservative or neutral. AUC is described as driven by
difficulty, not by the number of negatives. Structural concentration is called
structural mixing, not echo chambers, shared belief or attribute homophily. High
betweenness is separated from articulation points, and the report states that node
860 alone does not disconnect the network. No epidemic threshold is claimed. The
tail slope is descriptive only. Random edges are described as raising the degree
denominators, not as destroying triangles. The diversity policy is not claimed to
sit between G1 and G2 on every metric. The bridging-only experiment is labelled a
diagnostic, not a simulation of G3. The random policy's larger spread is scoped to
p = 0.05, k = 10. "Connected components", not "weakly connected", for an undirected
graph. Across-split standard deviations and Monte Carlo confidence-interval
half-widths are distinguished explicitly, with a caution about normal-approximation
intervals on small skewed paired differences.
