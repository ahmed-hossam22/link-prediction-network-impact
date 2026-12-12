# Changelog

## Revision 4 (12 December 2026)

### Fixed
* **Hard-negative label contamination.** The two-hop sampler excluded training edges but
  not hidden positives, so 563 of 8,823 hard negatives (6.38%) were real positives. The
  sampler now excludes every edge of the complete original graph, and a regression test
  proves the two sets cannot overlap. Corrected two-hop AUCs: Adamic-Adar 0.8694, Common
  Neighbors 0.8616, Jaccard 0.8297, degree product 0.7989.
* **Average precision was normalised twice.** AP is now
  sum(Precision@rank at relevant ranks) / number of relevant items, tested against
  sklearn and against a hand-computed ranking. Adamic-Adar user-level AP: 0.4518.

### Changed
* **G2 relabelled and a real control added.** G2 draws from the Adamic-Adar candidate
  pool, so it is now called the random two-hop-candidate baseline everywhere. A separate
  uniform random non-edge control is reported beside the four scenarios (+79.62 paired
  nodes at k = 10, against +32.46 for G2 and +0.04 for G1).
* **Fixed-partition modularity** added for every scenario next to the recomputed value,
  with the two explained and kept apart.
* **Null-model mixing** checked by swap-count sensitivity (0.25x, 1x, 4x |E|), per-node
  degrees verified, and the p-value of 0.0909 described as above the 5% level.
* **Interpretation corrections** across the report, README, code comments and guide:
  bias direction, AUC and difficulty, structural mixing not echo chambers, brokers not
  articulation points, no threshold claims, denominators not destroyed triangles, the
  diversity policy not between G1 and G2 everywhere, the bridging diagnostic separated
  from G3, the random-policy result scoped to p = 0.05, connected components, and the
  two kinds of plus-or-minus distinguished.
* **Report**: Network vs. platform paragraph restored to Graph Modeling, table headers
  repeat across page breaks, lecture numbering 6/8/9/10 used in banners and logs, real
  revision date, 25 tests cited.
* **Figures**: four-panel G0-G3 comparison on one layout, tighter top-300 drawing with
  non-overlapping labels, readable community legend, neutral titles.


## Revision 3 (13 December 2026) - audit-driven rebuild

### Fixed
* **int8 overflow in the adjacency matrix.** `utils.csr_adjacency()` used `dtype=np.int8`,
  so any pair with more than 127 shared neighbours overflowed and corrupted every
  common-neighbour count downstream. Now `int32`. Common Neighbors Precision@10 moved
  0.2441 -> 0.2511, Jaccard 0.2419 -> 0.2483; Adamic-Adar was unaffected (it works in
  float) and remains the winner.
* **Self-loops were counted but not filtered** in `01_preprocess.py`. Now filtered
  explicitly, with assertions that no self-loop and no duplicate survives.
* **Unreachable-pair count was wrong.** `path_stats` counted the diagonal as unreachable,
  reporting 2,019 pairs for a connected graph. The diagonal is now cleared before the
  count; the real network reports 0. Path length and diameter were never affected. The
  first review of this item had concluded the code was correct; that review was wrong and
  `VALIDATION_REPORT.md` records it.
* **The split was re-derived in two places** and the two copies disagreed once the graph
  build order changed. The rule now lives only in `src/splits.py`.

### Changed
* **Experiment A and Experiment B are separated.** All predictive metrics come from the
  training graph only, with evaluation positives absent from every scoring graph. The
  structural experiment reports no AUC at all; the previous before/after AUC table was
  removed because it mixed the two protocols.
* **Five independent splits** (seeds 42-46) with mean and standard deviation, instead of a
  single split. Added Precision@5 and @20, Recall@10, average precision, user-level hits,
  unique correctly predicted edges, and the same-community share computed on a partition
  detected on the training graph.
* **Hard-negative experiment** added: the same scores against two-hop non-edges, which
  shows how much the uniform-negative AUC is inflated.
* **Null model corrected**: degree-preserving rewiring verified (degree sequence, no
  self-loops, edge count), swaps reported, mean/sd/range of the null, Monte Carlo p-value
  with the (b+1)/(R+1) correction (0.0909, the smallest attainable with ten graphs), and
  the z-score demoted to descriptive.
* **The two mixing comparisons are now separate**: the original partition scored on
  rewired graphs (22.02%) versus each rewired graph's own best partition (25.20%).
* **Wording**: structural assortative mixing, not attribute homophily; a community is not
  called an echo chamber anywhere in the report, the Arabic guide or the figure captions.
* **Four recommendation scenarios** G0 original, G1 standard, G2 random, G3
  diversity-aware with a 50% cross-community quota, all adding exactly 882 unique edges,
  with budget (0.5/1/2%) and quota (0/25/50/75%) sensitivity.
* **Diffusion**: paired Monte Carlo with common random numbers across scenarios, 95% CIs,
  a literal node-by-node implementation kept beside the percolation one and cross-checked
  on toy graphs (including p = 0 and p = 1) and on the real graph.
* **Centrality**: four independent cross-checks (all agree to 1e-13 or better), explicit
  bridge thresholds, articulation points reported separately from brokers, removal measured
  individually and collectively, cached layout validated by a graph checksum.
* **Figures regenerated** with confidence intervals, distinct colours for new internal and
  new cross-community edges, and console images described as rendered execution logs.
* **Report** rebuilt in 13 sections plus an appendix; **Arabic study guide** rebuilt with a
  new closing section on the revision and the new viva questions.
* **Added** `tests/` (21 tests, all passing), `VALIDATION_REPORT.md`,
  `REQUIREMENTS_CHECKLIST.md`, this changelog, and a reproducibility manifest written by
  `run_all.py`.

## Revision 2 (12 December 2026)
* Bridge-node isolation corrected to 59 nodes (was 62: the three removed bridges were
  being counted).
* Distinct edges versus slots separated in the link-prediction accounting: 5,472 distinct
  hidden edges recovered (62.0% recall) rather than "8,185 hidden edges".
* One protocol for the AUC comparison; diversity-aware policy measured rather than argued;
  per-user precision added; SCC/WCC adaptation stated; eigenvector and closeness given
  their own fitted problems; negative-sampler caveat added; p = 0.1 reversal named;
  benchmark timings averaged over five runs; hardcoded timings removed.

## Revision 1 (12 December 2026)
* First complete build: preprocessing, graph model, centrality, Louvain, link prediction,
  Independent Cascade, impact experiment, DOCX/PDF report and Arabic study guide.
