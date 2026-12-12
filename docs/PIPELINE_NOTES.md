# Link Prediction and Network Impact

Social Informatics course project. One network, six steps, one question:

> Does a recommender that predicts links well also change the structure of the
> network and how far information spreads through it?

**Dataset:** `ego-Facebook` from the Stanford SNAP collection. Undirected
friendship network, 4,039 nodes, 88,234 edges.

## One command

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the ten scripts in order and writes every table, figure, log,
the DOCX/PDF report and the Arabic study guide, then a reproducibility manifest
(`outputs/reproducibility_manifest.json`) with the dataset checksum, library
versions, seeds, parameters, per-phase status and runtime. Every stochastic step
is seeded. Exact betweenness centrality is the only step that takes minutes;
everything else takes seconds.

External dependencies beyond pip: LibreOffice headless for the DOCX -> PDF
conversion, and an Arabic-capable font for the study guide. If LibreOffice is
missing the DOCX is still written and the failure is logged.

Unit tests: `python -m pytest tests -q` (25 tests).

## The delivered run

The manifest in `outputs/reproducibility_manifest.json` comes from a real clean
run: the first segment started with no `outputs/tables/*.csv` and an empty
`data/processed/`. It records run id `2026-12-12T17:13:06`, 5 segments, 9 of 9
phases with status and runtime, no missing phase, `clean_run: true` and
`all_phases_ok: true`. Running it again reproduces every table byte for byte
except the two files that store measured timings
(`adjacency_repr_comparison.csv` and the memory reading in
`summary_02_graph_model.json`), which vary with the machine.

## Layout

```
data/raw/            facebook_combined.txt          (downloaded by 00)
data/processed/      cleaned edge lists, the 90/10 split, negatives,
                     communities, the cached spring layout
src/                 00_download_data.py   acquire the network
                     01_preprocess.py      cleaning, split, negatives
                     02_graph_model.py     Step 1
                     03_centrality.py      Step 2
                     04_communities.py     Step 3
                     05_link_prediction.py Step 4
                     06_diffusion.py       Step 5
                     07_impact.py          Step 6
                     08_report.py          DOCX + PDF report
                     09_study_guide.py     Arabic study guide
                     config.py utils.py diffusion_lib.py
                     study_content_a|b|c.py
outputs/tables/      every table as CSV, plus one JSON summary per step
outputs/figures/     every figure as PNG (and the console screenshots)
outputs/logs/        the real console output of each step
report/              the report (DOCX + PDF) and the Arabic guide
run_all.py           the whole pipeline
```

## What each step produces

| Step | Method | Main outputs |
| --- | --- | --- |
| 1 | NetworkX graph, adjacency list vs CSR | `network_stats.csv`, `adjacency_repr_comparison.csv`, `fig01_degree_distribution.png` |
| 2 | degree, betweenness, closeness, eigenvector | `centrality_top10.csv`, `centrality_all.csv`, `centrality_rank_correlation.csv`, `bridge_nodes.csv`, `fig02_top_centrality_network.png`, `fig02b_top300_subgraph.png` |
| 3 | Louvain + 10 degree-preserving rewired graphs | `community_sizes.csv`, `modularity_vs_rewired.csv`, `community_mixing_sensitivity.csv`, `community_porosity.csv`, `fig03_communities_network.png` |
| 4 | Common Neighbors, Jaccard, Adamic-Adar, degree product, random | `link_prediction_results.csv` (Main split), `link_prediction_splits.csv` (five splits), `link_prediction_hard_negatives.csv`, `link_prediction_diversity.csv`, `fig04_auc_comparison.png`, `fig04b_roc_curves.png`, `fig04c_hard_negatives.png` |
| 5 | Independent Cascade, 4 seed strategies, 200 runs | `diffusion_expected_spread.csv`, `diffusion_k10.csv`, `diffusion_paired.csv`, `diffusion_crosscheck.csv`, `fig05_expected_spread_vs_k.png`, `fig05b_communities_reached_vs_k.png` |
| 6 | add the top 1% of recommended edges, four scenarios plus a uniform control | `impact_scenarios.csv` (all metrics, fixed and recomputed modularity), `impact_spread_paired.csv`, `impact_sensitivity_budget.csv`, `impact_sensitivity_quota.csv`, `impact_recommended_edges.csv`, `fig06_network_before_after.png` (G0-G3, four panels), `fig06b_spread_scenarios.png`, `fig06c_quota_sensitivity.png` |

## Headline results (revision 4)

| | |
| --- | --- |
| Network | 4,039 nodes, 88,234 edges, density 0.0108, average degree 43.7 |
| Clustering | 0.6055, 56x the random expectation; average path 3.69, diameter 8 |
| Communities | 14, Q = 0.8347; null Q 0.1150 +- 0.0013 over 10 rewired graphs; Monte Carlo p = 0.0909 |
| Mixing | 96.15% of edges internal; original partition on rewired graphs 22.02%; rewired own partitions 25.20% |
| Link prediction (mean +- sd over 5 splits) | Adamic-Adar AUC 0.9950 +- 0.0003, Precision@10 0.2540 +- 0.0031, Recall@10 0.5457 +- 0.0050 |
| Main split only (seed 42) | Adamic-Adar AUC 0.9953, Precision@10 0.2565, Recall@10 0.5489 |
| Unique edges recovered (Main split) | 5,558 of 8,823 (63.0% recall), 98.63% of them inside one community |
| Hard negatives (two-hop non-edges) | Adamic-Adar AUC 0.8694, Common Neighbors 0.8616, Jaccard 0.8297, degree product 0.7989 |
| Diffusion at p = 0.05, k = 10 | 2,156 nodes (top degree) vs 2,053 (random); at p = 0.01, 302 vs 109 |
| Paired spread, p = 0.05, k = 10 | G1 +0.04, G3 +1.06, G2 +32.45, uniform random non-edges +79.62 nodes (at p = 0.01: G1 +12.28 against a G0 base of 302.32) |
| Experiment B, 882 edges | G1: transitivity +4.32%, clustering +0.43%, fixed-partition modularity 0.8347 -> 0.8338 |
| Policies | G1 top Adamic-Adar, G2 random two-hop candidate (restricted, labelled as such), G3 diversity quota 50%, plus a uniform random non-edge control |
| Diversity policy | 50% quota: 441 cross-community edges; fixed-partition modularity 0.8293 vs 0.8347 for G0 |
| Bridging-only diagnostic | a list restricted to cross-community pairs scores Precision@10 0.0087 against 0.2548 for a same-community list; this is not a measurement of the G3 policy's precision |

## Documents

* `report/Link_Prediction_and_Network_Impact_FINAL_Report.docx` and `.pdf` - the
  submitted report, 49 pages: cover, team table, executive summary, contents, list
  of figures, list of tables, the 13 sections, and three appendices (supplementary
  tables, the full console logs, configuration and seeds). 19 figures and 29
  tables, each captioned and numbered from the section it sits in, and a rendered
execution log for every phase.
* `report/شرح_المشروع_بالعربي_Link_Prediction.docx` and `.pdf` - the Egyptian
  colloquial study guide for the discussion.
* `VALIDATION_REPORT.md` - what was tested, the actual test output, and what was
  not verified.
* `REQUIREMENTS_CHECKLIST.md` - every proposal requirement mapped to its code,
  output and status.
* `CHANGELOG.md` - what changed in each revision and why.

## Assumptions where the proposal left a detail open

* Edges added in the structural experiment: **1% of |E| = 882**, a design
  assumption for the experiment, with sensitivity at 0.5% and 2%.
* Precision measure: **Precision@10**, plus Precision@5/@20, Recall@10 and average
  precision, and the literal per-user precision.
* Diffusion is **run, not skipped**: p = 0.05 with 0.01 and 0.10, 200 runs, k = 1..20.
* Steps 1, 2, 3, 5 and the structural experiment analyse the **complete** network;
  every predictive metric in experiment A uses the **training graph only**.
* Hidden edges are drawn only from **non-spanning-tree** edges; the resulting bias
  is stated in the report and in `src/splits.py` as a potentially optimistic bias
  whose size is unknown.
* The uniform random non-edge control draws from the network's non-edges minus the
  canonical evaluation negatives of step 4, so it is uniform over the remaining
  pairs, not over every non-edge without exception.
* Independent Cascade is implemented as **bond percolation** (equivalent on an
  undirected graph) and verified against a literal node-by-node implementation.

## Note on the lecture numbering

The student's own lecture files are one ahead of the proposal: Link Prediction = 6,
Graph Theory = 8, Network Analysis / centrality = 9, Community Detection = 10.
