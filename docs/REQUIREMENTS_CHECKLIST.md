# Requirements checklist

Every requirement in the proposal, mapped to where it is implemented, where its
output lives, and whether it was verified. Status values: **done** (implemented
and checked), **partial** (implemented with a stated limitation).

| # | Requirement (proposal) | Implementation | Output | Status |
| --- | --- | --- | --- | --- |
| 1 | Analyse one small SNAP network (1,000-12,000 nodes) | `01_preprocess.py` | `data/raw/facebook_combined.txt`, `summary_01_preprocess.json` | done: 4,039 nodes, 88,234 edges |
| 2 | Remove self-loops and duplicate edges | `01_preprocess.py` explicit filter + assertions | log, `summary_01_preprocess.json` | done |
| 3 | Keep the largest weakly connected component | `01_preprocess.py` | log | done (1 component, nothing dropped) |
| 4 | Keep edge direction for directed graphs | not applicable, undirected | Section 3 of the report | done (stated) |
| 5 | Hide 10% of edges as positives, keeping the graph connected | `src/splits.py` (non-spanning-tree edges) | `data/processed/splits/` | done, plus the sampling bias explained |
| 6 | Sample an equal number of non-edges as negatives, fixed seed | `src/splits.py` | `negatives_<seed>.csv` | done |
| 7 | Build G = (V, E) with NetworkX; compare adjacency list with sparse matrix | `02_graph_model.py` | `adjacency_repr_comparison.csv` | done |
| 8 | Degree (in and out for directed) | `02_graph_model.py`, `03_centrality.py` | `network_stats.csv`, `centrality_all.csv` | done (undirected: single degree, stated) |
| 9 | Table of network statistics | `02_graph_model.py` | `network_stats.csv` | done |
| 10 | Degree distribution plot with a one-sentence interpretation | `02_graph_model.py` | `fig01_degree_distribution.png` | done |
| 11 | "Network vs. platform" paragraph | report Section 3 | report | done |
| 12 | Degree, betweenness, closeness, eigenvector centrality | `03_centrality.py` | `centrality_all.csv` | done, cross-checked against independent implementations |
| 13 | Compare the measures: what each captures and which problem it fits | report Section 4 | report | done |
| 14 | Choose a measure, justify with top-10 tables and correlations, revisit in Step 5 | report Sections 4 and 7 | report | done |
| 15 | Top-10 table per measure and a rank-correlation matrix | `03_centrality.py` | `centrality_top10.csv`, `centrality_rank_correlation.csv` | done |
| 16 | Three bridge nodes (high betweenness, low degree) with a sentence each | `03_centrality.py` | `bridge_nodes.csv` | done, with explicit thresholds and articulation-point distinction |
| 17 | Drawing with the top-10 of the chosen measure larger and coloured, optionally a second measure beside it | `03_centrality.py` | `fig02_top_centrality_network.png` (degree left, betweenness right) | done |
| 18 | For n > 2,000, draw the 300 highest-degree nodes or a sampled subgraph | `03_centrality.py` | `fig02b_top300_subgraph.png` | done |
| 19 | Decision paragraph (4-5 sentences) | report Section 4 | report | done |
| 20 | Louvain: greedy moves, aggregation, until Q stops improving | `04_communities.py` (`networkx.louvain_communities`) | `community_sizes.csv` | done |
| 21 | Significance check against 10 degree-preserving rewired graphs | `04_communities.py`, verified degree sequence, swaps counted | `modularity_vs_rewired.csv` | done, with Monte Carlo p-value |
| 22 | NMI against ground truth if available (email-Eu-core) | not applicable to ego-Facebook | report Section 10 | done (stated) |
| 23 | Homophily check: internal edge share vs rewired graphs | `04_communities.py`, two comparisons kept separate | `modularity_vs_rewired.csv`, `community_porosity.csv` | done, labelled structural assortative mixing |
| 24 | Partition, Q, community size table | `04_communities.py` | `community_sizes.csv`, `data/processed/communities.csv` | done |
| 25 | Community-coloured drawing on the same layout as Step 2 | `04_communities.py` (cached layout, checksum verified) | `fig03_communities_network.png` | done |
| 26 | Paragraph on echo chambers vs porous | report Section 5 | report | done, with the wording corrected to structural mixing |
| 27 | Common Neighbors, Jaccard, Adamic-Adar | `05_link_prediction.py` | `link_prediction_results.csv` | done |
| 28 | Baselines: random scores, product of degrees | `05_link_prediction.py` | same table | done |
| 29 | AUC against sampled negatives, Precision averaged over users with a hidden edge | `05_link_prediction.py` (AUC, P@5/10/20, recall@10, AP, per-user) | `link_prediction_results.csv`, `link_prediction_splits.csv` | done |
| 30 | Results table with AUC and Precision per score and baseline | `05_link_prediction.py` | `link_prediction_results.csv` | done |
| 31 | Paragraph on which score wins and why, using clustering and communities | report Section 6 | report | done |
| 32 | Share of correctly predicted edges inside the same community | `05_link_prediction.py` (training-graph partition) | `summary_05_link_prediction.json` | done |
| 33 | Independent Cascade, p = 0.05 plus 0.01 and 0.1 sensitivity | `06_diffusion.py` | `diffusion_expected_spread.csv` | done |
| 34 | Direction assumption stated | report Section 7, log | report | done |
| 35 | Seed strategies: top degree, top betweenness, proportional per community, random | `06_diffusion.py`, `diffusion_lib.community_proportional_order` | `diffusion_k10.csv` | done |
| 36 | Monte Carlo average over 200 runs | `06_diffusion.py` | all diffusion tables | done, with 95% CIs and paired tests |
| 37 | Record expected activated nodes and share of communities reached | `06_diffusion.py` | `diffusion_expected_spread.csv` | done |
| 38 | Plot of expected spread against k = 1..20, one line per strategy | `06_diffusion.py` | `fig05_expected_spread_vs_k.png` | done |
| 39 | Table of expected spread and community share at k = 10 | `06_diffusion.py` | `diffusion_k10.csv` | done for all three probabilities |
| 40 | Paragraph on the best strategy and how communities help or limit | report Section 7 | report | done, including the p = 0.10 reversal |
| 41 | Paragraph answering the central question (strengthen, concentrate, spread, diversity policy) | report Section 9 | report | done, with the diversity policy measured |
| 42 | Tools: pandas, NumPy, NetworkX, Louvain, scikit-learn for AUC, Matplotlib | `requirements.txt` | - | done |
| 43 | Report with screenshots of each step's output and interpretations | `08_report.py` (rendered execution logs, 13 sections + appendix) | `report/*.docx`, `report/*.pdf` | done |

## Additions beyond the proposal

These were requested by the audit and are implemented and verified.

| Item | Where | Status |
| --- | --- | --- |
| int32 adjacency (overflow fix) | `utils.csr_adjacency` | done, tested |
| Five independent splits with mean and sd | `src/splits.py`, `05_link_prediction.py` | done |
| Precision@5 and @20, Recall@10, average precision | `05_link_prediction.py` | done |
| Two-hop hard negatives alongside uniform negatives | `05_link_prediction.py` | done |
| Experiment A / Experiment B separation | `05_link_prediction.py`, `07_impact.py` | done |
| Four recommendation scenarios G0-G3 with a real diversity quota | `07_impact.py` | done |
| Uniform random non-edge control beside the four scenarios | `07_impact.py` | done |
| Fixed-partition modularity and internal/cross edge shares | `07_impact.py` | done |
| Hard-negative sampler with label-contamination regression test | `05_link_prediction.py`, `tests/` | done |
| Null-model mixing sensitivity | `04_communities.py` | done |
| Budget and quota sensitivity | `07_impact.py` | done |
| Paired diffusion with common random numbers | `diffusion_lib.Realizations` | done |
| Monte Carlo p-value with (b+1)/(R+1) | `04_communities.py` | done |
| Unit test suite | `tests/test_project.py` | done, 25 tests pass |
| Reproducibility manifest | `run_all.py` -> `outputs/reproducibility_manifest.json` | done |
| Arabic study guide | `09_study_guide.py`, `study_content_*.py` | done |
| CHANGELOG, VALIDATION_REPORT, this checklist | repository root | done |
