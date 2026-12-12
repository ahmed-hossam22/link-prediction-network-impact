# Link Prediction and Network Impact

**Social Informatics course project** - Faculty of Computers and Information, Menoufia University,
Information Systems Department, Fourth Year. Academic year 2026-2027.

## Project Team

| # | Name |
| --- | --- |
| 01 | Ahmed Hossam |
| 02 | Abdelmalek Mahmoud |
| 03 | Hager Emad |

## The question

Recommender systems for social networks are usually judged by how well they predict
missing links. This project asks the next question:

> Does a recommender that predicts links well also change the structure of the
> network, and how far information spreads through it?

One network, six steps: model the graph, measure centrality, detect communities,
predict hidden links, simulate information diffusion, then add the recommended edges
back to the graph and measure what actually changes.

## Dataset

`ego-Facebook` from the Stanford SNAP collection: an undirected friendship network
with **4,039 nodes and 88,234 edges**. The file is included under `data/raw/`, and its
SHA-256 is recorded in the reproducibility manifest.

## Headline results

| | |
| --- | --- |
| Network | 4,039 nodes, 88,234 edges, density 0.0108, average degree 43.7 |
| Clustering | 0.6055, about 56x the random expectation; average path 3.69, diameter 8 |
| Communities | 14 communities, modularity Q = 0.8347; rewired null Q = 0.1150 +- 0.0013 |
| Link prediction (mean over five 90/10 splits) | Adamic-Adar AUC 0.9950 +- 0.0003, Precision@10 0.2540 +- 0.0031, Recall@10 0.5457 +- 0.0050 |
| Hard negatives (two-hop non-edges) | Adamic-Adar AUC 0.8694, Common Neighbors 0.8616, Jaccard 0.8297, degree product 0.7989 |
| Diffusion at p = 0.05, 10 seeds | 2,156 nodes reached with top-degree seeds against 2,053 with random seeds |
| Structural experiment | adding 882 edges (1% of the network) moves fixed-partition modularity from 0.8347 to 0.8338 for the recommender's own policy |
| Bridging-only list | a candidate list restricted to cross-community pairs scores Precision@10 0.0087 against 0.2548 for a same-community list |

The finding the project turns on: the recommender is accurate, but it is almost
structurally inert, because a triadic-closure score proposes pairs that already sit
inside one community. Edges drawn at random between regions move the structure more.

## Repository layout

```
src/                the pipeline, one script per step
  00_download_data.py    acquire the network and verify its checksum
  01_preprocess.py       cleaning, the 90/10 split, negatives
  02_graph_model.py      step 1: graph, adjacency list vs CSR, network statistics
  02b_layout.py          the cached spring layout used by the figures
  03_centrality.py       step 2: degree, betweenness, closeness, eigenvector
  04_communities.py      step 3: Louvain plus degree-preserving rewired null graphs
  05_link_prediction.py  step 4: five scores, AUC, Precision@K, hard negatives
  06_diffusion.py        step 5: independent cascade as bond percolation
  07_impact.py           step 6: add the recommended edges, measure the impact
  08_report.py           builds the DOCX and PDF report
  config.py utils.py splits.py diffusion_lib.py
tests/              unit tests (25) covering the split, the metrics and the guards
data/raw/           the SNAP edge list as downloaded
data/processed/     cleaned edges, splits, negatives, communities, cached layout
outputs/tables/     every table as CSV, plus one JSON summary per step
outputs/figures/    every figure as PNG
outputs/logs/       the console output of each step, verbatim
outputs/reproducibility_manifest.json   dataset checksum, seeds, parameters, per-phase status
report/             the written report (DOCX and PDF)
docs/               validation report, changelog, requirements checklist, pipeline notes
run_all.py          runs the whole pipeline in order
```

## How to run it

```bash
pip install -r requirements.txt
python run_all.py
```

Every stochastic step is seeded, so the run is reproducible. Exact betweenness
centrality is the slowest step (about 100 seconds); everything else takes seconds.
Building the report also needs LibreOffice headless for the DOCX to PDF conversion.
Unit tests: `python -m pytest tests -q`.

The delivered run is recorded in `outputs/reproducibility_manifest.json`: run id
`2026-12-12T17:13:06`, a clean start with empty outputs, 9 of 9 phases successful.

## The report

`report/Link_Prediction_and_Network_Impact_FINAL_Report.pdf` (49 pages) and the same
report as DOCX. It covers the dataset, the six steps, the evaluation, the
limitations and the conclusions, with the full console output in an appendix.

## Scope notes

* Steps 1, 2, 3, 5 and the structural experiment analyse the complete network; every
  predictive metric in the link-prediction step is computed on the training graph only.
* Hidden edges are drawn only from non-spanning-tree edges; the report states that
  this makes the measured recall potentially optimistic rather than conservative.
* The uniform random non-edge control excludes the evaluation negatives of the
  link-prediction step, so it is uniform over the remaining pairs.
* The course lecture numbering used in the report follows the student's own lecture
  files: link prediction = 6, graph theory = 8, centrality = 9, community detection = 10.
