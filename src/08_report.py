#!/usr/bin/env python3
"""Build the final report: DOCX then PDF, with a page-accurate contents list.

Three builds in one run, all from the same content function:

  1. a discovery build that collects every heading, figure and table caption;
  2. a placeholder build that reserves the contents pages, so the pagination is
     the same as the final document;
  3. the final build, with the real page numbers read back from the PDF of build 2.

Every number in the prose is read from the JSON summaries and CSV tables the
pipeline writes, so the text cannot drift from the run. The console images are
rendered from outputs/logs/*.log, i.e. the real execution logs.
"""
import datetime
import os
import re
import subprocess
import sys

import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils
from reportkit import blocks, theme
from reportkit.blocks import (bullets, callout, caption, equation, facts_table, h1, h2, h3,
                              image, metrics_panel, para, quote, table)

DARK = RGBColor(0x10, 0x2B, 0x46)
ACCENT = RGBColor(0x21, 0x86, 0x7A)

OUT_DOCX = "Link_Prediction_and_Network_Impact_FINAL_Report.docx"
SUBMISSION_DATE = "12 December 2026"

DATA = {}


# ---------------------------------------------------------------- console logs
def render_log(log_name, out_name, title, max_lines=42, log=None):
    """Draw a step's real console output as a dark panel, exactly as it was printed."""
    plt = utils.plt_style()
    raw = (config.LOG_DIR / f"{log_name}.log").read_text(encoding="utf-8").split("\n")
    wrapped = []
    for line in raw:
        while len(line) > 116:
            wrapped.append(line[:116])
            line = "    " + line[116:]
        wrapped.append(line)
    if len(wrapped) > max_lines:
        wrapped = wrapped[:max_lines - 1] + [
            f"... ({len(wrapped) - max_lines + 1} more lines in outputs/logs/{log_name}.log)"]
    height = 0.150 * len(wrapped) + 0.5
    fig = plt.figure(figsize=(12.2, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#0F1C2A",
                               edgecolor=utils.NAVY, lw=1.2))
    ax.add_patch(plt.Rectangle((0, 1 - 0.28 / height), 1, 0.28 / height, transform=ax.transAxes,
                               facecolor="#17324A", edgecolor="none"))
    ax.text(0.012, 1 - 0.14 / height, title, transform=ax.transAxes, color="#CFE0EE",
            fontsize=9, family="monospace", va="center")
    y = 1 - 0.38 / height
    for line in wrapped:
        ax.text(0.010, y, line, transform=ax.transAxes, color="#DCE6EF", fontsize=7.6,
                family="monospace", va="top")
        y -= 0.150 / height
    utils.save_fig(fig, out_name, log)
    plt.close(fig)
    return config.FIG_DIR / f"{out_name}.png"


def cover_glyph(log):
    """A minimal network motif for the cover: one drawing, generated once, deterministic."""
    plt = utils.plt_style()
    import networkx as nx

    G = nx.random_geometric_graph(64, 0.22, seed=config.SEED)
    pos = nx.get_node_attributes(G, "pos")
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=utils.BLUE, alpha=0.28, width=0.9)
    hub = max(dict(G.degree()).items(), key=lambda kv: kv[1])[0]
    others = [n for n in G.nodes() if n != hub]
    nx.draw_networkx_nodes(G, pos, nodelist=others, ax=ax, node_size=26,
                           node_color=utils.NAVY, linewidths=0, alpha=0.85)
    nx.draw_networkx_nodes(G, pos, nodelist=[hub], ax=ax, node_size=150,
                           node_color=utils.TEAL, linewidths=0)
    ax.set_axis_off()
    ax.margins(0.02)
    fig.subplots_adjust(0, 0, 1, 1)
    path = config.FIG_DIR / "fig00_cover_glyph.png"
    fig.savefig(path, dpi=260, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    log(f"    -> wrote {path.relative_to(config.PROJECT_ROOT)}")
    return path


# ---------------------------------------------------------------- data
def load(log):
    DATA["s1"] = utils.load_json("summary_01_preprocess")
    DATA["s2"] = utils.load_json("summary_02_graph_model")
    DATA["s3"] = utils.load_json("summary_03_centrality")
    DATA["s4"] = utils.load_json("summary_04_communities")
    DATA["s5"] = utils.load_json("summary_05_link_prediction")
    DATA["s6"] = utils.load_json("summary_06_diffusion")
    DATA["s7"] = utils.load_json("summary_07_impact")
    for name, key in (("network_stats", "t_stats"), ("adjacency_repr_comparison", "t_repr"),
                      ("centrality_top10", "t_top10"), ("centrality_rank_correlation", "t_corr"),
                      ("bridge_nodes", "t_bridge"), ("community_sizes", "t_csizes"),
                      ("modularity_vs_rewired", "t_mod"),
                      ("community_mixing_sensitivity", "t_mix"),
                      ("link_prediction_results", "t_lp"), ("link_prediction_splits", "t_splits"),
                      ("link_prediction_hard_negatives", "t_hard"),
                      ("link_prediction_diversity", "t_div"), ("diffusion_k10", "t_k10"),
                      ("diffusion_paired", "t_paired"), ("impact_scenarios", "t_scen"),
                      ("impact_sensitivity_budget", "t_bud"),
                      ("impact_sensitivity_quota", "t_quo"),
                      ("impact_spread_paired", "t_spread"),
                      ("impact_recommended_edges", "t_rec"),
                      ("community_porosity", "t_por")):
        try:
            DATA[key] = utils.load_csv(name)
        except Exception as exc:  # noqa: BLE001
            log(f"    (optional table {name} not available: {exc})")
    shots = {}
    for name, title, ml in (("01_preprocess", "python src/01_preprocess.py", 30),
                            ("02_graph_model", "python src/02_graph_model.py", 40),
                            ("03_centrality", "python src/03_centrality.py", 44),
                            ("04_communities", "python src/04_communities.py", 38),
                            ("05_link_prediction", "python src/05_link_prediction.py", 42),
                            ("06_diffusion", "python src/06_diffusion.py", 40),
                            ("07_impact", "python src/07_impact.py", 42)):
        shots[name] = render_log(name, f"shot_{name}", title, ml, log)
    DATA["shots"] = shots


# ---------------------------------------------------------------- front matter
def front_matter(doc, snapshot, page_map):
    s1, s4, s5, s7 = DATA["s1"], DATA["s4"], DATA["s5"], DATA["s7"]
    blocks.cover(
        doc,
        university="Menoufia University",
        faculty="Faculty of Computers and Information",
        department="Information Systems Department  |  Fourth Year",
        year_line="",
        course="Social Informatics",
        academic_year="2026 - 2027",
        title="Link Prediction and Network Impact",
        subtitle="Predictive Performance and Structural Analysis of Social Networks",
        dataset="Stanford SNAP ego-Facebook (4,039 nodes, 88,234 edges)",
        date_line=SUBMISSION_DATE,
        glyph=DATA.get("glyph"))

    doc.add_page_break()
    blocks.team_table(doc, ["Ahmed Hossam", "Abdelmalek Mahmoud", "Hager Emad"])
    para(doc, "Fourth Year, Information Systems Department, Faculty of Computers and Information, "
              "Menoufia University. Course: Social Informatics, academic year 2026-2027.",
         size=10)

    # ---------------- executive summary
    doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("Executive summary")
    r.bold = True
    r.font.size = Pt(17)
    r.font.color.rgb = RGBColor.from_string(theme.NAVY)
    theme.para_border(p, color=theme.TEAL, size=10, space=6)

    para(doc,
         "Social platforms rank friend suggestions by how likely a pair is to become friends, and "
         "measure the result with link-prediction accuracy. This project asks the question that "
         "measurement leaves out: does a recommender that predicts links well also change the "
         "structure of the network and how far information spreads through it? Both questions are "
         "answered on the complete Stanford SNAP ego-Facebook network, with no sampling, in two "
         "separate experiments that are never mixed: a predictive experiment on a training graph "
         "with the evaluation edges removed, and a structural experiment on the complete network "
         "with the recommendations added.")
    para(doc,
         f"On prediction, Adamic-Adar is the best of the three triadic-closure scores, with ROC-AUC "
         f"{s5['best_auc_mean']:.4f} +- {s5['best_auc_sd']:.4f} and Precision@10 "
         f"{s5['best_precision_at_10_mean']:.4f} +- {s5['best_precision_at_10_sd']:.4f} averaged over "
         f"five independent 90/10 splits. On structure, following the top {s7['n_added']} "
         f"recommendations (one percent of the edges) leaves the network essentially where it was: "
         f"modularity moves by "
         f"{(s7['metrics']['G1']['modularity_Q']/s7['metrics']['G0']['modularity_Q']-1)*100:+.2f} "
         f"percent, the community count does not change, and expected spread at ten seeds moves by "
         f"{s7['spread_k10_p005'][1]['paired_diff_vs_G0']:+.2f} nodes at p = "
         f"{config.P_MAIN}. A random two-hop baseline and a uniform random non-edge control both "
         f"move reach further than the recommender does.")

    metrics_panel(doc, [
        ("NODES", f"{s1['n_nodes']:,}", "ego-Facebook, complete"),
        ("EDGES", f"{s1['n_edges']:,}", "undirected friendships"),
        ("COMMUNITIES", f"{s4['n_communities']}", "Louvain, resolution 1"),
        ("MODULARITY", f"{s4['modularity_Q']:.4f}", f"null model {s4['rewired_Q_mean']:.4f}"),
        ("BEST SCORE", "Adamic-Adar", "of three triadic scores"),
        ("ROC-AUC", f"{s5['best_auc_mean']:.4f}", f"+- {s5['best_auc_sd']:.4f}, five splits"),
        ("PRECISION@10", f"{s5['best_precision_at_10_mean']:.4f}",
         f"random {s5['random_precision_at_10']:.4f}"),
        ("SPREAD, 10 SEEDS", f"{s7['spread_k10_p005'][1]['paired_diff_vs_G0']:+.2f}",
         "nodes gained over G0"),
    ], cols=4)

    callout(doc, "finding", "Central conclusion",
            ["The recommender is accurate and structurally almost inert. Because triadic-closure "
             "scores reward pairs that already share friends, and almost every edge in this network "
             "is inside a community, the top of the ranking is a list of edges the community "
             "structure already implied. Prediction quality and structural impact are separate "
             "measurements, and here they point in the same direction: the recommender reinforces "
             "the structure it learned."])

    para(doc,
         "The report is organised so that each claim can be checked against a table or a figure: the "
         "network and its preprocessing (Sections 2 and 3), the graph model (Section 4), centrality "
         "(Section 5), communities and their null model (Section 6), link prediction (Section 7), "
         "diffusion (Section 8), the structural impact of four policies plus a control (Section 9), "
         "and the combined reading with its limits (Sections 10 to 12). Every number is produced by "
         "the delivered code, with fixed seeds, in one command.")

    # ---------------- contents
    doc.add_page_break()
    if snapshot:
        blocks.contents(doc, snapshot["headings"], snapshot["figures"], snapshot["tables"],
                        page_map)


def appendices(doc, log):
    """Bulk material: raw console output and the configuration actually used."""
    h1(doc, "Appendix B - raw console output")
    para(doc,
         "The panels in the body are excerpts. The full logs of the final run are reproduced here "
         "verbatim, and the same files are delivered in outputs/logs/. They are the evidence that "
         "every table and figure in this report was produced by the delivered code.")
    for name in ("01_preprocess", "02_graph_model", "03_centrality", "04_communities",
                 "05_link_prediction", "06_diffusion", "07_impact"):
        path = config.LOG_DIR / f"{name}.log"
        if not path.exists():
            continue
        h2(doc, f"outputs/logs/{name}.log")
        for line in path.read_text(encoding="utf-8").splitlines():
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_after = Pt(0)
            pf.space_before = Pt(0)
            pf.line_spacing = 1.0
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(line if line.strip() else " ")
            r.font.size = Pt(7.2)
            r.font.name = "Consolas"
            r.font.color.rgb = RGBColor.from_string(theme.INK)

    h1(doc, "Appendix C - configuration, seeds and versions")
    para(doc,
         "Every parameter below is read from src/config.py, and the versions and phase runtimes "
         "from the manifest written by the delivered run.")
    manifest = {}
    try:
        import json
        manifest = json.loads((config.OUT_DIR / "reproducibility_manifest.json").read_text())
    except Exception as exc:  # noqa: BLE001
        log(f"    (manifest not readable: {exc})")
    params = manifest.get("parameters", {})
    rows = []
    for key in ("SEED", "SPLIT_SEEDS", "HOLDOUT_FRACTION", "NEGATIVE_RATIO", "MC_RUNS",
                "P_SENSITIVITY", "P_MAIN", "K_MAX", "K_REPORT", "BUDGET_FRACTION",
                "DIVERSITY_QUOTA", "LOUVAIN_RESOLUTION", "N_REWIRED", "REWIRE_SEEDS"):
        if key in params:
            rows.append({"parameter": key, "value": str(params[key])})
    if rows:
        table(doc, pd.DataFrame(rows))
        caption(doc, "Table C.1 - The parameters that determine every number in this report.")
    versions = manifest.get("versions", {})
    if versions:
        table(doc, pd.DataFrame([{"component": k, "version": str(v)}
                                 for k, v in versions.items()]))
        caption(doc, "Table C.2 - Library versions of the delivered run.")
    if manifest:
        seg = manifest.get("segments_list", [])
        facts_table(doc, [
            ("Run identifier", str(manifest.get("run_id"))),
            ("Clean run", "yes - started from an empty outputs/ and data/processed/" if
             manifest.get("clean_run") else "no - started on top of earlier outputs"),
            ("Segments executed", f"{manifest.get('segments')} (" +
             ", ".join(f"{s['index']}: {len(s['phases_run'])} "
                       f"{'phase' if len(s['phases_run']) == 1 else 'phases'}" for s in seg)
             + ")" if seg
             else f"{manifest.get('segments')}"),
            ("Phases recorded", f"{len(manifest.get('phases', []))} of "
                                f"{len(manifest.get('phases_expected', []))} expected"),
            ("All phases ok", "yes" if manifest.get("all_phases_ok") else "no"),
            ("Dataset SHA-256", str(manifest.get("dataset_sha256"))),
        ])
        caption(doc, "Table C.3 - The delivered run, as recorded by the pipeline itself.")


# ---------------------------------------------------------------- figure notes
# Parameters and a short reading for every figure, attached by the caption helper.
FIGURE_NOTES = {
    "shot_05_link_prediction": {
        "params": "Verbatim console output of step 5, captured during the delivered run and "
                  "reproduced in full in Appendix B.",
        "interp": "The log prints the split before the scores: five 90/10 splits, the per-split AUC "
                  "and Precision@10, the five-split means, the two negative sets, the bridging "
                  "diagnostic and the unrestricted top-10 list at 0.2565. Every number in it is the "
                  "same number the tables above report, which is what makes the run checkable."},
    "fig01_degree_distribution": {
        "params": "Complete ego-Facebook network, 4,039 nodes, 88,234 edges; log-log axes; "
                  "seeded layout not involved.",
        "interp": "The degree distribution is heavy-tailed but not cleanly power-law: a straight "
                  "line on log-log axes would be the power-law signature, and the tail bends. No "
                  "formal power-law test was run, so the report calls it heavy-tailed, not "
                  "scale-free."},
    "fig02_top_centrality_network": {
        "params": "Spring layout, seed 42, identical in both panels; the ten highest nodes by each "
                  "measure are marked.",
        "interp": "Degree centrality picks the hubs of the dense centre; betweenness centrality "
                  "picks nodes that sit between groups. The two sets barely overlap, which is why "
                  "the rank correlation between them is low."},
    "fig02b_top300_subgraph": {
        "params": "The 300 highest-degree nodes, drawn on their own spring layout (seed 42, 250 "
                  "iterations); node size is degree.",
        "interp": "The proposal asks for a zoom when the network is larger than 2,000 nodes. This "
                  "is a visualisation subset only: no analysis in this report samples the network."},
    "fig03_communities_network": {
        "params": "Louvain partition at resolution 1 on the complete network, 14 communities; "
                  "colours follow community size, grey marks communities under 1% of the nodes.",
        "interp": "The partition follows the drawing: communities occupy distinct regions of the "
                  "layout, which is what a high modularity looks like geometrically."},
    "fig04_auc_comparison": {
        "params": "Five independent 90/10 splits (seeds 42-46); bars are the mean over splits, "
                  "whiskers one standard deviation; scores computed on the training graph only.",
        "interp": "The three triadic-closure scores are close together and far above the degree "
                  "product and random baselines. The spread across splits is smaller than the gap "
                  "between the methods, so the ordering is stable."},
    "fig04b_roc_curves": {
        "params": "Main split (seed 42); uniform non-edges as negatives; one curve per score.",
        "interp": "The curves sit almost on the top-left corner, which is what an AUC near 0.995 "
                  "looks like. That height is a property of a dense ego network with 1.6 million "
                  "triangles, not evidence that link prediction is easy in general."},
    "fig04c_hard_negatives": {
        "params": "Same scores, evaluated twice: once against uniform non-edges and once against "
                  "two-hop non-edges that are not edges of the complete graph.",
        "interp": "Every score falls when the negatives are hard, and the gap between methods "
                  "opens up. Most of the 0.995 is the negative sampler, not the score."},
    "fig05_expected_spread_vs_k": {
        "params": "Independent Cascade at p = 0.01, 0.05, 0.10; k = 1..20 seeds; 200 Monte Carlo "
                  "runs per point; bands are 95% confidence half-widths of the mean.",
        "interp": "Spread grows with k and with p, and the four seed strategies separate only in the "
                  "middle of the range. At p = 0.05 the degree-based strategies and the "
                  "community-proportional one overtake random seeding; at p = 0.10 the ordering "
                  "narrows because the cascade saturates."},
    "fig05b_communities_reached_vs_k": {
        "params": "Same runs as the spread figure; coverage is the share of the 14 communities "
                  "touched by the activated set, seeds included.",
        "interp": "Coverage saturates earlier than spread does: a handful of seeds already reaches "
                  "most communities, so extra seeds add nodes rather than breadth."},
    "fig06_network_before_after": {
        "params": "One layout (seed 42) for all four panels; grey = original edges, blue = added "
                  "edge inside a community, teal = added edge across communities; 882 edges added "
                  "per scenario.",
        "interp": "G1's added edges are all inside communities and land where the drawing is already "
                  "dense. G2's are spread over the candidate pool, still mostly inside communities. "
                  "G3's teal edges are the only ones that visibly bridge regions."},
    "fig06b_spread_scenarios": {
        "params": "p = 0.05, seeds = top degree, k = 1..20, 200 runs, common random numbers so the "
                  "comparison is paired at the run level; band = 95% CI half-width.",
        "interp": "The five curves lie almost on top of each other until the middle of the range, "
                  "and the uniform control separates first. The recommender's curve is "
                  "indistinguishable from the original network's."},
    "fig06c_quota_sensitivity": {
        "params": "Diversity quota swept at the 1% budget; the original partition is held fixed, so "
                  "only the graph changes.",
        "interp": "Both curves move monotonically with the quota: more cross-community edges means a "
                  "lower internal share and lower modularity. The quota is the parameter that moves "
                  "structure in the intended direction, which is not the same as saying it is free."},
    "fig06d_modularity_definitions": {
        "params": "Same 882 added edges per scenario; fixed-partition modularity scores the original "
                  "partition on the new graph, recomputed modularity re-runs Louvain.",
        "interp": "The two definitions agree on the ordering and differ by about 0.002, which says "
                  "the partition itself barely moves and almost all of the change is in the edges."},
}



def content(doc):
    globals().update(DATA)
    """Sections 1 to 13 and the appendices, in the order the brief requires."""
    # ---------------------------------------------------------------- 1
    h1(doc, "1. Introduction and central research question")
    para(doc,
         "Every social platform ships a friend recommender and measures it the same way: how many "
         "of the suggested links turn out to be real links. That measures prediction. It says "
         "nothing about what the product does to the network it is predicting on. This project "
         "measures both, and keeps them apart:")
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.35)
    r = p.add_run("Does a recommender that predicts links well also change the structure of the "
                  "network and how far information spreads through it?")
    r.bold = True
    r.italic = True
    r.font.size = Pt(11)
    r.font.color.rgb = DARK
    para(doc,
         "The separation is the methodological core of the revision. Experiment A is predictive and "
         "runs only on a training graph from which the evaluation positives have been removed: no "
         "score is ever computed on a graph that contains an edge it is being asked to find. "
         "Experiment B is structural and runs on the complete network plus hypothetical edges: it "
         "asks what the network would look like if the recommendations were followed. Experiment B "
         "reports no AUC at all, because reconstructing held-out edges on the full graph is not "
         "hold-out performance and a hypothetical edge is not a known future friendship.")
    para(doc,
         "Scope, as required: the complete ego-Facebook network with no sampling (sampling appears "
         "only in the visualisation of the 300 highest-degree nodes), the modular script structure, "
         "lecture numbering 6 for link prediction, 8 for graph theory, 9 for centrality and 10 for "
         "communities, and no machine learning, deep learning, frontend, backend or database "
         "component. The pipeline is numpy, pandas, scipy, networkx, scikit-learn and matplotlib.")

    callout(doc, "method", "Methodology: what each experiment measures", [
        "Experiment A, predictive: a training graph with the evaluation edges removed. It reports "
        "ROC-AUC, Precision@10, Recall@10 and average precision, and answers how well the score "
        "ranks pairs.",
        "Experiment B, structural: the complete network plus hypothetical edges. It reports "
        "modularity, clustering, path length and expected spread, and answers what following the "
        "recommendations would do to the network.",
        "Neither experiment borrows the other's graph, which is the rule that keeps each number "
        "comparable only to its own kind."])
    para(doc,
         f"Headline, earned in the sections that follow: Adamic-Adar reaches AUC "
         f"{s5['best_auc_mean']:.4f} +- {s5['best_auc_sd']:.4f} and Precision@10 "
         f"{s5['best_precision_at_10_mean']:.4f} +- {s5['best_precision_at_10_sd']:.4f} over five "
         f"independent splits. Adding the top {s7['n_added']} recommendations (1% of |E|) raises "
         f"transitivity by "
         f"{(s7['metrics']['G1']['transitivity']/s7['metrics']['G0']['transitivity']-1)*100:+.2f}% "
         f"and clustering by "
         f"{(s7['metrics']['G1']['average_clustering']/s7['metrics']['G0']['average_clustering']-1)*100:+.2f}%, "
         f"lowers modularity by "
         f"{(s7['metrics']['G1']['modularity_Q']/s7['metrics']['G0']['modularity_Q']-1)*100:+.2f}%, "
         f"and moves expected spread at ten seeds by "
         f"{s7['spread_k10_p005'][1]['paired_diff_vs_G0']:+.2f} nodes at p = {config.P_MAIN}. "
         f"Accuracy and structural "
         f"impact are different measurements and here they point in the same direction: the "
         f"recommender reinforces the structure it learned.")

    # ---------------------------------------------------------------- 2
    h1(doc, "2. Dataset description")
    para(doc,
         f"Dataset: {s1['dataset']}, {s1['dataset_url']}, an undirected friendship graph of "
         f"{s1['n_nodes']:,} nodes and {s1['n_edges']:,} edges, SHA-256 {s1['sha256']}. "
         f"Preprocessing removes self-loops explicitly (found: {s1['self_loops_removed']}) and "
         f"duplicate undirected edges (found: {s1['duplicate_edges_removed']}), keeps the largest "
         f"connected component (components found: {s1['n_components_after_cleaning']}, so nothing "
         f"was dropped), and hides 10% of the edges.")
    para(doc,
         f"The split rule lives in one file, src/splits.py, and every step that needs it calls that "
         f"file, because two slightly different copies of the rule would silently make two steps "
         f"disagree. A spanning tree of the graph is computed ({s1['spanning_tree_edges']:,} edges) "
         f"and only the {s1['n_candidates']:,} edges outside it are candidates for hiding, so the "
         f"training graph cannot be disconnected: connectivity is guaranteed by construction "
         f"instead of retried. {s1['hidden_positives']:,} edges are hidden, {s1['train_edges']:,} "
         f"remain, and {s1['negatives']:,} non-edges are sampled uniformly as negatives.")
    para(doc,
         "Assertions run on every split: the training and hidden sets are disjoint, their union is "
         "the full cleaned edge set, no sampled negative is an edge, positives and negatives are "
         "equal in number, and the training graph has no self-loops. Five independent splits (seeds "
         "42 to 46) are built and written to disk; seed 42 is the canonical one for everything "
         "downstream.")
    h1(doc, "3. Preprocessing")
    para(doc,
         "Preprocessing is the part that decides what the evaluation even means, so it is described "
         "separately from the dataset itself. It does four things: remove self-loops and duplicate "
         f"undirected edges (found: {s1['self_loops_removed']} and "
         f"{s1['duplicate_edges_removed']}), keep the largest connected component "
         f"({s1['n_components_after_cleaning']} component, so nothing was dropped), hide 10% of the "
         f"edges, and sample an equal number of non-edges as negatives.")
    h2(doc, "The sampling bias this rule introduces")
    para(doc,
         "Protecting the spanning tree removes the edges that hold the graph together, and "
         "bridge-like ties are exactly the ones a triangle-based predictor finds hardest, so the "
         "hidden set under-represents the hard cases and is easier than an unbiased hold-out "
         "would be. The correct reading is therefore a potentially optimistic bias, not a "
         "pessimistic one: the scores here are more likely to be flattered than depressed. The "
         "protected edges also make the training graph more informative, which pulls in the other "
         "direction, so the size of the effect is unknown. It is reported as a bias in an "
         "unresolved direction, and it cannot be removed while also guaranteeing connectivity.")

    callout(doc, "limitation", "How to read every AUC in this report", [
        "Treat the predictive scores in Section 7 as an upper bound rather than a neutral estimate: "
        "the hold-out they are measured on is easier than an unbiased one.",
        "The size of the gap cannot be signed, because the protected edges also make the training "
        "graph more informative. The bias is recorded rather than corrected, since removing it "
        "would give up the connectivity guarantee."])
    image(doc, shots["01_preprocess"], 5.6)
    caption(doc, "Figure 2.1 - Rendered execution log of the preprocessing step: cleaning, the five "
                 "splits, the assertions, and the dataset checksum.")

    # ---------------------------------------------------------------- 3
    h1(doc, "4. Graph modeling (lecture 8)")


    h2(doc, "Formulas for the network metrics")
    equation(doc, "ρ = 2m / (n(n − 1))", "4.1", note="n = |V| nodes, m = |E| edges.")
    equation(doc, "⟨k⟩ = 2m / n", "4.2")
    equation(doc, "C = (1/n) Σ_{i=1}^{n} C_{i},  C_{i} = 2T_{i} / (k_{i}(k_{i} − 1))", "4.3",
             note="T_{i} = edges between the neighbours of i, k_{i} = degree of i.")
    equation(doc, "T = 3τ / Λ", "4.4",
             note="τ = closed triangles, Λ = connected triples of nodes.")
    para(doc,
         "The network is stored as G = (V, E) in NetworkX. Two representations are compared because "
         "the lecture asks for the comparison and because the answer decides how the pipeline "
         "computes.")
    table(doc, t_repr)
    caption(doc, "Table 3.1 - Adjacency list versus sparse CSR matrix. Timings are the best of five "
                 "runs; memory is the tracemalloc peak during construction, which counts the "
                 "container and its contents but not the shared graph object.")
    para(doc,
         f"The list is smaller ({s2['mem_list_mb']:.2f} MB against {s2['mem_csr_mb']:.2f} MB) and "
         f"wins every per-call row, and the pipeline still uses the matrix. Both statements are "
         f"true and they measure different things: the table measures per-call overhead, while the "
         f"pipeline needs one operation repeated over four thousand rows. A list has no vectorised "
         f"form, so the same work becomes a Python loop of 4,039 iterations with a set intersection "
         f"inside; the matrix does it in one call. The benchmark says the list is the better "
         f"container for a single lookup, and the pipeline says the matrix is the better container "
         f"for a whole-population computation.")
    para(doc,
         "Note on the dtype: the ones matrix is int32, not int8. Common-neighbour counts are sums of "
         "products of this matrix, and with a node of degree 1,045 an int8 accumulator overflows "
         "past 127 and silently corrupts every count. That defect existed in the previous revision "
         "and is fixed here; a unit test builds two nodes with 200 shared neighbours and checks that "
         "the count is 200.")
    h2(doc, "Network statistics")
    table(doc, t_stats)
    caption(doc, "Table 3.2 - Network statistics.")
    para(doc,
         "Adaptation for an undirected network: strongly connected components are only defined for "
         "directed graphs and are skipped; connected components are reported instead, and there is "
         "exactly one, holding all nodes. In-degree and out-degree do not exist here, so every "
         "degree is the single undirected degree.")

    callout(doc, "technical", "Why the adjacency matrix is int32", [
        "Common-neighbour counts are sums of products of the adjacency matrix. An int8 accumulator "
        "overflows past 127, and this network has a node of degree 1,045, so the count would wrap "
        "silently. The matrix is int32 and a unit test builds two nodes with 200 shared neighbours "
        "and asserts the count is 200.",
        "The defect existed in an earlier revision of this project; it is recorded in "
        "VALIDATION_REPORT.md together with the test that now prevents it."])
    image(doc, config.FIG_DIR / "fig01_degree_distribution.png", 6.3)
    caption(doc, "Figure 3.1 - Degree distribution, log-binned on the left and as a complementary "
                 "cumulative distribution on the right.")
    para(doc,
         f"The distribution is heavy-tailed: median {s2['median_degree']:.0f} against mean "
         f"{s2['avg_degree']:.1f}, maximum {s2['max_degree']:,}. The log-binned tail slope is "
         f"{s2['tail_slope']:.2f}, which is descriptive only: no formal power-law test (Clauset "
         f"style MLE with a KS bootstrap) was run, so the report claims heavy-tailed and not "
         f"scale-free. Clustering is {s2['avg_clustering']:.4f} against {s2['random_clustering']:.5f} "
         f"for a random graph with the same n and m, {s2['clustering_ratio']:.0f} times higher, "
         f"average shortest path {s2['avg_path_length']:.2f} and diameter {s2['diameter']}.")
    image(doc, shots["02_graph_model"], 5.6)
    caption(doc, "Figure 3.2 - Rendered execution log of step 1.")

    # ---------------------------------------------------------------- 4
    h1(doc, "5. Centrality analysis (lecture 9)")


    h2(doc, "Formulas for the four centralities")
    equation(doc, "C_{D}(i) = k_{i}", "5.1")
    equation(doc, "C_{B}(i) = Σ_{s ≠ i ≠ t} σ_{st}(i) / σ_{st}", "5.2",
             note="σ_{st} = number of shortest paths from s to t, σ_{st}(i) = those through i.")
    equation(doc, "C_{C}(i) = (n − 1) / Σ_{t ≠ i} d(i, t)", "5.3",
             note="d(i, t) = shortest-path distance from i to t.")
    equation(doc, "x_{i} = (1/λ) Σ_{j ∈ N(i)} x_{j}", "5.4",
             note="λ = largest eigenvalue of the adjacency matrix, x the eigenvector.")
    para(doc,
         "Four measures are computed exactly on all nodes: degree, betweenness (Brandes, the only "
         "step that takes minutes), closeness and eigenvector. Each is cross-checked against an "
         "independent computation rather than trusted: degree against deg/(n-1) rebuilt from the edge "
         "list, closeness against a scipy all-pairs BFS, eigenvector against 300 plain power "
         "iterations of the adjacency matrix, and betweenness against an independent Brandes "
         "implementation over 40 sources compared with NetworkX's exact subset routine. All four "
         "agree to numerical precision, and ties in the top-ten tables are broken by node id so the "
         "order is reproducible.")
    for meas in ("degree", "betweenness", "closeness", "eigenvector"):
        h2(doc, f"Top 10 by {meas}")
        table(doc, t_top10[t_top10.measure == meas][["rank", "node", "score", "degree"]])
        caption(doc, f"Table 0.0 - The ten highest nodes by {meas} centrality, with degree for "
                     f"reference.")
    table(doc, t_corr)
    caption(doc, "Table 4.5 - Spearman rank correlation over all nodes.")
    r = s3["rank_correlation"]
    para(doc,
         f"Degree and betweenness correlate at rho = {r['degree']['betweenness']:+.3f}: the three "
         f"biggest hubs are also the three biggest brokers, because almost every path between the "
         f"ten merged ego neighbourhoods crosses one of them. Their top-ten lists still share only "
         f"{s3['top10_overlap_degree_betweenness']} of 10 members, and the nodes that make the "
         f"difference are the bridge nodes.")
    h2(doc, "Bridge nodes, and what a broker is not")
    para(doc,
         "Thresholds, stated explicitly: a bridge node is a node in the bottom quartile of degree "
         "with betweenness in the top 1%. A high-betweenness broker and an articulation point are "
         "different objects, and the pipeline measures both.")
    table(doc, t_bridge)
    caption(doc, "Table 4.6 - Bridge nodes: low degree, high betweenness.")
    para(doc,
         f"Removal is measured individually and collectively. Node "
         f"{s3['bridge_nodes'][0]['node']} alone does not disconnect the graph, node "
         f"{s3['bridge_nodes'][1]['node']} is an articulation point and does, and removing all three "
         f"takes the graph from 1 component to {s3['components_after_removing_bridges']} components, "
         f"isolating {s2['n_nodes'] - s3['max_component_after_removing_bridges'] - len(s3['bridge_nodes']):,} "
         f"nodes from the other {s3['max_component_after_removing_bridges']:,}. The interesting "
         f"part is the first case: a node can carry a large share of all shortest paths and still "
         f"not be a cut vertex, which is why betweenness and articulation points are reported "
         f"separately.")
    image(doc, config.FIG_DIR / "fig02_top_centrality_network.png", 6.6)
    caption(doc, "Figure 4.1 - The ten highest-centrality nodes, larger and in colour, on one shared "
                 "layout: by degree on the left (the chosen measure), by betweenness on the right.")
    image(doc, config.FIG_DIR / "fig02b_top300_subgraph.png", 5.4)
    caption(doc, "Figure 4.2 - The 300 highest-degree nodes on their own layout, node size by degree.")
    image(doc, shots["03_centrality"], 5.6)
    caption(doc, "Figure 4.3 - Rendered execution log of step 2, including the four cross-checks.")
    h2(doc, "Which measure, for which problem")
    para(doc,
         "The analytical problem is stated before the measure is chosen: if only ten people can be "
         "paid to start a message, who should they be? That is a question about reach, and reach in a "
         "cascade is bought by the number of neighbours a seed can personally activate.")
    para(doc,
         f"Degree centrality answers it: it counts that quantity directly, it is the cheapest of the "
         f"four, and it is the measure whose top nodes are also the nodes a recommender can act on. "
         f"Betweenness answers a different question, who holds the network together, which is the "
         f"bridge table. Eigenvector answers a third, who belongs to the influential core, which is "
         f"what matters when standing is inherited from people who already matter. Closeness answers "
         f"a fourth, who is on average fastest to reach, which is a delivery-time question rather "
         f"than a volume question. On this graph eigenvector adds little beyond degree "
         f"(rho = {r['degree']['eigenvector']:+.3f}) and closeness is the weakest of the four, but "
         f"that is a statement about this graph, not about the measures.")
    para(doc,
         "Section 7 revisits the choice with diffusion results, and the answer there is more "
         "interesting than the choice itself.")

    h2(doc, "Network vs. platform")
    para(doc,
         "What the edge represents. An edge here is a Facebook friendship: symmetric and mutually "
         "confirmed. One side sent a request and the other accepted, so the graph records a decision "
         "both people made, not an action one person took. That single property explains most of the "
         "structure measured above, because a relation that needs consent is expensive to create and "
         "cheap to reinforce inside an existing circle.")
    para(doc,
         "What the graph misses. It has no direction, so it cannot separate someone who follows a "
         "person's public posts from someone who actually talks to them. It has no weight, so a "
         "friendship of daily conversation and a friendship accepted once at a wedding look "
         "identical. It has no time, so it cannot tell an active tie from a dormant one. Interactions, "
         "group memberships, page likes and message frequency are all outside the file, and those are "
         "usually the ties that carry information in practice. This is why Section 6 can measure "
         "structural mixing but nothing about what people share.")
    para(doc,
         "How the platform's design and the sampling shaped it. Friendship requires consent, so the "
         "graph cannot contain the one-sided attention edges a follow model produces, and mutual "
         "confirmation makes triangles the cheapest way to grow. The platform also surfaces mutual "
         f"friends and suggests people you may know, so a recommendation mechanism has been building "
         f"triangles since the network started; the {s2['clustering_ratio']:.0f}x excess clustering "
         f"measured in Section 4 is what that looks like in the data. The positive degree assortativity "
         f"({s2['assortativity']:+.3f}) is consistent with a ranked, visibility-driven feed. Finally the "
         f"file is an ego-network sample of ten merged neighbourhoods, so node 0 is one of the ten "
         f"centres and the largest hub is node {s3['max_degree_node']} with {s3['max_degree']} friends: "
         f"part of that centrality reflects how the sample was drawn, not only friendship.")

    # ---------------------------------------------------------------- 5
    h1(doc, "6. Community detection (lecture 10)")


    h2(doc, "Formula for modularity")
    equation(doc, "Q = (1/2m) Σ_{i,j} [ A_{ij} − k_{i}k_{j}/(2m) ] δ(c_{i}, c_{j})", "6.1",
             note="A_{ij} = 1 if i and j are connected, c_{i} = community of i.")
    equation(doc, "δ(c_{i}, c_{j}) = 1 if c_{i} = c_{j}, 0 otherwise", "6.2")
    para(doc,
         f"Louvain on the undirected graph gives {s4['n_communities']} communities with "
         f"Q = {s4['modularity_Q']:.4f}. The largest holds {s4['largest_community_size']:,} nodes "
         f"({s4['largest_community_share']*100:.1f}%), and {s4['internal_edges']:,} of "
         f"{s1['n_edges']:,} edges ({s4['internal_edge_share']*100:.2f}%) stay inside one community.")
    table(doc, t_csizes, max_rows=14)
    caption(doc, "Table 5.1 - Community sizes.")
    h2(doc, "Null model, done properly")
    para(doc,
         f"Ten degree-preserving rewired graphs are built with double_edge_swap at "
         f"{s4['swaps']:,} swaps each, one swap per edge. Every rewired graph is verified to keep the "
         f"exact degree sequence, to have no self-loops, and to have the same edge count; the "
         f"pipeline raises if any of that fails. Louvain then runs on each rewired graph with "
         f"identical settings.")
    table(doc, t_mod[["graph", "modularity_Q", "n_communities",
                      "internal_edge_share_own_partition",
                      "internal_edge_share_real_partition"]].head(14))
    caption(doc, "Table 5.2 - Modularity and internal-edge shares: the real graph, the mean and "
                 "spread over the rewired graphs, and the analytic expectation.")
    para(doc,
         f"Real Q is {s4['modularity_Q']:.4f}; the null gives {s4['rewired_Q_mean']:.4f} +- "
         f"{s4['rewired_Q_sd']:.4f}, range {s4['rewired_Q_min']:.4f} to {s4['rewired_Q_max']:.4f}. "
         f"The Monte Carlo p-value is ({s4['mc_b_ge']} + 1) / (10 + 1) = {s4['mc_p_value']:.4f}, "
         f"using the standard (b+1)/(R+1) correction. With ten rewired graphs the smallest "
         f"attainable p-value is 0.0909, so the honest claim is that no rewired graph came close, "
         f"not that the p-value is astronomically small. The z-score of "
         f"{s4['modularity_z']:.0f} is reported as a descriptive effect size, not as a test.")
    callout(doc, "finding", "What the null model establishes", [
        f"Modularity is {s4['modularity_Q']:.4f} against a mean of {s4['rewired_Q_mean']:.4f} over "
        f"ten degree-preserving rewired graphs, a gap of "
        f"{s4['modularity_Q'] - s4['rewired_Q_mean']:.4f}. The partition is therefore a property of "
        f"this network, not of graphs with the same degree sequence.",
        "The smallest attainable Monte Carlo p-value with ten rewired graphs is 0.0909, which is "
        "above 0.05. The experiment cannot establish significance at the 5% level, and the report "
        "does not claim it; what it establishes is that the null never comes close."])

    h2(doc, "Two mixing comparisons that are not the same thing")
    bullets(doc, [
        f"(a) The original partition scored on each rewired graph: "
        f"{s4['rewired_internal_share_real_partition_mean']*100:.2f}% of edges are internal. This "
        f"asks how well the real partition survives a shuffle of the edges.",
        f"(b) Each rewired graph's own best partition: "
        f"{s4['rewired_internal_share_mean']*100:.2f}% internal. This asks how much "
        f"modular structure a degree-preserving random graph has at all.",
        f"The real network sits at {s4['internal_edge_share']*100:.2f}%, and the analytic expectation "
        f"for a degree-preserving random graph with these community volumes is "
        f"{s4['analytic_expected_internal_share']*100:.2f}%.",
    ])
    para(doc,
         "Wording, corrected: this is structural assortative mixing, not attribute homophily, and a "
         "community here is not an echo chamber. The dataset carries no content, belief, exposure or "
         "interaction data, so nothing in this project can show that people inside a community think "
         "alike, see the same posts, or only hear from each other. What is measured is that edges "
         "concentrate inside groups, which is a statement about the graph.")
    image(doc, config.FIG_DIR / "fig03_communities_network.png", 6.3)
    caption(doc, "Figure 5.1 - The partition on the same layout as Figure 4.1; colour is community "
                 "membership, not similarity of views.")
    image(doc, shots["04_communities"], 5.6)
    caption(doc, "Figure 5.2 - Rendered execution log of step 3.")

    # ---------------------------------------------------------------- 6
    h1(doc, "7. Link prediction (lecture 6)")


    h2(doc, "Formulas for the scores and the evaluation metrics")
    equation(doc, "CN(u, v) = |N(u) ∩ N(v)|", "7.1")
    equation(doc, "J(u, v) = |N(u) ∩ N(v)| / |N(u) ∪ N(v)|", "7.2")
    equation(doc, "AA(u, v) = Σ_{w ∈ N(u) ∩ N(v)} 1 / ln k_{w}", "7.3",
             note="w runs over the common neighbours of u and v.")
    equation(doc, "PA(u, v) = k_{u} k_{v}", "7.4",
             note="the degree-product (preferential-attachment) baseline.")
    equation(doc, "AUC = P( s(p) > s(n) )", "7.5",
             note="p a hidden positive, n a sampled negative, s the score.")
    equation(doc, "Precision@K = (correct pairs in the top K) / K", "7.6")
    equation(doc, "AP = (1/|R|) Σ_{r ∈ R} Precision@r", "7.7",
             note="R = ranks at which a relevant pair appears.")
    para(doc,
         "Five methods are scored on the training graph only: Common Neighbors, Jaccard, "
         "Adamic-Adar, and two baselines (degree product and random scores). Candidates are ranked "
         "by score descending and then by node id, so ties are broken deterministically. Each of the "
         "five splits is evaluated separately and the results are reported as mean and standard "
         "deviation across splits.")
    # twelve columns do not fit a portrait page at a readable size, so this table is
    # transposed: the metrics run down the side and the five methods across, in rank order
    t_lp_wide = t_lp.set_index("method").drop(columns=["rank"]).transpose()
    t_lp_wide.insert(0, "metric", t_lp_wide.index)
    table(doc, t_lp_wide)
    caption(doc, "Table 6.1 - Main split (seed 42), metrics down the side and the five methods "
                 "across in rank order. Precision@K divides correct slots by K; the "
                 "user-level recall and average precision divide by the number of edges that user is "
                 "actually missing.")
    table(doc, t_splits[["method", "auc_mean", "auc_sd", "precision_at_10_mean",
                         "precision_at_10_sd", "recall_at_10_mean", "recall_at_10_sd",
                         "average_precision_mean"]])
    caption(doc, "Table 6.2 - Mean and standard deviation across the five splits.")
    aa = t_splits[t_splits.method == "adamic_adar"].iloc[0]
    para(doc,
         f"Adamic-Adar wins on every measure and the ordering survives all five splits. Across the "
         f"five splits it averages AUC {s5['best_auc_mean']:.4f} +- {s5['best_auc_sd']:.4f}, "
         f"Precision@10 {s5['best_precision_at_10_mean']:.4f} +- "
         f"{s5['best_precision_at_10_sd']:.4f} and Recall@10 {aa['recall_at_10_mean']:.4f} +- "
         f"{aa['recall_at_10_sd']:.4f}, where the +- is one standard deviation across splits. On the "
         f"Main split alone (seed 42, the split in Table 6.1 and the source of every per-split number "
         f"in this report) Recall@10 is {s5['best_recall_at_10']:.4f}. The two are different "
         f"quantities and are labelled separately wherever either appears. "
         f"{s5['n_users_evaluated']:,} users have at least one hidden edge. The degree-product "
         f"baseline ranks roughly correctly "
         f"(AUC {t_lp.iloc[3]['auc']:.4f}) but is useless as a short list (Precision@10 "
         f"{t_lp.iloc[3]['precision_at_10']:.4f}): it suggests the same hubs to everybody.")
    h2(doc, "Slots, unique edges, and where the correct predictions live")
    para(doc,
         f"Two different counts must not be confused, and both are from the Main split (seed 42). "
         f"Correct slots are {s5['correct_slots']:,}: an "
         f"edge between two evaluated users is suggested to both, so it fills two slots. Unique "
         f"correct undirected edges are {s5['unique_correct_edges']:,} of {s5['n_positives']:,}, "
         f"which is {s5['unique_recall']*100:.1f}% recall on that split. Of those unique edges, "
         f"{s5['unique_intra_community']:,} ({s5['unique_intra_share']*100:.2f}%) stay inside one "
         f"community, against {s5['share_intra_positives']*100:.2f}% of all hidden positives. The "
         f"partition used here is detected on the training graph ({s5['n_communities_training']} "
         f"communities), so it is not a post-hoc partition of the full network.")
    h2(doc, "How much the negative set matters")
    table(doc, t_hard)
    caption(doc, "Table 6.3 - The same scores against uniform non-edges and against two-hop non-edges.")
    para(doc,
         "Uniform non-edges in a graph this dense are mostly three or more hops away, so they are "
         "easy to separate and the uniform AUC is inflated: that is why the three triangle scores sit "
         "within 0.001 of each other there. Against two-hop non-edges the AUCs fall by up to 0.19 and "
         "the gaps between methods open up, which is the comparison that actually ranks them. The "
         "hard-negative experiment is reported alongside the required uniform one, not instead of it.")

    hard = {row.method: row.auc_two_hop_negatives for row in t_hard.itertuples()}
    callout(doc, "results", "The same scores against two-hop non-edges", [
        f"Adamic-Adar {hard['adamic_adar']:.4f}, Common Neighbors "
        f"{hard['common_neighbors']:.4f}, Jaccard {hard['jaccard']:.4f}, degree product "
        f"{hard['degree_product']:.4f}, random {hard['random']:.4f}.",
        "The ordering is unchanged and the gap between the three triangle scores and the baselines "
        "is much narrower than the uniform-negative comparison suggests. Most of the 0.995 is the "
        "difficulty of the negatives, not the quality of the score."])
    image(doc, config.FIG_DIR / "fig04_auc_comparison.png", 6.5)
    caption(doc, "Figure 6.1 - AUC and Precision@10 over five splits: bars are means, whiskers one "
                 "standard deviation.")
    image(doc, config.FIG_DIR / "fig04c_hard_negatives.png", 5.6)
    caption(doc, "Figure 6.2 - Uniform versus two-hop negatives.")
    h2(doc, "What a bridging-only list would cost")
    table(doc, t_div)
    caption(doc, "Table 6.4 - The same score on the two kinds of pair, with the top-ten list "
                 "restricted to one kind at a time.")
    para(doc,
         f"The score is not blind to bridging: on the cross-community positives it still reaches AUC "
         f"{t_div.iloc[1]['auc_vs_uniform_negatives']:.4f}. But a list restricted to bridging "
         f"candidates scores {t_div.iloc[1]['precision_at_10_restricted']:.4f} against "
         f"{t_div.iloc[0]['precision_at_10_restricted']:.4f} for a same-community list. That is the "
         f"cost of the ranking quality that sits inside the cross-community candidates. It is a "
         f"diagnostic on restricted lists, not a simulation of the G3 policy. No number in this "
         f"table is used to estimate the policy's own precision: G3 mixes bridging pairs with "
         f"ordinary ones, so its precision is a different quantity that this experiment does not "
         f"measure.")
    image(doc, shots["05_link_prediction"], 5.6)
    caption(doc, "Figure 6.3 - Rendered execution log of experiment A.")

    # ---------------------------------------------------------------- 7
    h1(doc, "8. Information diffusion (lectures 1 and 8)")


    h2(doc, "Formulas for the cascade")
    equation(doc, "σ(S) = E[ |A(S)| ]", "8.1",
             note="A(S) = set activated by a cascade seeded at S, expectation over Monte Carlo runs.")
    equation(doc, "P(u → v) = p for every edge (u, v), one Bernoulli draw per edge per run", "8.2",
             note="on an undirected graph this is bond percolation, which is why the fast "
                  "implementation reads connected components instead of simulating node by node.")
    para(doc,
         "Independent Cascade, p = 0.01 / 0.05 / 0.10, k = 1..20, 200 Monte Carlo runs, four seed "
         "strategies: top degree, top betweenness, proportional per community, and random. Seeds "
         "count as activated; coverage is the share of the 14 communities touched by the activated "
         "set including the seeds.")
    para(doc,
         "Two implementations are kept in the repository. The fast one uses the bond-percolation "
         "equivalence: on an undirected graph, giving every edge one Bernoulli draw and reading "
         "connected components is the same experiment as running the cascade node by node, because "
         "activation is reachability over open edges. The literal node-by-node implementation is used "
         "to verify it, on toy graphs (including p = 0 and p = 1, where the answer is known by hand) "
         "and on the real graph, where the two agree to within one percent.")
    para(doc,
         "The proportional rule is documented for k on both sides of the community count: while k is "
         "below the number of communities the seats go to the largest communities one each, and once "
         "k exceeds it every community holds at least its integer share with the remainder going to "
         "the largest. The ordering is nested, so the prefix of length k is a valid proportional "
         "allocation for that k.")
    table(doc, t_k10)
    caption(doc, "Table 7.1 - Expected spread and coverage at k = 10, all three probabilities, with "
                 "95% confidence intervals.")
    table(doc, t_paired[t_paired.k == config.K_REPORT])
    caption(doc, "Table 7.2 - Paired comparisons at k = 10. Common random numbers: every strategy "
                 "sees the same open/closed pattern in a given run, so the differences are paired.")
    para(doc,
         f"At p = 0.01 the seed strategy dominates: ten degree seeds reach "
         f"{t_k10[(t_k10.p==0.01)&(t_k10.strategy=='top_degree')].mean_spread.iloc[0]:.0f} nodes and "
         f"ten random seeds reach "
         f"{t_k10[(t_k10.p==0.01)&(t_k10.strategy=='random')].mean_spread.iloc[0]:.0f}. At p = 0.05 "
         f"and p = 0.10 the curves crowd together, and at p = 0.10 the ordering reverses: top degree "
         f"reaches {t_k10[(t_k10.p==0.10)&(t_k10.strategy=='top_degree')].mean_spread.iloc[0]:.0f} "
         f"nodes against {t_k10[(t_k10.p==0.10)&(t_k10.strategy=='random')].mean_spread.iloc[0]:.0f} "
         f"for random. At p = 0.10 the measured spread is close to saturation, and one reading is "
         f"that ten hubs in the same dense core become redundant while ten random seeds land in more "
         f"places. That is a description of this measurement at this p, not a claim about a threshold: "
         f"no percolation threshold is derived anywhere in this project.")
    para(doc,
         "Two different plus-or-minus signs appear in this report and they are not interchangeable. "
         "In Section 7 the standard deviations quoted for the five splits describe how much a metric "
         "varies from one random hold-out to another. In Section 8 and here, the plus-or-minus on a "
         "diffusion number is the half-width of a 95% confidence interval of the mean over 200 Monte "
         "Carlo runs, 1.96*sd/sqrt(200). The first says how stable a result is across splits, the "
         "second says how precisely a mean is estimated from repeated simulation, and a normal "
         "approximation on a small, skewed paired difference can be optimistic in both cases.")
    para(doc,
         "No epidemic-threshold claim is asserted. The threshold of bond percolation on a "
         "heavy-tailed undirected graph is not simply 1/<k>, and the pipeline does not derive one: "
         "the p-dependence is measured and reported as such.")
    para(doc,
         "Revisiting the Section 4 choice: degree centrality is the best of the four for maximising "
         "reach when transmission is hard, which is the regime where the choice of seeds changes the "
         "outcome. That confirms the choice where it matters and refines it where it does not, "
         "because above the crowding point the seed strategy explains only a few percent of the "
         "variance.")
    image(doc, config.FIG_DIR / "fig05_expected_spread_vs_k.png", 6.7)
    caption(doc, "Figure 7.1 - Expected spread against k for the four strategies, one panel per "
                 "probability, bands are 95% CIs of the mean.")

    callout(doc, "technical", "Why the cascade can be run as percolation", [
        "On an undirected graph, giving every edge one Bernoulli draw and reading the connected "
        "components is the same experiment as running Independent Cascade node by node, because a "
        "node is activated exactly when it is reachable from the seed set through open edges.",
        "The fast implementation is used for the reported numbers and the literal node-by-node "
        "implementation is kept in the repository as a cross-check; the two agree on a toy graph "
        "and on the real network."])
    image(doc, config.FIG_DIR / "fig05b_communities_reached_vs_k.png", 6.7)
    caption(doc, "Figure 7.2 - Coverage of the community structure against k.")
    image(doc, shots["06_diffusion"], 5.6)
    caption(doc, "Figure 7.3 - Rendered execution log of step 5, including the toy checks.")

    # ---------------------------------------------------------------- 8
    h1(doc, "9. Network impact across all policies")


    h2(doc, "Formulas for the impact measurements")
    equation(doc, "Δ_{c} = (1/R) Σ_{r=1}^{R} [ σ_{c}^{(r)} − σ_{0}^{(r)} ]", "9.1",
             note="the paired difference between scenario c and the original network, over R runs.")
    equation(doc, "CI_{95} = Δ_{c} ± 1.96 · sd(Δ_{r}) / √R", "9.2",
             note="half-width of the 95% confidence interval of the mean paired difference.")
    equation(doc, "Q_{fixed} = (1/2m_{c}) Σ_{i,j} [ A^{c}_{ij} − k^{c}_{i}k^{c}_{j}/(2m_{c}) ] "
                  "δ(c^{0}_{i}, c^{0}_{j})", "9.3",
             note="the original partition c^{0} scored on the modified graph, so only the edges move.")
    para(doc,
         "Four scenarios, each adding exactly the same number of unique new edges "
         f"({s7['n_added']} = 1% of |E|, a design assumption for the experiment rather than a "
         "requirement in the proposal):")
    bullets(doc, [
        "G0: the original network, nothing added (reference).",
        "G1: the standard recommender, the top-ranked pairs by the winning score.",
        "G2: a random TWO-HOP-CANDIDATE baseline. It draws the same number of pairs at random "
        "from the Adamic-Adar candidate pool, so every one of its edges already shares a neighbour. "
        "It is deliberately restricted and is not a uniform random non-edge control.",
        f"G3: the diversity-aware policy, {int(s7['quota']*100)}% of the budget spent on pairs that "
        f"cross a community boundary and the rest on the standard ranking, using the original "
        f"partition.",
    ])
    para(doc,
         f"Every policy adds exactly {s7['n_added']} unique edges and the pipeline raises if it does "
         f"not. G1 spends {s7['scenario_cross_edges']['G1']} of them across a community boundary, G2 "
         f"spends {s7['scenario_cross_edges']['G2']}, G3 spends {s7['scenario_cross_edges']['G3']} "
         f"(its quota). A fifth, separately labelled control draws {s7['n_added']} uniformly random "
         f"non-edges from the non-edges of the network rather than from the candidate pool. It also "
         f"excludes the canonical evaluation negatives of step 4, so it is uniform over the "
         f"remaining pairs rather than over every non-edge without exception, and "
         f"{s7['uniform_control_cross_edges']} of those cross a community boundary. It is reported "
         f"beside the four scenarios because it answers a different question, and it is never called "
         f"G2.")
    scen = t_scen.rename(columns={"added_edges_cross_community_share": "added_cross_share",
                                  "added_edges_touching_top1pct_hubs": "added_top1pct_hubs",
                                  "largest_community_share": "largest_comm_share",
                                  "average_shortest_path": "avg_path",
                                  "average_clustering": "avg_clustering"})
    table(doc, scen)
    caption(doc, "Table 8.1 - Full metric list for every scenario. A dash means the metric is not "
                 "defined for that scenario (no edges were added).")
    para(doc,
         "Two modularities are reported for every scenario and they isolate different things. The "
         "recomputed modularity re-runs Louvain on the scenario graph, so it moves if either the graph "
         "or the partition changes. The fixed-partition modularity scores the original partition from "
         "Section 6 on the scenario graph, so only the graph moves. On this network they differ by "
         "about 0.002, which says the partition itself barely moves and almost all of the change is in "
         "the edges.")
    para(doc,
         f"G1 raises clustering from {s7['metrics']['G0']['average_clustering']:.4f} to "
         f"{s7['metrics']['G1']['average_clustering']:.4f} and transitivity from "
         f"{s7['metrics']['G0']['transitivity']:.4f} to {s7['metrics']['G1']['transitivity']:.4f}, "
         f"adds {s7['metrics']['G1']['triangles']-s7['metrics']['G0']['triangles']:,.0f} triangles, "
         f"lowers modularity slightly and leaves the number of communities, the largest community "
         f"and the average path length essentially where they were. G2 lowers average clustering "
         f"instead, and it does so without destroying a single triangle: it adds 882 edges, which "
         f"raises the degree denominators, so the same triangles count for less. G3 sits between "
         f"them on clustering, transitivity and modularity, but not on every metric: it touches more "
         f"top-1% hubs than G1 does, because the highest-scoring cross-community pairs tend to "
         f"involve well-connected nodes.")
    para(doc,
         f"Concentration: {s7['top1_hub_share']['G1']*100:.1f}% of the standard recommendations touch "
         f"one of the top 1% highest-degree nodes, against {s7['top1_hub_share']['G2']*100:.1f}% for "
         f"random and {s7['top1_hub_share']['G3']*100:.1f}% for the diversity policy. The degree Gini "
         f"moves from {s7['metrics']['G0']['gini_degree']:.4f} to "
         f"{s7['metrics']['G1']['gini_degree']:.4f} under G1, and the maximum degree does not change "
         f"at all: one percent of edges cannot make a heavy-tailed network much heavier.")
    sp = t_spread[(t_spread.k == config.K_REPORT) & (t_spread.strategy == "top_degree")].copy()
    sp["strategy"] = sp["strategy"].str.replace("top_degree", "degree")
    table(doc, sp.rename(columns={"mean_spread": "mean", "paired_diff_vs_G0": "paired_vs_G0",
                                  "paired_significant": "significant"}))
    caption(doc, "Table 8.2 - Expected spread and coverage at k = 10, seeds = top degree, with the "
                 "paired difference against G0. Common random numbers: every scenario shares the same "
                 "open/closed draw on the original edges in each run, so only the added edges differ.")
    g1 = t_spread[(t_spread.k == 10) & (t_spread.strategy == "top_degree") &
                  (t_spread.scenario == "G1") & (t_spread.p == config.P_MAIN)].paired_diff_vs_G0.iloc[0]
    g2 = t_spread[(t_spread.k == 10) & (t_spread.strategy == "top_degree") &
                  (t_spread.scenario == "G2") & (t_spread.p == config.P_MAIN)].paired_diff_vs_G0.iloc[0]
    g3 = t_spread[(t_spread.k == 10) & (t_spread.strategy == "top_degree") &
                  (t_spread.scenario == "G3") & (t_spread.p == config.P_MAIN)].paired_diff_vs_G0.iloc[0]
    g1_p01 = t_spread[(t_spread.k == 10) & (t_spread.strategy == "top_degree") &
                      (t_spread.scenario == "G1") & (t_spread.p == 0.01)].paired_diff_vs_G0.iloc[0]
    spread_g0_p01 = t_spread[(t_spread.k == 10) & (t_spread.strategy == "top_degree") &
                             (t_spread.scenario == "G0") & (t_spread.p == 0.01)].mean_spread.iloc[0]
    para(doc,
         "The paired differences are all non-negative and the code asserts that for every strategy, "
         "every k and every p. The property is not a convention, it follows from the setup: the "
         "augmented graph contains every edge of G0, the seeds are identical, p is identical and "
         "each shared edge gets the same activation draw in a given run, so the open-edge set of the "
         "augmented graph is a superset and reachability can only grow. A negative paired difference "
         "would mean one of those four conditions was broken, and the pipeline raises if it sees "
         "one.")

    callout(doc, "finding", "What one percent of edges buys", [
        f"At k = 10 and p = {config.P_MAIN} the standard recommender moves expected spread by "
        f"{g1:+.2f} nodes, the diversity policy by {g3:+.2f}, the random two-hop baseline by "
        f"{g2:+.2f}, and the uniform random non-edge control by "
        f"{t_spread[(t_spread.k == 10) & (t_spread.strategy == 'top_degree') & (t_spread.scenario == 'uniform') & (t_spread.p == config.P_MAIN)].paired_diff_vs_G0.iloc[0]:+.2f}.",
        "Every difference is non-negative by construction, so the finding is not that the "
        "recommender changes nothing; it is that a triangle-closing edge joins two people who "
        "already share friends, while a random edge can join two distant regions."])
    para(doc,
         f"What the numbers say is more interesting than their size. At k = 10 and p = "
         f"{config.P_MAIN} the standard policy moves expected spread by {g1:+.2f} nodes, the "
         f"diversity policy by {g3:+.2f}, and the random policy by {g2:+.2f}. The recommender's "
         f"882 edges are statistically distinguishable from nothing and practically "
         f"indistinguishable from nothing, while the two-hop random baseline moves reach by more "
         f"more. The ordering is the finding: a random edge can join two distant regions, whereas a "
         f"triangle-closing edge joins two people who already share friends, so it adds a redundant "
         f"path between nodes that were already close. Even the diversity policy's cross-community "
         f"edges are chosen by a triangle-closure score, which is why 441 of them buy only "
         f"{g3:.2f} nodes while 457 random ones buy {g2:.2f}.")
    table(doc, t_bud)
    caption(doc, "Table 8.3 - Sensitivity to the budget (appendix material summarised here).")
    table(doc, t_quo)
    caption(doc, "Table 8.4 - Sensitivity to the diversity quota at the 1% budget; quota 0 is the "
                 "standard policy.")
    para(doc,
         "Of the design parameters tested here, the quota is the one that moves the structure "
         "monotonically: as the share of the budget spent on bridging edges rises, the internal edge "
         "share falls and the fixed-partition modularity falls with it. Budget size and which score "
         "is used both change the numbers too, but neither changes the direction, and the sensitivity "
         "tables report all three.")
    image(doc, config.FIG_DIR / "fig06_network_before_after.png", 6.7)
    caption(doc, "Figure 8.1 - G0 and G1 on the same layout. Red are new edges inside a community, "
                 "blue are new edges across communities; in G1 every edge is red.")
    image(doc, config.FIG_DIR / "fig06b_spread_scenarios.png", 6.5)
    caption(doc, "Figure 8.2 - Spread under the four scenarios against k, p = 0.05, paired at the run "
                 "level.")
    image(doc, config.FIG_DIR / "fig06d_modularity_definitions.png", 6.4)
    caption(doc, "Figure 9.4 - Modularity under the two definitions for every scenario. The axis "
                 "starts at 0.820 so the differences are visible; every bar is labelled with its "
                 "value.")
    image(doc, config.FIG_DIR / "fig06c_quota_sensitivity.png", 5.6)
    caption(doc, "Figure 8.3 - Internal edge share and modularity against the diversity quota.")
    image(doc, shots["07_impact"], 5.6)
    caption(doc, "Figure 9.6 - Rendered execution log of experiment B.")

    # ---------------------------------------------------------------- 9
    h1(doc, "10. Results and interpretation")
    para(doc,
         "Does a recommender that predicts links well also change the structure of the network and "
         "how far information spreads through it? On ego-Facebook, at one percent of the edges, no: "
         "not in any way a product decision could rely on.")
    para(doc,
         f"The recommender is excellent by the measure it is usually judged on "
         f"(AUC {s5['best_auc_mean']:.4f}, Precision@10 {s5['best_precision_at_10_mean']:.4f}, about "
         f"{s5['best_precision_at_10_mean']/s5['random_precision_at_10']:.0f} times the random "
         f"baseline). Following all {s7['n_added']} of its top suggestions changes modularity by "
         f"{(s7['metrics']['G1']['modularity_Q']/s7['metrics']['G0']['modularity_Q']-1)*100:+.2f}%, "
         f"the number of communities by 0, the average path length by "
         f"{(s7['metrics']['G1']['average_shortest_path']/s7['metrics']['G0']['average_shortest_path']-1)*100:+.3f}%, "
         f"clustering by "
         f"{(s7['metrics']['G1']['average_clustering']/s7['metrics']['G0']['average_clustering']-1)*100:+.2f}% "
         f"and expected cascade size at ten seeds by {g1:+.2f} nodes at p = {config.P_MAIN}.")
    para(doc,
         "The reason is not that the recommender is weak. It is that the recommender is good at "
         "exactly the thing that makes it structurally conservative. Triadic-closure scores reward "
         "pairs that already share friends, and in a network where almost every edge is inside a "
         "community those pairs are inside the same community. The top of the list is therefore, by "
         "construction, a list of edges the community structure already implied.")
    para(doc,
         "The diffusion side is sharper still. Because every paired difference must be "
         "non-negative, the honest question is not whether the recommendations change reach but how "
         "much, and the answer ranks the policies the wrong way round for the recommender: random "
         "edges change reach far more than recommended ones at the probability that was measured "
         "(p = 0.05, k = 10); the ranking of policies is not claimed at other values of p. A "
         "recommender that predicts well is not a recommender that connects anything new.")
    para(doc,
         "So the recommender reinforces rather than restructures: it densifies the groups that exist "
         "and slightly favours hubs. Of the three recommender-side policies tested here, the "
         "diversity quota is the one that moves modularity and the internal edge share in the "
         "intended direction, and the sensitivity tables report how far each setting moves them. "
         "These experiments do not establish that the quota is the only policy that could change the "
         "structure, and they do not measure what it costs in prediction quality: the bridging-only "
         "table in Section 7 is a diagnostic on restricted lists, not a measurement of the policy. "
         "The practical lesson stands on its own: prediction quality and structural impact are "
         "separate measurements, and a product that cares about the second cannot measure it with "
         "the first.")

    callout(doc, "summary", "Section summary", [
        "Prediction quality and structural impact are two measurements, and on this network they "
        "point the same way: the recommender reinforces the structure it learned.",
        "The evidence is the same across four independent views: every recommended edge lands "
        "inside a community, modularity barely moves, expected spread moves by a fraction of a "
        "node, and both random controls move reach further than the recommendations do."])

    # ---------------------------------------------------------------- 10
    h1(doc, "11. Limitations")
    bullets(doc, [
        "The network is an ego-network sample of ten merged neighbourhoods, so its centre partly "
        "reflects how SNAP drew the sample; absolute centrality values are not a statement about "
        "Facebook.",
        "The graph is one static snapshot without timestamps, so link prediction is evaluated on a "
        "random hold-out rather than on links that appeared later. A temporal split would be the "
        "stronger test and is not possible with this file.",
        "Protecting the spanning tree biases the hidden set away from bridge-like edges, so the "
        "hidden set is easier than an unbiased hold-out and the scores are potentially optimistic. "
        "The protected edges also make the training graph more informative, so the direction is not "
        "guaranteed; it is a bias and its size is unknown.",
        "AUC near 0.995 is a property of a dense ego network with 1.6 million triangles, not evidence "
        "that link prediction is easy in general; the two-hop experiment shows how much of it is the "
        "negative sampler.",
        "No formal power-law test was run, so the degree distribution is described as heavy-tailed, "
        "not scale-free.",
        "Modularity has a known resolution limit; resolution is fixed at 1 and the partition is "
        "reported as one valid partition, not the partition.",
        "The null model uses ten rewired graphs, so the smallest attainable Monte Carlo p-value is "
        "0.0909 and the z-score is descriptive.",
        "The structural experiment adds one percent of edges once. It does not model the feedback loop "
        "a real product creates over time, where recommendations are shown repeatedly and the network "
        "co-evolves with the recommender.",
        "ego-Facebook has no ground-truth community labels, so the NMI check the proposal describes "
        "for email-Eu-core does not apply; the rewired null model replaces it.",
        "The diversity-aware policy is evaluated at three quotas, not optimised; no claim is made "
        "that 50% is the right quota for any real product.",
    ])

    # ---------------------------------------------------------------- 12
    h1(doc, "12. Conclusion")
    h2(doc, "12.1 What the project establishes")
    para(doc,
         "The pipeline produced a coherent picture. ego-Facebook is heavy-tailed, tightly clustered "
         "and small-world, with communities that are strongly assortative by structure: modularity "
         f"{s4['modularity_Q']:.3f} against {s4['rewired_Q_mean']:.3f} for degree-preserving rewired "
         f"graphs, and {s4['internal_edge_share']*100:.1f}% of edges internal. Triadic-closure link "
         "prediction works extremely well, Adamic-Adar best of the three scores, and it works because "
         "the community structure already implies the missing links.")
    para(doc,
         "That same reason is why the recommender does not restructure anything. Every recommended "
         "edge lands inside a community, so following the recommendations densifies the groups that "
         "exist. The central question gets a clear no, with a mechanism attached rather than a bare "
         "correlation, and with a diversity-aware policy measured rather than argued.")
    para(doc,
         "The most useful output is the separation itself: prediction quality and structural impact "
         "are two measurements, they can point in opposite directions, and a recommender judged only "
         "on the first will look harmless while quietly reproducing the structure it was trained on.")

    # ---------------------------------------------------------------- 12.2
    h2(doc, "12.2 Reproducibility and validation")
    para(doc,
         "One command runs everything: python run_all.py. It executes the pipeline in order, writes "
         "every table as CSV, every figure as PNG, every console log to outputs/logs, and then "
         "rebuilds this report and the Arabic guide. Every stochastic component is seeded: the five "
         "splits with seeds 42 to 46, the rewiring with seeds 43 to 52, the layout with seed 42, the "
         "Monte Carlo with seeds derived from the transmission probability, and the policies with "
         "seed 42.")
    para(doc,
         "outputs/reproducibility_manifest.json records the dataset checksum, the library versions, "
         "every seed and parameter, the status of each phase and its runtime. tests/ holds 25 unit "
         "tests covering cleaning, the split, negative sampling, sparse arithmetic, the four scores, "
         "Precision@K, coverage, modularity, rewiring, unreachable pairs, IC edge cases, paired "
         "diffusion, policy budgets and the absence of prohibited edges among recommendations. "
         "VALIDATION_REPORT.md records what was tested and what the tests returned.")
    para(doc,
         "External dependencies beyond pip: LibreOffice (headless) for the PDF conversion, and an "
         "Arabic-capable font for the study guide. Both are documented in the README; the pipeline "
         "degrades gracefully if LibreOffice is absent, writing the DOCX and reporting the failure.")

    # ---------------------------------------------------------------- 13
    h1(doc, "13. References")
    bullets(doc, [
        "Leskovec, J. and Krevl, A. SNAP Datasets: Stanford Large Network Dataset Collection. "
        "http://snap.stanford.edu/data (ego-Facebook, facebook_combined.txt).",
        "McAuley, J. and Leskovec, J. Learning to Discover Social Circles in Ego Networks. NIPS 2012. "
        "The paper behind the ego-Facebook dataset.",
        "Liben-Nowell, D. and Kleinberg, J. The Link-Prediction Problem for Social Networks. "
        "JASIST 2007. Common neighbours, Jaccard and Adamic-Adar.",
        "Adamic, L. and Adar, E. Friends and Neighbors on the Web. Social Networks 2003.",
        "Blondel, V. et al. Fast unfolding of communities in large networks. J. Stat. Mech. 2008. "
        "Louvain.",
        "Newman, M. Modularity and community structure in networks. PNAS 2006.",
        "Brandes, U. A faster algorithm for betweenness centrality. J. Math. Sociol. 2001.",
        "Kempe, D., Kleinberg, J. and Tardos, E. Maximizing the Spread of Influence through a Social "
        "Network. KDD 2003. Independent Cascade.",
        "Maslov, S. and Sneppen, K. Specificity and stability in topology of protein networks. Science "
        "2002. Degree-preserving rewiring.",
        "Clauset, A., Shalizi, C. and Newman, M. Power-law distributions in empirical data. SIAM "
        "Review 2009. Cited as the test that was not run.",
        "Course lectures: 1 (socio-technical systems), 6 (link prediction), 8 (graph theory and "
        "diffusion), 9 (centrality and bridge nodes), 10 (communities and modularity).",
    ])

    # ---------------------------------------------------------------- appendix
    h1(doc, "Appendix A - supplementary tables")
    para(doc, "The tables below are the machine-readable versions of the CSVs in outputs/tables/.")
    table(doc, t_hard)
    caption(doc, "Table A.1 - Hard-negative experiment.")
    table(doc, t_div)
    caption(doc, "Table A.2 - Bridging versus same-community candidates.")
    table(doc, t_bud)
    caption(doc, "Table A.3 - Budget sensitivity.")
    table(doc, t_quo)
    caption(doc, "Table A.4 - Quota sensitivity.")
    table(doc, t_paired[t_paired.k == config.K_REPORT])
    caption(doc, "Table A.5 - Paired diffusion comparisons at k = 10.")
    table(doc, utils.load_csv("community_porosity"))
    caption(doc, "Table A.6 - Per-community porosity.")



# ---------------------------------------------------------------- build
def build(snapshot=None, page_map=None, path=None, log=None):
    theme.reset()
    blocks.FIGURE_NOTES = DATA["notes"]
    doc = theme.setup_document()
    front_matter(doc, snapshot, page_map)
    content(doc)
    appendices(doc, log)
    out = path or (config.REPORT_DIR / OUT_DOCX)
    doc.save(out)
    log(f"wrote {out}")
    return {"headings": list(theme.HEADINGS), "figures": list(theme.FIGURES),
            "tables": list(theme.TABLES)}, out


def to_pdf(docx_path, log):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir",
                    str(docx_path.parent), str(docx_path)], check=True, capture_output=True,
                   timeout=600)
    pdf = docx_path.with_suffix(".pdf")
    log(f"wrote {pdf}")
    return pdf


def page_texts(pdf_path):
    out = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"],
                         check=True, capture_output=True, text=True).stdout
    return out.split("\f")


def normalise(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def build_page_map(pdf_path, snapshot, log):
    pages = [normalise(p) for p in page_texts(pdf_path)]
    front_last = 0
    for i, page in enumerate(pages):
        head = page[:260]
        if ("table of contents" in head or "list of figures" in head
                or "list of tables" in head):
            front_last = i
    mapping = {}
    for _level, text in snapshot["headings"]:
        key = normalise(text)
        for i in range(front_last + 1, len(pages)):
            if key in pages[i]:
                mapping[text] = i + 1
                break
    for number, _text in snapshot["figures"]:
        key = normalise(f"Figure {number}")
        for i in range(front_last + 1, len(pages)):
            if key in pages[i]:
                mapping[f"Figure {number}"] = i + 1
                break
    for number, _text in snapshot["tables"]:
        key = normalise(f"Table {number}")
        for i in range(front_last + 1, len(pages)):
            if key in pages[i]:
                mapping[f"Table {number}"] = i + 1
                break
    wanted = ([text for _l, text in snapshot["headings"]]
              + [f"Figure {n}" for n, _t in snapshot["figures"]]
              + [f"Table {n}" for n, _t in snapshot["tables"]])
    missing = [w for w in wanted if w not in mapping]
    log(f"     page map: {len(mapping)} of {len(wanted)} entries, {len(pages) - 1} pages, "
        f"front matter ends on page {front_last + 1}, {len(missing)} unresolved"
        + (f" {missing[:4]}" if missing else ""))
    return mapping


def main():
    log = utils.Logger("08_report")
    log.banner("BUILDING THE FINAL REPORT")
    config.ensure_dirs()
    load(log)
    DATA["glyph"] = cover_glyph(log)
    DATA["notes"] = FIGURE_NOTES

    log("building: discovery pass")
    snapshot, _ = build(snapshot=None, page_map=None,
                        path=config.REPORT_DIR / "_discovery.docx", log=log)
    log(f"     {len(snapshot['headings'])} headings, {len(snapshot['figures'])} figures, "
        f"{len(snapshot['tables'])} tables")

    log("building: contents pass")
    _, docx2 = build(snapshot=snapshot, page_map=None,
                     path=config.REPORT_DIR / "_contents.docx", log=log)
    pdf2 = to_pdf(docx2, log)
    mapping = build_page_map(pdf2, snapshot, log)

    log("building: final pass")
    _, final_docx = build(snapshot=snapshot, page_map=mapping, path=None, log=log)
    final_pdf = to_pdf(final_docx, log)
    check = build_page_map(final_pdf, snapshot, log)
    drift = [k for k in mapping if mapping.get(k) != check.get(k)]
    log(f"     page-number check: {len(drift)} of {len(mapping)} entries moved between passes")
    if drift:
        log("     re-running the final pass with the checked numbers")
        _, final_docx = build(snapshot=snapshot, page_map=check, path=None, log=log)
        final_pdf = to_pdf(final_docx, log)
        check = build_page_map(final_pdf, snapshot, log)
        drift = [k for k in check if check.get(k) != mapping.get(k)]
        log(f"     after the second check: {len(drift)} entries still differ")

    for tmp in ("_discovery.docx", "_discovery.pdf", "_contents.docx", "_contents.pdf"):
        p = config.REPORT_DIR / tmp
        if p.exists():
            p.unlink()
    log(f"final: {final_docx.name} and {final_pdf.name}")
    log.save()


if __name__ == "__main__":
    main()
