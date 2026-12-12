#!/usr/bin/env python3
"""Run the whole project with one command:  python run_all.py

Order matters: every step reads the files the previous one wrote.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

MANIFEST = "outputs/reproducibility_manifest.json"

STEPS = [
    ("00_download_data.py", "acquire the SNAP ego-Facebook network"),
    ("01_preprocess.py", "clean, keep the largest component, hide 10% of the edges"),
    ("02_graph_model.py", "Step 1 - graph model, statistics, degree distribution"),
    ("02b_layout.py", "cache the spring layout (checksum keyed)"),
    ("03_centrality.py", "Step 2 - four centrality measures, bridge nodes, layout"),
    ("04_communities.py", "Step 3 - Louvain, rewired null model, homophily"),
    ("05_link_prediction.py", "Step 4 - three scores plus two baselines, AUC and Precision@10"),
    ("06_diffusion.py", "Step 5 - Independent Cascade, four seed strategies"),
    ("07_impact.py", "Step 6 - add the recommendations and re-measure everything"),
    ("08_report.py", "build the DOCX report and convert it to PDF"),
]

TESTS = [("tests", "unit tests: python -m pytest tests -q")]


def _clean_start():
    """True only when nothing from an earlier build is on disk.

    The flag is measured, not asserted: a run that begins with tables or
    processed data already present is a partial run and says so.
    """
    tables = ROOT / "outputs" / "tables"
    processed = ROOT / "data" / "processed"
    has_tables = tables.is_dir() and any(tables.glob("*.csv"))
    has_processed = processed.is_dir() and any(processed.iterdir())
    return not (has_tables or has_processed)


def _manifest(entries, ok, t0, wanted, clean_at_start, started_at):
    """Write what actually ran: versions, seeds, parameters, status, runtime."""
    import json
    import platform
    try:
        import matplotlib
        import networkx
        import numpy
        import pandas
        import scipy
        import sklearn
        versions = {"python": platform.python_version(), "numpy": numpy.__version__,
                    "pandas": pandas.__version__, "scipy": scipy.__version__,
                    "networkx": networkx.__version__, "scikit-learn": sklearn.__version__,
                    "matplotlib": matplotlib.__version__}
    except Exception as exc:  # noqa: BLE001
        versions = {"error": str(exc)}
    sys.path.insert(0, str(SRC))
    try:
        import config
        params = {k: getattr(config, k) for k in dir(config)
                  if k.isupper() and isinstance(getattr(config, k), (int, float, str, tuple, list))}
        checksum = json.loads((ROOT / "outputs" / "tables" /
                               "summary_01_preprocess.json").read_text()).get("sha256")
    except Exception as exc:  # noqa: BLE001
        params, checksum = {"error": str(exc)}, None
    import datetime
    path = ROOT / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = {}
    if path.exists() and not clean_at_start:
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            previous = {}
    # A run that starts from an empty outputs/ begins a new manifest generation.
    run_id = started_at if clean_at_start else (previous.get("run_id") or started_at)
    phases = {p["phase"]: p for p in previous.get("phases", [])}
    for e in entries:
        phases[e["phase"]] = e
    segments = list(previous.get("segments_list", []))
    segments.append({
        "index": len(segments) + 1,
        "started_at": started_at,
        "requested_steps": wanted if wanted else "all",
        "phases_run": [e["phase"] for e in entries],
        "status": "ok" if (ok and all(e["status"] == "ok" for e in entries)) else "failed",
        "clean_at_start": bool(clean_at_start),
        "seconds": round(time.perf_counter() - t0, 1),
    })
    expected = list(previous.get("phases_expected", []))
    for script, _ in STEPS:
        if selected(script, wanted) and script not in expected:
            expected.append(script)
    missing = [name for name in expected if name not in phases]
    all_ok = (all(p["status"] == "ok" for p in phases.values())
              and all(seg["status"] == "ok" for seg in segments)
              and not missing)
    out = {
        "run_id": run_id,
        "clean_run": bool(segments[0]["clean_at_start"]),
        "clean_run_definition": ("true only when the first segment of this manifest "
                                 "started with no outputs/tables/*.csv and an empty "
                                 "data/processed/"),
        "dataset": "ego-Facebook (SNAP), facebook_combined.txt",
        "dataset_sha256": checksum,
        "versions": versions,
        "parameters": params,
        "segments": len(segments),
        "segments_list": segments,
        "phases_expected": expected,
        "phases_missing": missing,
        "phases": [phases[k] for k in sorted(phases)],
        "all_phases_ok": bool(all_ok),
        "all_phases_ok_definition": ("every recorded phase status is ok, every segment is "
                                     "ok, and phases_missing is empty"),
        "last_segment_seconds": round(time.perf_counter() - t0, 1),
        "external_dependencies": ["LibreOffice (headless) for PDF conversion",
                                  "and the fonts the report uses",
                                  "pytest for tests/ (optional, not needed by the pipeline)"],
    }
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nmanifest: {path}  ({len(out['phases'])} phases recorded, "
          f"{out['segments']} segment(s), clean_run={out['clean_run']}, "
          f"all_phases_ok={out['all_phases_ok']})")


def selected(script, wanted):
    """--steps accepts a comma separated list of prefixes, e.g. --steps 00,01,02."""
    return not wanted or any(script.startswith(w) for w in wanted)


def main():
    wanted = None
    if "--steps" in sys.argv:
        wanted = [x.strip() for x in sys.argv[sys.argv.index("--steps") + 1].split(",") if x.strip()]
    import datetime
    t0 = time.perf_counter()
    started_at = datetime.datetime.now().isoformat(timespec="seconds")
    clean_at_start = _clean_start()
    entries = []
    ok = True
    for script, what in STEPS:
        if not selected(script, wanted):
            continue
        print(f"\n{'=' * 78}\n>>> {script}  --  {what}\n{'=' * 78}", flush=True)
        t = time.perf_counter()
        res = subprocess.run([sys.executable, str(SRC / script)], cwd=str(ROOT))
        dt = round(time.perf_counter() - t, 1)
        entries.append({"phase": script, "what": what, "status": "ok" if res.returncode == 0
                        else f"failed ({res.returncode})", "seconds": dt})
        if res.returncode != 0:
            _manifest(entries, False, t0, wanted, clean_at_start, started_at)
            sys.exit(f"\n!! {script} failed with exit code {res.returncode}")
        print(f"<<< {script} finished in {dt} s", flush=True)
    _manifest(entries, True, t0, wanted, clean_at_start, started_at)
    print(f"\nAll steps finished in {time.perf_counter() - t0:.1f} s.")
    print(f"Tables : {ROOT / 'outputs' / 'tables'}")
    print(f"Figures: {ROOT / 'outputs' / 'figures'}")
    print(f"Logs   : {ROOT / 'outputs' / 'logs'}")
    print(f"Report : {ROOT / 'report'}")


if __name__ == "__main__":
    main()
