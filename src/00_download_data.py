#!/usr/bin/env python3
"""Step 0 - Download the raw dataset (idempotent).

ego-Facebook, Stanford SNAP: an undirected friendship network of 4,039 nodes
and 88,234 edges, collected from 10 ego networks that share nodes.
"""
import gzip
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils


def main():
    log = utils.Logger("00_download_data")
    log.banner("STEP 0 - ACQUIRE THE RAW NETWORK (SNAP ego-Facebook)")
    config.ensure_dirs()

    if config.RAW_FILE.exists():
        log(f"Raw file already present: {config.RAW_FILE}")
    else:
        url = config.DATASET_URL
        log(f"Downloading {url}")
        gz = config.RAW_DIR / "facebook_combined.txt.gz"
        urllib.request.urlretrieve(url, gz)
        log(f"Downloaded {gz.stat().st_size:,} bytes (gzip)")
        with gzip.open(gz, "rb") as fh:
            data = fh.read()
        config.RAW_FILE.write_bytes(data)
        gz.unlink()
        log(f"Decompressed to {config.RAW_FILE} ({config.RAW_FILE.stat().st_size:,} bytes)")

    with config.RAW_FILE.open() as fh:
        lines = [ln for ln in fh if ln.strip()]
    log(f"Edge list lines: {len(lines):,}")
    log(f"First line: {lines[0].strip()}   Last line: {lines[-1].strip()}")
    log("")
    log("Expected for ego-Facebook: 4,039 nodes / 88,234 undirected edges.")
    log.save()


if __name__ == "__main__":
    main()
