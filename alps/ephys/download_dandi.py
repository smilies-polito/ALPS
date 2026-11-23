#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 00: download the NWB files of DANDI:000020 (version 0.210913.1639) over HTTP.

Files land in data/dandi/<dandiset>/<version>/sub-*/..., with a download_manifest.tsv;
sizes are checked against the archive. Already complete files are skipped.

    python -m alps.ephys.download_dandi --jobs 6          # whole dandiset (~133 GB)
    python -m alps.ephys.download_dandi --limit 5         # first 5 files, for a smoke test
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple

import requests

API_ROOT_DEFAULT = "https://api.dandiarchive.org/api"

# NOTE: this used to shell out to the `dandi` CLI (`dandi download ... --preserve-tree ...`).
# That call is broken against the pinned dandi==0.55.1 (no --preserve-tree option in that
# release -> exits 1 on every asset, downloads nothing), and upgrading doesn't help: the live
# DANDI archive now requires a client >=0.74.0, and every dandi release >=0.74.0 requires
# Python >=3.10 (>=3.11 for the newest), which the container's Python 3.8 cannot satisfy.
# The REST API itself has no such version gate, so downloads go straight through HTTP instead
# -- verified end-to-end against the live archive: byte-exact size, opens as a valid NWB 2.2.5
# file.


def download_asset(
    api_root: str,
    dandiset: str,
    version: str,
    asset_id: str,
    local_path: str,
    expected_size: Optional[int] = None,
    timeout: int = 120,
    chunk_size: int = 1024 * 1024,
) -> None:
    url = f"{api_root}/dandisets/{dandiset}/versions/{version}/assets/{asset_id}/download/"
    safe_makedirs(os.path.dirname(local_path))
    tmp_path = local_path + ".part"
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    os.replace(tmp_path, local_path)
    if expected_size is not None:
        got = os.path.getsize(local_path)
        if got != int(expected_size):
            os.remove(local_path)
            raise RuntimeError(
                f"Size mismatch for {local_path}: got {got} bytes, expected {expected_size}"
            )


def parse_spec(spec: str) -> Tuple[str, str]:
    """
    Parse "000008:0.211014.0809" -> ("000008", "0.211014.0809")
    """
    if ":" not in spec:
        raise ValueError(f"Bad --spec '{spec}'. Expected dandiset:version (e.g. 000008:0.211014.0809)")
    dandiset, version = spec.split(":", 1)
    dandiset = dandiset.strip()
    version = version.strip()
    if not dandiset or not version:
        raise ValueError(f"Bad --spec '{spec}'. Empty dandiset or version.")
    return dandiset, version


def iter_assets(api_root: str, dandiset: str, version: str, page_size: int = 200) -> List[Dict[str, Any]]:
    url = f"{api_root}/dandisets/{dandiset}/versions/{version}/assets/"
    params = {"page_size": page_size}
    out: List[Dict[str, Any]] = []

    while url:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        out.extend(js.get("results", []))
        url = js.get("next")
        params = None  # next already includes params
    return out


def safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def file_matches_expected(path: str, expected_size: Optional[int]) -> bool:
    if not os.path.exists(path):
        return False
    if expected_size is None:
        # If we don't know expected size, "exists" is good enough for skipping.
        return True
    try:
        return os.path.getsize(path) == int(expected_size)
    except OSError:
        return False


def main() -> None:
    from ..paths import DANDI_DIR, DANDISET, DANDISET_VERSION

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--spec",
        action="append",
        default=None,
        help=f"Dandiset+version as dandiset:version (repeatable; default {DANDISET}:{DANDISET_VERSION})",
    )
    ap.add_argument("--out_root", default=str(DANDI_DIR), help=f"Root output directory (default: {DANDI_DIR})")
    ap.add_argument("--ext", default=".nwb", help="File extension filter (default: .nwb)")
    ap.add_argument("--jobs", type=int, default=6, help="Parallel HTTP download workers")
    ap.add_argument("--limit", type=int, default=0, help="If >0, download only first N matching assets per spec")
    ap.add_argument("--api_root", default=API_ROOT_DEFAULT, help="DANDI API root")
    args = ap.parse_args()
    args.spec = args.spec or [f"{DANDISET}:{DANDISET_VERSION}"]

    ext = args.ext.lower()

    safe_makedirs(args.out_root)

    for spec in args.spec:
        dandiset, version = parse_spec(spec)

        out_dir = os.path.join(args.out_root, f"{dandiset}", f"{version}")
        safe_makedirs(out_dir)

        print(f"\n=== {dandiset} / {version} ===")
        print(f"[INFO] Output dir: {out_dir}")
        print(f"[INFO] Listing assets via API: {args.api_root}")

        assets = iter_assets(args.api_root, dandiset, version, page_size=200)
        matches = [a for a in assets if str(a.get("path", "")).lower().endswith(ext)]

        if not matches:
            print(f"[WARN] No assets ending with {ext} found for {dandiset}/{version}", file=sys.stderr)
            continue

        if args.limit and args.limit > 0:
            matches = matches[: args.limit]

        # Write manifest for reproducibility
        manifest_tsv = os.path.join(out_dir, "download_manifest.tsv")
        with open(manifest_tsv, "w", encoding="utf-8") as f:
            f.write("asset_id\tpath\tsize\tdownload_url\n")
            for a in matches:
                asset_id = a.get("asset_id")
                path = a.get("path", "")
                size = a.get("size", "")
                url = f"{args.api_root}/dandisets/{dandiset}/versions/{version}/assets/{asset_id}/download/"
                f.write(f"{asset_id}\t{path}\t{size}\t{url}\n")

        print(f"[INFO] Matching assets: {len(matches)}")
        print(f"[INFO] Wrote manifest: {manifest_tsv}")

        # Resolve which assets still need downloading (skip ones already present/correct).
        to_fetch: List[Tuple[int, Dict[str, Any], str]] = []
        for i, a in enumerate(matches, start=1):
            rel_path = a.get("path", "")
            expected_size = a.get("size", None)
            local_path = os.path.join(out_dir, rel_path)

            if file_matches_expected(local_path, expected_size):
                print(f"[{i}/{len(matches)}] SKIP (exists): {rel_path}")
                continue
            to_fetch.append((i, a, local_path))

        # Download the rest over plain HTTP, in parallel (--jobs workers).
        def _fetch(item: Tuple[int, Dict[str, Any], str]) -> Tuple[int, str, Optional[str]]:
            i, a, local_path = item
            rel_path = a.get("path", "")
            try:
                download_asset(
                    args.api_root, dandiset, version,
                    a["asset_id"], local_path, expected_size=a.get("size", None),
                )
                return i, rel_path, None
            except Exception as exc:  # noqa: BLE001 - surfaced to the user below
                return i, rel_path, str(exc)

        errors: List[Tuple[str, str]] = []
        max_workers = max(1, int(args.jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_fetch, item) for item in to_fetch]
            for fut in as_completed(futures):
                i, rel_path, err = fut.result()
                if err is None:
                    print(f"[{i}/{len(matches)}] DL: {rel_path}")
                else:
                    print(f"[{i}/{len(matches)}] FAILED: {rel_path} -> {err}", file=sys.stderr)
                    errors.append((rel_path, err))

        if errors:
            print(f"[ERROR] {len(errors)} asset(s) failed to download for {dandiset}/{version}", file=sys.stderr)
            for rel_path, err in errors:
                print(f"  - {rel_path}: {err}", file=sys.stderr)
            raise SystemExit(1)

        print(f"[DONE] {dandiset}/{version}")

    print("\nAll requested specs processed.")


if __name__ == "__main__":
    main()
