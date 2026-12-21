#!/usr/bin/env python3
"""Download CESM2 (r4i1p1f1) daily tas and pr for SSP2-4.5 and SSP5-8.5, 2025-2100, from ESGF."""
from __future__ import annotations

import os

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

IMAGES = Path(os.environ.get("FUT_DATA", Path(__file__).resolve().parents[2] / "data/raw/cesm2"))
VAR = os.environ.get("CESM2_VAR", "tas")
MANIFEST = IMAGES / f"{VAR}_manifest_projection.json"
MANIFEST_ALL = IMAGES / f"{VAR}_manifest_all.json"
PROGRESS = IMAGES / f"{VAR}_download_progress.json"
LOG = IMAGES / f"{VAR}_download_progress.log"

SOURCE_ID = "CESM2"
VARIANT = "r4i1p1f1"
EXPERIMENTS = ["ssp245", "ssp585"]
USER_T_CHUNKS = [
    "20250101-20341231",
    "20350101-20441231",
    "20450101-20541231",
    "20550101-20641231",
    "20650101-20741231",
    "20750101-20841231",
    "20850101-20941231",
    "20950101-21010101",
]


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def write_progress(pct: float, detail: dict) -> None:
    payload = {
        "percent": round(float(pct), 1),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        **detail,
    }
    PROGRESS.write_text(json.dumps(payload, indent=2))


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def refresh_manifest() -> list[dict]:
    """Query ESGF (intake-esgf) and write projection manifest."""
    import intake_esgf
    from intake_esgf import ESGFCatalog

    cache = IMAGES / "_esgf_cache"
    IMAGES.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    intake_esgf.conf.set(local_cache=[str(cache)], confirm_download=False, num_threads=1)

    cat = ESGFCatalog()
    cat.search(
        source_id=SOURCE_ID,
        experiment_id=EXPERIMENTS,
        variant_label=VARIANT,
        table_id="day",
        variable_id=VAR,
    )
    raw = cat._get_file_info(quiet=True)

    by_name: dict[str, dict] = {}
    for info in raw:
        name = Path(info["path"]).name
        urls = info.get("HTTPServer") or []
        prefer = next((u for u in urls if "ucar.edu" in u), urls[0] if urls else None)
        prev = by_name.get(name)
        if prev is None or ("ucar.edu" in (prefer or "") and "ucar.edu" not in (prev.get("url") or "")):
            exp = "ssp245" if "ssp245" in name else "ssp585"
            chunk = name.replace(".nc", "").split("_")[-1]
            by_name[name] = {
                "name": name,
                "experiment": exp,
                "chunk": chunk,
                "size": int(info["size"]),
                "url": prefer,
                "checksum": info.get("checksum"),
                "checksum_type": info.get("checksum_type"),
                "path": str(info["path"]),
                "version": next((p for p in Path(str(info["path"])).parts if p.startswith("v20")), "v20200528"),
                "file_start": str(info.get("file_start")),
                "file_end": str(info.get("file_end")),
                "needed_for_projection": chunk in USER_T_CHUNKS,
            }

    all_files = sorted(by_name.values(), key=lambda x: (x["experiment"], x["chunk"]))
    proj = [f for f in all_files if f["needed_for_projection"]]
    MANIFEST_ALL.write_text(json.dumps(all_files, indent=2))
    MANIFEST.write_text(json.dumps(proj, indent=2))
    log(f"Manifest refreshed: {len(proj)} projection files, {sum(f['size'] for f in proj)/1e9:.2f} GB")
    return proj


def load_manifest(refresh: bool = False) -> list[dict]:
    if refresh or not MANIFEST.exists():
        return refresh_manifest()
    files = json.loads(MANIFEST.read_text())
    return [f for f in files if f.get("needed_for_projection", True)]


def local_bytes(files: list[dict]) -> tuple[int, int, list[str]]:
    """Return (completed_bytes, partial_bytes, missing_names)."""
    done = 0
    partial = 0
    missing = []
    for f in files:
        dest = IMAGES / f["experiment"] / VAR / f["name"]
        part = dest.with_suffix(dest.suffix + ".part")
        size = int(f["size"])
        if dest.exists() and dest.stat().st_size == size:
            done += size
        else:
            missing.append(f["name"])
            if part.exists():
                partial += part.stat().st_size
    return done, partial, missing


def print_status(files: list[dict]) -> None:
    total = sum(int(f["size"]) for f in files)
    done, partial, missing = local_bytes(files)
    overall = done + partial
    pct = 100.0 * overall / total if total else 0.0
    print(f"CESM2 daily {VAR} download status")
    print(f"  total:     {len(files)} files, {total/1e9:.2f} GB")
    print(f"  complete:  {(len(files)-len(missing))}/{len(files)} files, {done/1e9:.2f} GB")
    print(f"  in-flight: {partial/1e9:.2f} GB (.part)")
    print(f"  progress:  {pct:.1f}%  ({overall/1e9:.2f}/{total/1e9:.2f} GB)")
    if PROGRESS.exists():
        try:
            meta = json.loads(PROGRESS.read_text())
            print(f"  last update: {meta.get('updated')}  current={meta.get('current_file')}")
        except Exception:
            pass
    if missing:
        print(f"  remaining: {len(missing)} files")
        for n in missing[:5]:
            print(f"    - {n}")
        if len(missing) > 5:
            print(f"    ... +{len(missing)-5} more")


def mirror_urls(f: dict) -> list[str]:
    name = f["name"]
    exp = f["experiment"]
    rel = f"CMIP6/ScenarioMIP/NCAR/CESM2/{exp}/r4i1p1f1/day/{VAR}/gn/{f.get("version","v20200528")}/{name}"
    urls = [
        f.get("url"),
        f"http://esgf-data.ucar.edu/thredds/fileServer/esg_dataroot/{rel}",
        f"https://esgf-node.ornl.gov/thredds/fileServer/css03_data/{rel}",
        f"https://esgf.ceda.ac.uk/thredds/fileServer/esg_cmip6/{rel}",
    ]
    out, seen = [], set()
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def download_one(
    url: str,
    dest: Path,
    expected_size: int,
    expected_sha: str | None,
    bytes_done_before: int,
    total_bytes: int,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and dest.stat().st_size == expected_size:
        if expected_sha and sha256_file(dest) != expected_sha:
            log(f"  checksum mismatch, re-download: {dest.name}")
            dest.unlink()
        else:
            log(f"  skip (ok): {dest.name}")
            return

    headers = {"User-Agent": "cmip6-download/1.1"}
    mode = "wb"
    existing = 0
    if tmp.exists():
        existing = tmp.stat().st_size
        if 0 < existing < expected_size:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
            log(f"  resume at {existing/1e9:.2f} GB")
        else:
            tmp.unlink()
            existing = 0

    req = urllib.request.Request(url, headers=headers)
    last_tick = int(100.0 * (bytes_done_before + existing) / total_bytes) if total_bytes else -1
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, mode) as out:
        # If server ignored Range and sent full body, restart file
        if "Range" in headers and r.status == 200:
            out.close()
            tmp.unlink(missing_ok=True)
            with open(tmp, "wb") as out2:
                existing = 0
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    out2.write(chunk)
                    existing = out2.tell()
                    pct = 100.0 * (bytes_done_before + existing) / total_bytes
                    tick = int(pct)
                    if tick != last_tick and tick >= 1:
                        last_tick = tick
                        log(
                            f"PROGRESS {tick}%  ({(bytes_done_before+existing)/1e9:.2f}/{total_bytes/1e9:.2f} GB)  "
                            f"file={dest.name} ({existing/1e9:.2f}/{expected_size/1e9:.2f} GB)"
                        )
                        write_progress(
                            pct,
                            {
                                "bytes_done": bytes_done_before + existing,
                                "bytes_total": total_bytes,
                                "current_file": dest.name,
                                "current_file_bytes": existing,
                                "current_file_size": expected_size,
                                "status": "running",
                            },
                        )
            # fall through to verify
        else:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                existing = tmp.stat().st_size
                pct = 100.0 * (bytes_done_before + existing) / total_bytes
                tick = int(pct)
                if tick != last_tick and tick >= 1:
                    last_tick = tick
                    log(
                        f"PROGRESS {tick}%  ({(bytes_done_before+existing)/1e9:.2f}/{total_bytes/1e9:.2f} GB)  "
                        f"file={dest.name} ({existing/1e9:.2f}/{expected_size/1e9:.2f} GB)"
                    )
                    write_progress(
                        pct,
                        {
                            "bytes_done": bytes_done_before + existing,
                            "bytes_total": total_bytes,
                            "current_file": dest.name,
                            "current_file_bytes": existing,
                            "current_file_size": expected_size,
                            "status": "running",
                        },
                    )

    if tmp.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch {dest.name}: got {tmp.stat().st_size}, expected {expected_size}")
    if expected_sha and sha256_file(tmp) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch {dest.name}")
    tmp.replace(dest)


def run_download(files: list[dict]) -> int:
    for ssp in EXPERIMENTS:
        (IMAGES / ssp / VAR).mkdir(parents=True, exist_ok=True)

    total = sum(int(f["size"]) for f in files)
    done, partial, _ = local_bytes(files)
    log(f"Downloading {len(files)} files, {total/1e9:.2f} GB total (resume-safe)")
    log(f"Already complete: {done/1e9:.2f} GB | partial: {partial/1e9:.2f} GB")
    write_progress(
        100.0 * (done + partial) / total if total else 0.0,
        {"bytes_done": done + partial, "bytes_total": total, "status": "starting"},
    )

    completed_before = 0
    for i, f in enumerate(files, 1):
        dest = IMAGES / f["experiment"] / VAR / f["name"]
        size = int(f["size"])
        log(f"[{i}/{len(files)}] {f['experiment']} {f['name']} ({size/1e9:.3f} GB)")

        if dest.exists() and dest.stat().st_size == size:
            completed_before += size
            continue

        ok = False
        last_err: Exception | None = None
        for url in mirror_urls(f):
            try:
                log(f"  GET {url}")
                download_one(url, dest, size, f.get("checksum"), completed_before, total)
                ok = True
                break
            except Exception as e:
                last_err = e
                log(f"  failed: {type(e).__name__}: {e}")

        if not ok:
            write_progress(
                100.0 * completed_before / total,
                {
                    "bytes_done": completed_before,
                    "bytes_total": total,
                    "status": "error",
                    "error": str(last_err),
                    "failed_file": f["name"],
                },
            )
            log(f"FAILED {f['name']}: {last_err}")
            return 2

        completed_before += size
        pct = 100.0 * completed_before / total
        log(f"PROGRESS {int(pct)}%  completed {f['name']}")
        write_progress(
            pct,
            {
                "bytes_done": completed_before,
                "bytes_total": total,
                "status": "running",
                "last_completed": f["name"],
            },
        )

    write_progress(100.0, {"bytes_done": total, "bytes_total": total, "status": "done"})
    log("PROGRESS 100%  ALL DONE")
    print_status(files)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Print progress and exit")
    parser.add_argument("--refresh-manifest", action="store_true", help="Re-query ESGF file list")
    args = parser.parse_args(argv)

    try:
        files = load_manifest(refresh=args.refresh_manifest)
    except Exception as e:
        print(f"Could not load/refresh manifest: {e}", file=sys.stderr)
        if MANIFEST.exists():
            files = [f for f in json.loads(MANIFEST.read_text()) if f.get("needed_for_projection", True)]
            print("Using existing pr_manifest_projection.json", file=sys.stderr)
        else:
            return 1

    if args.status:
        print_status(files)
        return 0

    return run_download(files)


if __name__ == "__main__":
    sys.exit(main())
