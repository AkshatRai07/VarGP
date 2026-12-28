#!/usr/bin/env python3
"""Download experimental (AME) and theoretical nuclear mass tables.

Uses only the Python standard library so it can run before `pip install`.

Default behavior downloads development datasets into `data/raw/`:
  - ame2016   : AME2016 evaluated experimental masses (IAEA AMDC)
  - ame2020   : AME2020 evaluated experimental masses (IAEA AMDC)
  - frdm2012  : FRDM(2012) masses & deformations (FRIB BMEX database)
  - ws4       : Weizsacker-Skyrme WS4 mass table (IMQMD)
  - dz        : Duflo-Zuker mass table (nucleardatapy / 1995-DZ)
  - hfb24     : Brussels-Montreal HFB-24 Skyrme-HFB mass table (FRIB BMEX)
  - bskg3     : Brussels-Skyrme-on-a-Grid BSkG3 3D-HFB mass table (nucleardatapy)
  - bskg3     : Brussels-Skyrme-on-a-Grid BSkG4 3D-HFB mass table (nucleardatapy)
  - unedf1    : UNEDF1 Skyrme EDF mass table (FRIB BMEX)
  - drhbc     : DRHBc relativistic mass table, full Z=8..120 chart (arXiv:2610.04886 anc)

Notes:
  - LDM / SEMF is analytical and computed in `src/data/baselines.py` (no download).
  - AME2026 (`ame2026`) is kept in `data/blind/` and is not downloaded unless
    `--include-blind` is explicitly passed, protecting the final blind test.

Examples:
  python data/fetch_data.py
  python data/fetch_data.py --only frdm2012 dz hfb24 bskg3 drhbc
  python data/fetch_data.py --list
  python data/fetch_data.py --include-blind --only ame2026
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
BLIND_DIR = DATA_DIR / "blind"
MANIFEST_PATH = RAW_DIR / "manifest.json"

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
TIMEOUT_SEC = 20

BMEX_RAW = "https://raw.githubusercontent.com/massexplorer/bmex-db/main/model_csvs"
NUCLEARDATAPY_THEORY = (
    "https://raw.githubusercontent.com/jeromemargueron/nucleardatapy/main/"
    "version-1.1/nucleardatapy/data/nuclei/masses/Theory"
)

ALL_DEV_DATASETS = [
    "ame2016",
    "ame2020",
    "frdm2012",
    "ws4",
    "dz",
    "hfb24",
    "bskg3",
    "bskg4",
    "unedf1",
    "drhbc",
]

DATASET_DESCRIPTIONS = {
    "ame2016": "AME2016 experimental atomic mass table (mass16.txt)",
    "ame2020": "AME2020 experimental atomic mass table (mass_1.mas20.txt)",
    "frdm2012": "FRDM(2012) macroscopic-microscopic masses & deformations (FRIB BMEX)",
    "ws4": "WS4 macroscopic-microscopic mass table (Wang et al. 2014, IMQMD)",
    "dz": "Duflo-Zuker mass table (1995-DZ, nucleardatapy)",
    "hfb24": "HFB-24 Skyrme-HFB mass table (FRIB BMEX)",
    "bskg3": "BSkG3 3D Skyrme-HFB mass table (2023-BSkG3, nucleardatapy)",
    "bskg4": "BSkG4 3D Skyrme-HFB mass table (2025-BSkG4, nucleardatapy)",
    "unedf1": "UNEDF1 Skyrme EDF mass table (FRIB BMEX)",
    "drhbc": "DRHBc relativistic mass table, Z=8..120 (arXiv:2610.04886 anc)",
    "ame2026": "[BLIND] AME2026 experimental masses (requires --include-blind)",
}


def _make_request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def _legacy_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        ctx.set_ciphers("DEFAULT:@SECLEVEL=1")
    except ssl.SSLError:
        pass
    return ctx


def _open_url(url: str, timeout: int = TIMEOUT_SEC):
    req = _make_request(url)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLError) or "SSL" in str(exc):
            return urllib.request.urlopen(req, timeout=timeout, context=_legacy_ssl_context())
        raise


def fetch_text(url: str, timeout: int = TIMEOUT_SEC) -> str:
    with _open_url(url, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def _looks_like_html(payload: bytes) -> bool:
    head = payload[:512].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html", b"<head", b"<!--"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_hrefs(html: str, base_url: str, pattern: str) -> list[str]:
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.IGNORECASE)
    regex = re.compile(pattern, flags=re.IGNORECASE)
    found: list[str] = []
    seen: set[str] = set()
    for href in hrefs:
        if regex.search(href):
            full = urllib.parse.urljoin(base_url, href)
            if full not in seen:
                seen.add(full)
                found.append(full)
    return found


def download_file(
    urls: Iterable[str],
    dest: Path,
    *,
    force: bool = False,
    min_bytes: int = 10_000,
    decompress_gz: bool = True,
) -> dict | None:
    """Download from candidate URLs into `dest`, validating size and non-HTML content."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes and not force:
        print(f"  [skip] {dest.relative_to(DATA_DIR.parent)} already exists ({dest.stat().st_size:,} bytes)")
        return {
            "path": str(dest.relative_to(DATA_DIR.parent)),
            "status": "cached",
            "size_bytes": dest.stat().st_size,
            "sha256": _sha256(dest),
        }

    errors: list[str] = []
    seen: set[str] = set()
    for url in urls:
        if not url or url in seen:
            continue
        seen.add(url)
        try:
            print(f"  [get ] {url}")
            with _open_url(url) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                errors.append(f"{url}: file too small ({len(data)} bytes < {min_bytes})")
                continue
            if _looks_like_html(data):
                errors.append(f"{url}: returned HTML page instead of data file")
                continue

            is_gz_magic = data[:2] == b"\x1f\x8b"
            if decompress_gz and is_gz_magic and dest.suffix != ".gz":
                data = gzip.decompress(data)

            dest.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            print(f"  [ ok ] saved {dest.relative_to(DATA_DIR.parent)} ({len(data):,} bytes)")
            return {
                "path": str(dest.relative_to(DATA_DIR.parent)),
                "source_url": url,
                "status": "downloaded",
                "size_bytes": len(data),
                "sha256": sha,
                "fetched_utc": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc}")

    print(f"  [fail] could not download {dest.name}:")
    for err in errors:
        print(f"         - {err}")
    return None


def fetch_ame2016(force: bool) -> list[dict]:
    res = download_file(
        [
            "https://www-nds.iaea.org/amdc/ame2016/mass16.txt",
            "http://amdc.impcas.ac.cn/masstables/Ame2016/mass16.txt",
        ],
        RAW_DIR / "ame2016" / "mass16.txt",
        force=force,
    )
    return [res] if res else []


def fetch_ame2020(force: bool) -> list[dict]:
    res = download_file(
        [
            "https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt",
            "http://amdc.impcas.ac.cn/masstables/Ame2020/mass_1.mas20.txt",
        ],
        RAW_DIR / "ame2020" / "mass_1.mas20.txt",
        force=force,
    )
    return [res] if res else []


def fetch_ame2026_blind(force: bool) -> list[dict]:
    print("\n  !!! WARNING: Fetching AME2026 into data/blind/ !!!")
    print("  Keep this directory sealed until all model/kernel choices are frozen.\n")
    candidates = [
        "https://www-nds.iaea.org/amdc/ame2026/mass_1.mas26.txt",
        "https://www-nds.iaea.org/amdc/ame2026/mass_1.mas26",
        "http://amdc.impcas.ac.cn/masstables/Ame2026/mass_1.mas26.txt",
        "http://amdc.impcas.ac.cn/masstables/Ame2026/mass_1.mas26",
    ]
    for index_url in ("https://www-nds.iaea.org/amdc/", "https://www-nds.iaea.org/amdc/ame2026/"):
        try:
            html = fetch_text(index_url)
            candidates.extend(extract_hrefs(html, index_url, r"mass.*26"))
        except Exception:
            pass
    res = download_file(candidates, BLIND_DIR / "ame2026" / "mass_1.mas26.txt", force=force)
    return [res] if res else []


def fetch_frdm2012(force: bool) -> list[dict]:
    res = download_file(
        [
            f"{BMEX_RAW}/FRDM12.csv",
            "https://t2.lanl.gov/nis/molleretal/publications/ADNDT-FRDM2012-TABLE.dat",
        ],
        RAW_DIR / "frdm2012" / "FRDM12.csv",
        force=force,
    )
    return [res] if res else []


def fetch_ws4(force: bool) -> list[dict]:
    res = download_file(
        [
            "http://www.imqmd.com/mass/WS4.txt",
            "https://www.imqmd.com/mass/WS4.txt",
        ],
        RAW_DIR / "ws4" / "WS4.txt",
        force=force,
    )
    return [res] if res else []


def fetch_dz(force: bool) -> list[dict]:
    res = download_file(
        [f"{NUCLEARDATAPY_THEORY}/1995-DZ.txt"],
        RAW_DIR / "dz" / "1995-DZ.txt",
        force=force,
    )
    return [res] if res else []


def fetch_hfb24(force: bool) -> list[dict]:
    res = download_file(
        [
            f"{BMEX_RAW}/HFB24.csv",
            f"{NUCLEARDATAPY_THEORY}/2013-HFB24.txt",
        ],
        RAW_DIR / "hfb24" / "HFB24.csv",
        force=force,
    )
    return [res] if res else []


def fetch_bskg3(force: bool) -> list[dict]:
    res = download_file(
        [f"{NUCLEARDATAPY_THEORY}/2023-BSkG3.txt"],
        RAW_DIR / "bskg3" / "2023-BSkG3.txt",
        force=force,
    )
    return [res] if res else []


def fetch_bskg4(force: bool) -> list[dict]:
    res = download_file(
        [f"{NUCLEARDATAPY_THEORY}/2025-BSkG4.txt"],
        RAW_DIR / "bskg4" / "2025-BSkG4.txt",
        force=force,
    )
    return [res] if res else []


def fetch_unedf1(force: bool) -> list[dict]:
    res = download_file(
        [f"{BMEX_RAW}/UNEDF1.csv"],
        RAW_DIR / "unedf1" / "UNEDF1.csv",
        force=force,
    )
    return [res] if res else []


def fetch_drhbc(force: bool) -> list[dict]:
    """Fetch DRHBc mass table ancillary file from arXiv (Part III: Z=8..120)."""
    out_dir = RAW_DIR / "drhbc"
    candidates = [
        "https://arxiv.org/src/2610.04886v1/anc/Supplementary_material.txt",
        "https://arxiv.org/src/2402.02935v4/anc/Supplementary_material.txt",
        "https://arxiv.org/src/2201.03216v1/anc/Supplementary_material.txt",
    ]
    # Also dynamically discover latest version link on arXiv abstract page
    try:
        abs_url = "https://arxiv.org/abs/2610.04886"
        html = fetch_text(abs_url)
        discovered = extract_hrefs(html, abs_url, r"/src/2610\.04886[^/]+/anc/.+")
        candidates = discovered + candidates
    except Exception:
        pass

    res = download_file(
        candidates,
        out_dir / "DRHBc_part3_Supplementary_material.txt",
        force=force,
    )
    return [res] if res else []


FETCHERS = {
    "ame2016": fetch_ame2016,
    "ame2020": fetch_ame2020,
    "frdm2012": fetch_frdm2012,
    "ws4": fetch_ws4,
    "dz": fetch_dz,
    "hfb24": fetch_hfb24,
    "bskg3": fetch_bskg3,
    "bskg4": fetch_bskg4,
    "unedf1": fetch_unedf1,
    "drhbc": fetch_drhbc,
    "ame2026": fetch_ame2026_blind,
}


def save_manifest(results: dict[str, list[dict]]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if MANIFEST_PATH.exists():
        try:
            existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.setdefault("datasets", {})
    for name, files in results.items():
        if name == "ame2026":
            continue
        if files:
            existing["datasets"][name] = files
    existing["updated_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST_PATH.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch experimental (AME) and theoretical nuclear mass tables."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(FETCHERS.keys()),
        help="Download only the specified dataset(s).",
    )
    parser.add_argument(
        "--include-blind",
        action="store_true",
        help="Allow downloading AME2026 into data/blind/ (off by default to prevent leakage).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available datasets and exit.",
    )
    args = parser.parse_args()

    if args.list:
        print("Available datasets:")
        for key, desc in DATASET_DESCRIPTIONS.items():
            print(f"  {key:<10} - {desc}")
        print("\nNote: LDM/SEMF is analytical (computed in src/data/baselines.py).")
        return 0

    if args.only:
        targets = list(args.only)
        if "ame2026" in targets and not args.include_blind:
            print("ERROR: 'ame2026' is the blind test set. Pass --include-blind to confirm.")
            return 2
    else:
        targets = list(ALL_DEV_DATASETS)
        if args.include_blind:
            targets.append("ame2026")

    results: dict[str, list[dict]] = {}
    succeeded: list[str] = []
    failed: list[str] = []

    for name in targets:
        print(f"\n=== Fetching: {name} ({DATASET_DESCRIPTIONS[name]}) ===")
        files = FETCHERS[name](force=args.force)
        results[name] = files
        if files:
            succeeded.append(name)
        else:
            failed.append(name)

    save_manifest(results)

    print("\n" + "=" * 60)
    print(f"Summary: {len(succeeded)}/{len(targets)} datasets ready")
    if succeeded:
        print("  Ready  :", ", ".join(succeeded))
    if failed:
        print("  Failed :", ", ".join(failed))
    print("=" * 60)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
