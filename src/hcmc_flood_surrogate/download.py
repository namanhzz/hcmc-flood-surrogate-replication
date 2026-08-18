"""Small, explicit downloader for public Code Ocean release assets."""

from __future__ import annotations

import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .constants import CAPSULE_FILES_BASE, UPSTREAM_ASSETS


def asset_url(asset_name: str) -> str:
    if asset_name not in UPSTREAM_ASSETS:
        raise ValueError(
            f"unknown asset {asset_name!r}; choose from {tuple(UPSTREAM_ASSETS)}"
        )
    return f"{CAPSULE_FILES_BASE}/{UPSTREAM_ASSETS[asset_name]['path']}"


def download_asset(
    asset_name: str,
    output: str | Path,
    *,
    force: bool = False,
) -> Path:
    """Download one upstream asset with size validation and partial resume."""

    if asset_name not in UPSTREAM_ASSETS:
        raise ValueError(
            f"unknown asset {asset_name!r}; choose from {tuple(UPSTREAM_ASSETS)}"
        )
    metadata = UPSTREAM_ASSETS[asset_name]
    expected_size = int(metadata["size"])
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        if destination.stat().st_size == expected_size:
            return destination
        raise FileExistsError(
            f"{destination} exists with {destination.stat().st_size:,} bytes; "
            f"expected {expected_size:,}. Use --force to replace it."
        )

    temporary = destination.with_name(destination.name + ".part")
    if force and temporary.exists():
        temporary.unlink()
    offset = temporary.stat().st_size if temporary.exists() else 0
    request = urllib.request.Request(asset_url(asset_name))
    if offset:
        request.add_header("Range", f"bytes={offset}-")

    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Code Ocean download failed: HTTP {exc.code}") from exc

    response_status = getattr(response, "status", 200)
    if offset and response_status != 206:
        offset = 0
        response.close()
        response = urllib.request.urlopen(asset_url(asset_name))
    mode = "ab" if offset else "wb"
    copied = offset
    with response, temporary.open(mode) as handle:
        while True:
            block = response.read(8 * 1024 * 1024)
            if not block:
                break
            handle.write(block)
            copied += len(block)
            percent = 100.0 * copied / expected_size
            print(
                f"\r{asset_name}: {copied:,}/{expected_size:,} bytes ({percent:5.1f}%)",
                end="",
                file=sys.stderr,
                flush=True,
            )
        handle.flush()
    print(file=sys.stderr)
    actual_size = temporary.stat().st_size
    if actual_size != expected_size:
        raise IOError(
            f"incomplete download: got {actual_size:,}, expected {expected_size:,} bytes"
        )
    temporary.replace(destination)
    return destination


def copy_upstream_license(output_directory: str | Path) -> Path:
    """Download the original data license alongside derived artifacts."""

    destination = Path(output_directory) / "CODE_OCEAN_DATA_LICENSE.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"{CAPSULE_FILES_BASE}/data/LICENSE"
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return destination

