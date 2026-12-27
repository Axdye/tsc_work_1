#!/usr/bin/env python3
"""Prepare the three experiment sources and optional CityFlow build headers."""

import argparse
import json
from pathlib import Path
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("CityFlow", "LLMTSCS", "CoLLMLight")
HEADERS = ("pybind11-v2.10.4", "rapidjson")


def prepare(name, source):
    destination = ROOT / "vendor" / name
    if destination.is_dir():
        print("Keep existing:", destination)
        return
    archive = destination.with_name(name + ".tar.gz")
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        path = archive
        if not archive.is_file():
            path = Path(work) / archive.name
            url = f"https://codeload.github.com/{source['repo']}/tar.gz/{source['commit']}"
            print("Downloading:", url, flush=True)
            urllib.request.urlretrieve(url, path)
        with tarfile.open(path) as tar:
            if tar.pax_headers.get("comment") != source["commit"]:
                raise ValueError(f"Archive does not match sources.lock.json: {path}")
            for member in tar.getmembers():
                item = Path(member.name)
                if (
                    item.is_absolute()
                    or ".." in item.parts
                    or not (member.isdir() or member.isfile())
                ):
                    raise ValueError(f"Unsafe source archive member: {member.name}")
            tar.extractall(work)
        (folder,) = [p for p in Path(work).iterdir() if p.is_dir()]
        if path != archive:
            path.rename(archive)
        folder.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument(
        "--build-deps", action="store_true", help="Include CityFlow build headers"
    )
    args = parser.parse_args()
    sources = json.loads((ROOT / "sources.lock.json").read_text())
    (ROOT / "vendor").mkdir(exist_ok=True)
    for name in (*args.only, *(HEADERS if args.build_deps else ())):
        prepare(name, sources[name])


if __name__ == "__main__":
    main()
