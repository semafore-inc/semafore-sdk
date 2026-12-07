#!/usr/bin/env python3
"""Keeps every SDK package on one version.

    python3 scripts/versions.py check [--tag vX.Y.Z]   # fail on any mismatch
    python3 scripts/versions.py set X.Y.Z              # rewrite every version in place

The workspace version in Cargo.toml is the source: the crates inherit it, the Python wheel
takes it from semafore-py, and the npm packages (and @semafore-inc/runtime's pinned platform
packages) must match it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SDK = Path(__file__).resolve().parents[1]
CARGO = SDK / "Cargo.toml"
NPM = [SDK / "typescript" / "client", SDK / "typescript" / "runtime"]
SEMVER = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
WORKSPACE_VERSION = re.compile(r'(\[workspace\.package\][^\[]*?^version = ")([^"]+)(")', re.M | re.S)
INTERNAL_DEP = re.compile(r'^(semafore-[a-z]+ = \{ path = "[^"]+", version = ")([^"]+)(" \})$', re.M)


def workspace_version() -> str:
    m = WORKSPACE_VERSION.search(CARGO.read_text())
    if m is None:
        raise SystemExit("no [workspace.package] version in Cargo.toml")
    return m.group(2)


def problems(expected: str) -> list[str]:
    found: list[str] = []
    text = CARGO.read_text()
    for m in INTERNAL_DEP.finditer(text):
        if m.group(2) != expected:
            found.append(f"Cargo.toml: {m.group(0).split(' =')[0]} pinned at {m.group(2)}")
    for pkg in NPM:
        manifest = json.loads((pkg / "package.json").read_text())
        if manifest["version"] != expected:
            found.append(f"{manifest['name']}: {manifest['version']}")
        for name, version in manifest.get("optionalDependencies", {}).items():
            if version != expected:
                found.append(f"{manifest['name']} pins {name}@{version}")
        lock = pkg / "package-lock.json"
        if lock.exists():
            locked = json.loads(lock.read_text())
            if locked.get("version") != expected:
                found.append(f"{lock.relative_to(SDK)}: {locked.get('version')}")
    return found


def check(tag: str | None) -> int:
    version = workspace_version()
    found = problems(version)
    if tag is not None and tag != f"v{version}":
        found.append(f"tag {tag} does not match workspace version {version}")
    for line in found:
        print(f"version mismatch: {line}", file=sys.stderr)
    if not found:
        print(f"all packages at {version}")
    return 1 if found else 0


def set_version(version: str) -> int:
    if not SEMVER.match(version):
        raise SystemExit(f"{version!r} is not a semantic version")
    text = WORKSPACE_VERSION.sub(lambda m: f"{m.group(1)}{version}{m.group(3)}", CARGO.read_text(), count=1)
    text = INTERNAL_DEP.sub(lambda m: f"{m.group(1)}{version}{m.group(3)}", text)
    CARGO.write_text(text)
    for pkg in NPM:
        path = pkg / "package.json"
        manifest = json.loads(path.read_text())
        manifest["version"] = version
        if "optionalDependencies" in manifest:
            manifest["optionalDependencies"] = {n: version for n in manifest["optionalDependencies"]}
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        lock = pkg / "package-lock.json"
        if lock.exists():
            locked = json.loads(lock.read_text())
            locked["version"] = version
            if "" in locked.get("packages", {}):
                locked["packages"][""]["version"] = version
            lock.write_text(json.dumps(locked, indent=2) + "\n")
    print(f"set every package to {version}; run cargo update --workspace to refresh Cargo.lock")
    return check(None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--tag")
    s = sub.add_parser("set")
    s.add_argument("version")
    args = parser.parse_args()
    return check(args.tag) if args.command == "check" else set_version(args.version)


if __name__ == "__main__":
    sys.exit(main())
