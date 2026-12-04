#!/usr/bin/env bash
# Puts a `semafore` source distribution in vendor/ so this project builds on its own.
# Needed only until `semafore` is published on PyPI. Requires maturin (pip install maturin).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sdk="$(cd "$here/../.." && pwd)"
rm -f "$here"/vendor/semafore-*.tar.gz
mkdir -p "$here/vendor"
(cd "$sdk/python" && env -u CONDA_PREFIX maturin sdist --out "$here/vendor")
ls "$here"/vendor/semafore-*.tar.gz
