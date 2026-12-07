## Semafore Runtime SDK: build, test and release checks. Run from this directory (or via the
## platform repository's root Makefile, which delegates here).

.PHONY: test rust py-test ts-test node-test loom deny models pg-test schemas versions package-check

## Everything CI runs, except PostgreSQL (pg-test) and licences (deny)
test: rust py-test ts-test node-test loom

rust: models
	cargo fmt --all --check && cargo clippy --workspace --all-targets --all-features -- -D warnings && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --all-features

## Test assets, cached in target/models: the pinned Silero VAD model (MIT, verified by SHA-256)
## and, on macOS, a short synthesized utterance for the Silero speech tests.
SILERO_URL := https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad_16k_op15.onnx
SILERO_SHA256 := 59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b
MODELS := target/models
models:
	mkdir -p $(MODELS)
	@if ! echo "$(SILERO_SHA256)  $(MODELS)/silero_vad_16k_op15.onnx" | shasum -a 256 -c --status 2>/dev/null; then \
		curl -sSfL -o $(MODELS)/silero.tmp "$(SILERO_URL)" && \
		echo "$(SILERO_SHA256)  $(MODELS)/silero.tmp" | shasum -a 256 -c --status && \
		mv $(MODELS)/silero.tmp $(MODELS)/silero_vad_16k_op15.onnx || { rm -f $(MODELS)/silero.tmp; echo "Silero model download or checksum failed"; exit 1; }; \
	fi
	@if command -v say >/dev/null && [ ! -f $(MODELS)/speech.wav ]; then \
		say -o $(MODELS)/speech.wav --file-format=WAVE --data-format=LEI16@16000 \
			"Hello, can you hear me? I would like to book a table for two tonight."; \
	fi

## Loom model checks of the edge protocol (separate target dir: the cfg rebuilds every crate)
loom:
	RUSTFLAGS="--cfg semafore_loom" CARGO_TARGET_DIR=target/loom cargo test -p semafore-core --test loom_edge --release

## semafore-actions against PostgreSQL 17 with verified TLS, in a throwaway local container
pg-test:
	scripts/pg_test.sh

## Licenses, advisories, bans and sources (needs `cargo install cargo-deny --locked`)
deny:
	cargo deny check

## Build the Python bindings into python/.venv and run pytest
py-test:
	cd python && test -x .venv/bin/python || python3 -m venv .venv
	cd python && if command -v uv >/dev/null; then uv pip install -q --python .venv/bin/python maturin pytest anthropic httpx sqlalchemy; else .venv/bin/python -m pip install -q maturin pytest anthropic httpx sqlalchemy; fi
	cd python && env -u CONDA_PREFIX VIRTUAL_ENV=$$PWD/.venv .venv/bin/maturin develop -q && .venv/bin/python -m pytest -q
	cd python && .venv/bin/semafore conformance ../protocol/conformance

## @semafore-inc/client: typecheck and tests, including against the runtime through the Python
## fixture agent (needs py-test first)
ts-test: py-test
	cd typescript/client && npm ci --ignore-scripts --no-audit --no-fund && npm run typecheck && npm test

## @semafore-inc/runtime: build the napi binding, typecheck, then the conformance transcripts and
## live sessions through @semafore-inc/client
node-test:
	cd typescript/runtime && npm ci --ignore-scripts --no-audit --no-fund && npm run build:native && npm run typecheck && npm test

## Regenerate protocol/v1 after changing semafore-protocol types
schemas:
	SEMAFORE_BLESS=1 cargo test -p semafore-protocol --test wire committed_schemas_match_types

## Every package carries the workspace version (and the tag's, when TAG=vX.Y.Z is given)
versions:
	python3 scripts/versions.py check $(if $(TAG),--tag $(TAG))

## What would be published, without publishing: crates, the Python sdist, npm tarballs
package-check: versions
	cargo publish --workspace --dry-run --allow-dirty
	cd python && .venv/bin/maturin sdist -o ../target/package-check
	cd typescript/client && npm pack --dry-run
	cd typescript/runtime && npm pack --dry-run
