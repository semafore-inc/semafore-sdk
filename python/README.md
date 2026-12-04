# semafore (Python)

Python SDK for the Semafore Runtime. The runtime kernel is Rust (`../crates`); this package
binds it with PyO3. See [`../README.md`](../README.md) and
[Plan 30](../../docs/plan/30-semafore-runtime-sdk.md).

```bash
cd sdk/python
uv venv .venv && uv pip install --python .venv/bin/python maturin pytest
.venv/bin/maturin develop
.venv/bin/pytest
```
