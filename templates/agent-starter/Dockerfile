# Build from the sdk/ directory:
#   docker build -f templates/agent-starter/Dockerfile -t agent-starter .
# Once `semafore` is on PyPI, the first stage becomes `pip install semafore`.
FROM ghcr.io/pyo3/maturin:v1.16.0 AS wheel
WORKDIR /io
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY python ./python
RUN maturin build --release --manifest-path crates/semafore-py/Cargo.toml \
    --interpreter python3.11 --out /wheels

FROM python:3.11-slim
COPY --from=wheel /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
WORKDIR /app
COPY templates/agent-starter/agent.py /app/agent.py
ENV SEMAFORE_HOST=0.0.0.0 PORT=8765 PYTHONUNBUFFERED=1
USER 65532:65532
EXPOSE 8765
CMD ["semafore", "serve", "/app/agent.py"]
