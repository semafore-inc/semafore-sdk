# Builds from this directory, as `sema-app run` and `sema-app deploy` do.
# Until `semafore` is on PyPI, ./vendor-sdk.sh puts a source distribution in vendor/ and the
# first stage compiles it. After publishing, delete that stage and the COPY of /wheels, and
# install with `pip install semafore` instead.
FROM ghcr.io/pyo3/maturin:v1.16.0 AS wheel
WORKDIR /io
COPY vendor/ ./vendor/
RUN set -eu; \
    sdist=$(ls vendor/semafore-*.tar.gz); \
    python3.11 -m pip wheel --no-deps --wheel-dir /wheels "$sdist"

FROM python:3.11-slim
COPY --from=wheel /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
WORKDIR /app
COPY agent.py /app/agent.py
ENV SEMAFORE_HOST=0.0.0.0 PORT=8765 PYTHONUNBUFFERED=1
USER 65532:65532
EXPOSE 8765
CMD ["semafore", "serve", "/app/agent.py"]
