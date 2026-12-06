#!/usr/bin/env bash
# Runs the semafore-actions tests against PostgreSQL in a throwaway local container: the D4
# matrix and property test, connection loss, cross-runtime races, and verified TLS. TLS uses
# a one-day CA generated inside the container; only its public certificate leaves it.
# The container is started with --rm and stopped on exit, pass or fail, which removes it.
set -euo pipefail

image=${SDK_PG_IMAGE:-postgres:17.6}
name=semafore-d4-pg-$$
password=$(openssl rand -hex 16)
work=$(mktemp -d)
trap 'docker stop "$name" >/dev/null 2>&1 || true; rm -f "$work/ca.crt"; rmdir "$work"' EXIT

# shellcheck disable=SC2016 # expanded inside the container
docker run -d --rm --name "$name" -e POSTGRES_PASSWORD="$password" -p 127.0.0.1::5432 \
	--entrypoint bash "$image" -c '
set -e
d=/var/lib/postgresql/tls; mkdir -p "$d"; cd "$d"
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=semafore-test-ca \
	-addext basicConstraints=critical,CA:TRUE -addext keyUsage=critical,keyCertSign \
	-keyout ca.key -out ca.crt 2>/dev/null
openssl req -newkey rsa:2048 -nodes -subj /CN=localhost -keyout server.key -out server.csr 2>/dev/null
printf "subjectAltName=DNS:localhost,IP:127.0.0.1\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n" > ext
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 1 \
	-extfile ext -out server.crt 2>/dev/null
rm ca.key server.csr ext
chown -R postgres: "$d"; chmod 600 server.key
exec docker-entrypoint.sh postgres -c ssl=on -c ssl_cert_file="$d/server.crt" -c ssl_key_file="$d/server.key"
' >/dev/null

port=$(docker port "$name" 5432/tcp | head -1 | sed 's/.*://')
for _ in $(seq 120); do
	docker exec "$name" pg_isready -q -U postgres -h 127.0.0.1 && break
	sleep 0.5
done
docker exec "$name" pg_isready -q -U postgres -h 127.0.0.1
docker cp "$name":/var/lib/postgresql/tls/ca.crt "$work/ca.crt" >/dev/null

base="postgres://postgres:$password@127.0.0.1:$port/postgres"
cd "$(dirname "$0")/.."
SEMAFORE_TEST_REQUIRE_POSTGRES=1 SEMAFORE_TEST_POSTGRES="$base" \
	SEMAFORE_TEST_POSTGRES_TLS="$base?sslrootcert=$work/ca.crt" \
	cargo test -p semafore-actions --features postgres "$@"
