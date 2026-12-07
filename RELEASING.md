# Releasing the Semafore SDK

One tag publishes everything at one version:

| Registry | Packages |
|---|---|
| PyPI | `semafore` (abi3 wheels for Python 3.11+ on Linux x86_64/aarch64 glibc 2.28+, macOS arm64/x86_64 11+, Windows x64; plus the sdist) |
| npm | `@semafore-inc/runtime`, its kernels `@semafore-inc/runtime-{darwin-arm64,darwin-x64,linux-x64-gnu,linux-arm64-gnu,win32-x64-msvc}`, and `@semafore-inc/client` |
| crates.io | `semafore-protocol`, `semafore-media`, `semafore-models`, `semafore-actions`, `semafore-core`, `semafore-server` (the binding crates are not published) |
| GitHub | A release with every wheel, every kernel, and `SHA256SUMS` |

The workflow is `.github/workflows/release.yml`. It builds and tests every artifact on its own
platform (wheels and kernels are installed and run against every conformance transcript),
runs the full CI, and only then publishes. Publishing skips versions already on a registry,
so a failed release can be rerun.

## One-time setup

Owners: GitHub org `semafore-inc`, npm org `semafore-inc` (scope `@semafore-inc`; npm had no
`semafore` org free), PyPI project `semafore` (a PyPI organization "Semafore" was requested on
2026-12-06; the project can move into it once approved).

1. **Repository.** `semafore-inc/semafore-sdk`, fed from the platform monorepo by
   `sdk/scripts/split-repo.sh` (rerun whenever the SDK changes there). It must be **public**
   before the first release: npm provenance is refused for private repositories, and
   environment reviewers on private repositories need a paid GitHub plan.
2. **Environments** (repository settings): `pypi`, `npm`, `crates-io` and `github`, each
   limited to tags `v*` and with a required reviewer, so nothing publishes without approval.
3. **PyPI.** A pending trusted publisher for project `semafore`: owner `semafore-inc`,
   repository `semafore-sdk`, workflow `release.yml`, environment `pypi`. No token.
4. **npm.** npm attaches trusted publishers to existing packages only, so the first release
   uses a token: a granular access token with read and write on the `@semafore-inc` scope,
   saved as the repository secret `NPM_TOKEN`. After the first release, add a trusted
   publisher (GitHub Actions, `semafore-inc/semafore-sdk`, `release.yml`, environment `npm`) in
   each of the seven packages' settings, then delete the secret and revoke the token.
5. **crates.io.** The same pattern: sign in with GitHub, create an API token that can publish
   new crates, save it as `CARGO_REGISTRY_TOKEN`; after the first release add a trusted
   publisher to each of the six crates and delete the secret.

### Status (2026-12-06)

| Step | State |
|---|---|
| 1. Repository | Done: `semafore-inc/semafore-sdk` created **private**, `main` pushed by `split-repo.sh`. Make it public before releasing. |
| 2. Environments | Done: `pypi`, `npm`, `crates-io`, `github`, each limited to tags `v*`. Required reviewers were refused on the private repository (free plan); add them once it is public. |
| 3. PyPI | Done: pending publisher for `semafore` (`semafore-inc/semafore-sdk`, `release.yml`, `pypi`), on the account that requested the "Semafore" PyPI organization. A pending publisher does not reserve the name until the first release creates the project. |
| 4. npm | Org `semafore-inc` exists with no packages. Still to do by a person: the first-release `NPM_TOKEN`. |
| 5. crates.io | Still to do by a person: the first-release `CARGO_REGISTRY_TOKEN`. |

## Each release

```bash
python3 scripts/versions.py set 0.2.0     # every crate, wheel and npm package
cargo update --workspace                  # refresh Cargo.lock
make test package-check                   # everything CI runs, and what would be published
git commit -am "chore: release 0.2.0" && git tag v0.2.0 && git push origin main v0.2.0
```

Then approve the four environments in the Actions tab as each publish job reaches them.
To rehearse without publishing, run the `release` workflow by hand (Actions, "Run workflow"):
it builds and tests every artifact and stops before the publish jobs.

## What is not automated

- Changelog text beyond GitHub's generated notes.
- Linux musl (Alpine) kernels and wheels, Windows arm64, and Linux on glibc older than 2.28.
  `@semafore-inc/runtime` refuses those platforms with a message, and the Python package falls back
  to building from the sdist (needs Rust and cmake).
- Hosted evidence for "production ready" (docs/context/PAID_RUN_BACKLOG.md in the platform
  monorepo): that is separate from publishing.
