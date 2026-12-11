# Releasing the Semafore SDK

One tag builds everything at one version and publishes the reviewed registry selection:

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

### Registry setup status (updated 2026-12-11)

| Step | State |
|---|---|
| 1. Repository | Public as explicitly approved by the user on 2026-12-11. Only the SDK repository visibility changed; platform repository remains separate. |
| 2. Environments | Verified 2026-12-11: all four require reviewer `rkd0608`; existing tag policies were preserved. Human environment approval remains required before publication. |
| 3. PyPI | Done: pending publisher for `semafore` (`semafore-inc/semafore-sdk`, `release.yml`, `pypi`), on the account that requested the "Semafore" PyPI organization. A pending publisher does not reserve the name until the first release creates the project. |
| 4. npm | Org `semafore-inc` exists with no packages. Still to do by a person: the first-release `NPM_TOKEN`. |
| 5. crates.io | Still to do by a person: the first-release `CARGO_REGISTRY_TOKEN`. |

## Python-first release selection (2026-12-11)

`.github/release-targets.json` currently selects only `pypi`, matching the user's Python
release request. The tagged source fixes this selection; the workflow validates it before
building. All existing CI, wheel installation/conformance, kernel build/smoke, tag-version,
OIDC and required environment reviewer gates remain. npm and crates.io publication jobs are
skipped, so their first-release tokens are unnecessary. The GitHub release waits for every
selected registry and carries the built artifacts; their presence does not mean npm/crates
were published. Manual workflow dispatch remains a rehearsal and never publishes.

To release the other registries later, review a new selection containing `npm` and/or
`crates-io`, complete their registry setup, and use a new version/tag. Never silently reuse a
published version for changed source. The public repository and required-reviewer setup above
remain prerequisites. No SDK source snapshot or tag is frozen until the new native APIs pass
verification. The dedicated platform chat owns the one frozen tag/workflow trigger after the user explicitly
authorized publication and SDK visibility/reviewer setup. The coordinating Reality Quest chat
will inspect/install the resulting release and must not trigger a duplicate tag.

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

## First release correction (2026-12-11)

The immutable `v0.1.0` source/tag was blocked before publication by the dependency audit
(Serde1.0.229 family yanked; serde_json1.0.154 advisories RUSTSEC-2026-0649/0650/0659) and
unsupported `macos-14` runner configuration. It is retained as failed release evidence.
The corrected candidate is0.1.1: Serde minimum1.0.230, JSON minimum1.0.157, matching lockfile,
and native macOS15 ARM/Intel runners (`macos-15`, `macos-15-intel`). Both macOS targets now
install/test their wheel and kernel on the matching architecture. No audit ignore or check
removal is used. Release wheel/kernel builds explicitly use `--locked`. The user's explicit release approval remains recorded; publication still
requires successful exact-source CI and the configured reviewer gate.
