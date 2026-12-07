// Release helpers for the per-platform kernel packages (@semafore-inc/runtime-<suffix>).
//
//   node scripts/platform-packages.mjs stage <suffix> <built-library> <out-dir>
//     Writes <out-dir>/<suffix>/ as a publishable package holding semafore.node.
//   node scripts/platform-packages.mjs pin
//     Sets @semafore-inc/runtime's optionalDependencies to every platform package at its version.
//   node scripts/platform-packages.mjs list
//     Prints `<suffix> <rust-target>` per supported platform (used by the release matrix).
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { PLATFORMS, packageName } from "../src/platform.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const manifestPath = join(root, "package.json");
const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));

function platform(suffix) {
  const found = PLATFORMS.find((p) => p.suffix === suffix);
  if (found === undefined) {
    throw new Error(`unknown platform ${suffix}; known: ${PLATFORMS.map((p) => p.suffix).join(", ")}`);
  }
  return found;
}

function stage(suffix, library, outDir) {
  const p = platform(suffix);
  if (!existsSync(library)) {
    throw new Error(`${library} does not exist`);
  }
  const dir = join(outDir, suffix);
  mkdirSync(dir, { recursive: true });
  copyFileSync(library, join(dir, "semafore.node"));
  copyFileSync(join(root, "LICENSE"), join(dir, "LICENSE"));
  const pkg = {
    name: packageName(p),
    version: manifest.version,
    description: `The Semafore kernel for @semafore-inc/runtime on ${suffix}.`,
    license: manifest.license,
    repository: manifest.repository,
    os: [p.os],
    cpu: [p.cpu],
    ...(p.libc === undefined ? {} : { libc: [p.libc] }),
    main: "semafore.node",
    files: ["semafore.node", "LICENSE"],
    engines: manifest.engines,
  };
  writeFileSync(join(dir, "package.json"), `${JSON.stringify(pkg, null, 2)}\n`);
  writeFileSync(join(dir, "README.md"), `# ${pkg.name}\n\nPrebuilt kernel for [\`@semafore-inc/runtime\`](https://www.npmjs.com/package/@semafore-inc/runtime) on ${suffix}. Install \`@semafore-inc/runtime\`, not this package.\n`);
  console.log(`staged ${pkg.name}@${pkg.version} in ${dir}`);
}

function pin() {
  manifest.optionalDependencies = Object.fromEntries(PLATFORMS.map((p) => [packageName(p), manifest.version]));
  writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
  console.log(`pinned ${PLATFORMS.length} platform packages at ${manifest.version}`);
}

const [command, ...args] = process.argv.slice(2);
if (command === "stage" && args.length === 3) {
  stage(args[0], args[1], args[2]);
} else if (command === "pin" && args.length === 0) {
  pin();
} else if (command === "list" && args.length === 0) {
  for (const p of PLATFORMS) {
    console.log(`${p.suffix} ${p.rustTarget}`);
  }
} else {
  console.error("usage: platform-packages.mjs stage <suffix> <library> <out-dir> | pin | list");
  process.exit(2);
}
