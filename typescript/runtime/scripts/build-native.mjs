// Builds the Rust kernel's Node binding and places it beside the package as semafore.node.
// Usage: node scripts/build-native.mjs [--release] [--target <rust-target>]
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, renameSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const workspace = join(here, "..", "..", "..");
const release = process.argv.includes("--release");
const targetAt = process.argv.indexOf("--target");
const rustTarget = targetAt === -1 ? undefined : process.argv[targetAt + 1];
if (targetAt !== -1 && rustTarget === undefined) {
  throw new Error("--target needs a Rust target triple");
}
const args = ["build", "-p", "semafore-node", ...(release ? ["--release"] : []), ...(rustTarget ? ["--target", rustTarget] : [])];
execFileSync("cargo", args, { cwd: workspace, stdio: "inherit" });

// The library name follows the target's OS, which is the host's unless --target says otherwise.
const os = rustTarget === undefined ? process.platform : rustTarget.includes("apple") ? "darwin" : rustTarget.includes("windows") ? "win32" : "linux";
const names = { darwin: "libsemafore_node.dylib", linux: "libsemafore_node.so", win32: "semafore_node.dll" };
const name = names[os];
if (name === undefined) {
  throw new Error(`unsupported platform ${os}`);
}
const target = process.env.CARGO_TARGET_DIR ?? join(workspace, "target");
const built = join(target, ...(rustTarget ? [rustTarget] : []), release ? "release" : "debug", name);
if (!existsSync(built)) {
  throw new Error(`cargo did not produce ${built}`);
}
// Copy, then rename over the old file: macOS kills a process that loads a signed library
// that was rewritten in place, so the binding must get a new inode.
const dest = join(here, "..", "semafore.node");
copyFileSync(built, `${dest}.tmp`);
renameSync(`${dest}.tmp`, dest);
console.log(`semafore.node <- ${built}`);
