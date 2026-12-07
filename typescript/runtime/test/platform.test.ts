import assert from "node:assert/strict";
import { test } from "node:test";
import { type BindingSources, packageName, PLATFORMS, platformFor, resolveBinding } from "../src/index.ts";

const mac = { platform: "darwin", arch: "arm64", glibc: undefined };
const glibcLinux = { platform: "linux", arch: "x64", glibc: "2.39" };

function sources(over: Partial<BindingSources> = {}): BindingSources {
  return {
    override: undefined,
    local: "/pkg/semafore.node",
    resolve: (s) => {
      throw new Error(`cannot find ${s}`);
    },
    exists: () => false,
    host: mac,
    ...over,
  };
}

test("each supported host maps to its own package", () => {
  assert.equal(packageName(platformFor(mac)), "@semafore-inc/runtime-darwin-arm64");
  assert.equal(packageName(platformFor(glibcLinux)), "@semafore-inc/runtime-linux-x64-gnu");
  assert.equal(packageName(platformFor({ platform: "linux", arch: "arm64", glibc: "2.35" })), "@semafore-inc/runtime-linux-arm64-gnu");
  assert.equal(packageName(platformFor({ platform: "win32", arch: "x64", glibc: undefined })), "@semafore-inc/runtime-win32-x64-msvc");
  assert.equal(new Set(PLATFORMS.map((p) => p.suffix)).size, PLATFORMS.length);
  assert.equal(new Set(PLATFORMS.map((p) => p.rustTarget)).size, PLATFORMS.length);
});

test("musl and unknown hosts are refused with what is supported", () => {
  assert.throws(() => platformFor({ platform: "linux", arch: "x64", glibc: undefined }), /linux-x64 \(musl\).*supported: darwin-arm64/);
  assert.throws(() => platformFor({ platform: "freebsd", arch: "x64", glibc: undefined }), /freebsd-x64/);
});

test("an override wins, and must exist", () => {
  const exists = (p: string) => p === "/custom.node" || p === "/pkg/semafore.node";
  assert.equal(resolveBinding(sources({ override: "/custom.node", exists })), "/custom.node");
  assert.throws(() => resolveBinding(sources({ override: "/missing.node" })), /does not exist/);
});

test("a source build beside the package comes before the prebuilt package", () => {
  const resolve = (s: string) => `/node_modules/${s}`;
  assert.equal(resolveBinding(sources({ exists: (p) => p === "/pkg/semafore.node", resolve })), "/pkg/semafore.node");
  assert.equal(resolveBinding(sources({ resolve })), "/node_modules/@semafore-inc/runtime-darwin-arm64/semafore.node");
});

test("a missing platform package says how to fix it", () => {
  assert.throws(() => resolveBinding(sources()), /@semafore-inc\/runtime-darwin-arm64\) is not installed.*--omit=optional/);
});
