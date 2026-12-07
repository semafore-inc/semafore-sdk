/**
 * Which prebuilt kernel package serves this machine. Published as
 * `@semafore-inc/runtime-<suffix>` optional dependencies; npm installs only the one whose
 * `os`, `cpu` and `libc` match.
 */

/** A supported platform: its package suffix and the Rust target that builds it. */
export interface Platform {
  readonly suffix: string;
  readonly rustTarget: string;
  readonly os: string;
  readonly cpu: string;
  readonly libc?: "glibc";
}

export const PLATFORMS: readonly Platform[] = [
  { suffix: "darwin-arm64", rustTarget: "aarch64-apple-darwin", os: "darwin", cpu: "arm64" },
  { suffix: "darwin-x64", rustTarget: "x86_64-apple-darwin", os: "darwin", cpu: "x64" },
  { suffix: "linux-x64-gnu", rustTarget: "x86_64-unknown-linux-gnu", os: "linux", cpu: "x64", libc: "glibc" },
  { suffix: "linux-arm64-gnu", rustTarget: "aarch64-unknown-linux-gnu", os: "linux", cpu: "arm64", libc: "glibc" },
  { suffix: "win32-x64-msvc", rustTarget: "x86_64-pc-windows-msvc", os: "win32", cpu: "x64" },
];

export const PACKAGE_SCOPE = "@semafore-inc/runtime";

/** What identifies the running machine; `glibc` is undefined on musl or non-Linux. */
export interface Host {
  readonly platform: string;
  readonly arch: string;
  readonly glibc: string | undefined;
}

/** The running process's host description. */
export function currentHost(): Host {
  const report = process.report?.getReport() as { header?: { glibcVersionRuntime?: string } } | undefined;
  return { platform: process.platform, arch: process.arch, glibc: report?.header?.glibcVersionRuntime };
}

/** The platform package for `host`, or an error naming what is supported. */
export function platformFor(host: Host): Platform {
  const found = PLATFORMS.find(
    (p) => p.os === host.platform && p.cpu === host.arch && (p.libc === undefined || host.glibc !== undefined),
  );
  if (found === undefined) {
    const libc = host.platform === "linux" && host.glibc === undefined ? " (musl)" : "";
    const supported = PLATFORMS.map((p) => p.suffix).join(", ");
    throw new Error(
      `no prebuilt Semafore kernel for ${host.platform}-${host.arch}${libc}; supported: ${supported}. ` +
        "Build one from source with npm run build:native and set SEMAFORE_NODE_BINDING.",
    );
  }
  return found;
}

/** The npm package name for `platform`. */
export function packageName(platform: Platform): string {
  return `${PACKAGE_SCOPE}-${platform.suffix}`;
}
