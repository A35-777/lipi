import { build } from "esbuild";
import { execSync } from "node:child_process";

await build({
  entryPoints: ["src/index.ts"],
  outfile: "dist/index.js",
  bundle: true,
  format: "esm",
  platform: "neutral",
  target: "es2022",
  external: ["node:fs/promises", "node:path", "node:url", "node:zlib"],
});

await build({
  entryPoints: ["src/index.ts"],
  outfile: "dist/index.cjs",
  bundle: true,
  format: "cjs",
  platform: "node",
  target: "node18",
  external: ["node:fs/promises", "node:path", "node:url", "node:zlib"],
});

execSync("npx tsc --emitDeclarationOnly", { stdio: "inherit" });
console.log("Built ESM, CJS, and TypeScript declarations cleanly.");
