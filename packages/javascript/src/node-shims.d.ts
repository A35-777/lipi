declare module "node:zlib" {
  export function gunzipSync(buf: Uint8Array): Uint8Array;
}
declare module "node:fs/promises" {
  export function access(path: string): Promise<void>;
  export function readFile(path: string): Promise<Uint8Array>;
}
declare module "node:path" {
  export function dirname(p: string): string;
  export function resolve(...paths: string[]): string;
}
declare module "node:url" {
  export function fileURLToPath(url: string): string;
}
declare const __dirname: string | undefined;
