import {
  LANGUAGE_NAMES,
  UNIQUE_SCRIPT_LANG,
  classifyCharScript,
  detectLexicalCodemix,
  isAmbiguousPair,
  normalizeInput,
  profileScripts,
} from "./languages.js";

export type WritingStyle = "romanized" | "native" | "mixed" | "english" | "unknown";

export interface PredictionAlternative {
  language: string;
  languageName: string;
  confidence: number;
}

export interface DetectionResult {
  language: string;
  languageName: string;
  writingStyle: WritingStyle;
  confidence: number;
  codeMixed: boolean;
  isUncertain: boolean;
  isAmbiguous: boolean;
  script: string;
  alternatives: PredictionAlternative[];
  latencyMs: number;
}

export interface LoadOptions {
  /** Custom path (Node.js) or URL (Browser) to lipi-v1.bin.gz or uncompressed lipi-v1.bin */
  modelPath?: string;
  /** Pre-loaded compressed or uncompressed model bytes */
  modelBytes?: Uint8Array | ArrayBuffer;
}

interface TensorMeta {
  dtype: string;
  shape: number[];
  offset: number;
  length: number;
}

interface NativeSpecialist {
  buckets: number;
  labels: string[];
  temp: number;
  idf: Float32Array;
  coefQ: Int8Array;
  coefS: Float32Array;
}

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder();

function fnv1a32Bytes(bytes: Uint8Array, start: number, end: number): number {
  let h = 2166136261;
  for (let i = start; i < end; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

function extractFnvHashes(text: string, maxTokens = 520): Uint32Array {
  const norm = text.toLowerCase().trim().replace(/\s+/g, " ");
  if (!norm) return new Uint32Array([0]);
  const feats: number[] = [];

  const words = norm.split(" ");
  const wLimit = Math.min(45, words.length);
  for (let i = 0; i < wLimit; i++) {
    const w = words[i];
    if (w.length >= 2) {
      const b = TEXT_ENCODER.encode("w:" + w);
      feats.push(fnv1a32Bytes(b, 0, b.length));
    }
  }

  const chars = Array.from(`^${norm}$`);
  const n = chars.length;
  const perKCap = Math.max(80, Math.floor((maxTokens - 45) / 4));
  for (const k of [3, 4, 5, 2]) {
    if (n >= k) {
      const limit = Math.min(n - k + 1, perKCap);
      for (let i = 0; i < limit; i++) {
        const sub = chars.slice(i, i + k).join("");
        const b = TEXT_ENCODER.encode(sub);
        feats.push(fnv1a32Bytes(b, 0, b.length));
      }
    }
  }

  if (feats.length === 0) feats.push(0);
  return Uint32Array.from(feats.slice(0, maxTokens));
}

function f16ToF32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -1 : 1) * Infinity;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function decodeFloat16Array(buf: ArrayBuffer, byteOffset: number, count: number): Float32Array {
  const u16 = new Uint16Array(buf, byteOffset, count);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = f16ToF32(u16[i]);
  return out;
}

function softmaxInPlace(logits: Float32Array, temp: number): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    logits[i] /= temp;
    if (logits[i] > max) max = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(logits[i] - max);
    logits[i] = v;
    sum += v;
  }
  for (let i = 0; i < logits.length; i++) logits[i] /= sum;
  return logits;
}

function layerNorm(x: Float32Array, w: Float32Array, b: Float32Array, eps = 1e-5): Float32Array {
  const n = x.length;
  let mu = 0;
  for (let i = 0; i < n; i++) mu += x[i];
  mu /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mu;
    v += d * d;
  }
  const invStd = 1.0 / Math.sqrt(v / n + eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] - mu) * invStd * w[i] + b[i];
  }
  return out;
}

async function gunzipBytes(bytes: Uint8Array): Promise<Uint8Array> {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;

  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("gzip");
    const writer = ds.writable.getWriter();
    writer.write(bytes as unknown as BufferSource);
    writer.close();
    const res = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(res);
  }

  // Fallback for Node.js < 18 or environments without DecompressionStream
  const nodeZlib = await import("node:zlib");
  return new Uint8Array(nodeZlib.gunzipSync(bytes));
}

export class Lipi {
  private readonly latinLabels: string[];
  private readonly wMlp: number;
  private readonly mlpBuckets: number;
  private readonly mlpEmbDim: number;
  private readonly mlpHiddenDim: number;
  private readonly mlpTemp: number;
  private readonly fnvBuckets: number;
  private readonly fnvTemp: number;
  private readonly maxTokens: number;

  private readonly embQ: Int8Array;
  private readonly embS: Float32Array;
  private readonly norm1W: Float32Array;
  private readonly norm1B: Float32Array;
  private readonly fc1W: Float32Array;
  private readonly fc1B: Float32Array;
  private readonly norm2W: Float32Array;
  private readonly norm2B: Float32Array;
  private readonly headW: Float32Array;
  private readonly headB: Float32Array;
  private readonly skipW: Float32Array;
  private readonly skipB: Float32Array;

  private readonly fnvIdf: Float32Array;
  private readonly fnvCoefQ: Int8Array;
  private readonly fnvCoefS: Float32Array;
  private readonly fnvInt: Float32Array;

  private readonly nativeModels: Map<string, NativeSpecialist & { intercept: Float32Array }>;

  private constructor(rawBytes: Uint8Array) {
    // Copy into an aligned ArrayBuffer if byteOffset is not 4-byte aligned
    const aligned =
      rawBytes.byteOffset % 4 === 0
        ? rawBytes
        : rawBytes.slice();
    const buf = aligned.buffer as ArrayBuffer;
    const baseOff = aligned.byteOffset;

    const magic = TEXT_DECODER.decode(aligned.subarray(0, 4));
    if (magic !== "LIPI") {
      throw new Error("Invalid Lipi model bundle");
    }
    const dv = new DataView(buf, baseOff, aligned.byteLength);
    const headerLen = dv.getUint32(4, true);
    const header = JSON.parse(TEXT_DECODER.decode(aligned.subarray(8, 8 + headerLen)));
    const payloadBase = baseOff + 8 + headerLen;
    const tensors: Record<string, TensorMeta> = header.tensors;

    const getCount = (shape: number[]) => shape.reduce((a, b) => a * b, 1);
    const getInt8 = (name: string) => {
      const t = tensors[name];
      return new Int8Array(buf, payloadBase + t.offset, getCount(t.shape));
    };
    const getF32 = (name: string) => {
      const t = tensors[name];
      if (t.dtype === "float16") {
        return decodeFloat16Array(buf, payloadBase + t.offset, getCount(t.shape));
      }
      return new Float32Array(buf, payloadBase + t.offset, getCount(t.shape));
    };

    const lm = header.latin;
    this.latinLabels = lm.labels;
    this.wMlp = lm.w_mlp;
    this.mlpBuckets = lm.mlp_buckets;
    this.mlpEmbDim = lm.mlp_emb_dim;
    this.mlpHiddenDim = lm.mlp_hidden_dim;
    this.mlpTemp = lm.mlp_temp;
    this.fnvBuckets = lm.fnv_buckets;
    this.fnvTemp = lm.fnv_temp;
    this.maxTokens = lm.max_tokens || 520;

    this.embQ = getInt8("latn.mlp.emb_q");
    this.embS = getF32("latn.mlp.emb_s");
    this.norm1W = getF32("latn.mlp.norm1.weight");
    this.norm1B = getF32("latn.mlp.norm1.bias");
    this.fc1W = getF32("latn.mlp.fc1.weight");
    this.fc1B = getF32("latn.mlp.fc1.bias");
    this.norm2W = getF32("latn.mlp.norm2.weight");
    this.norm2B = getF32("latn.mlp.norm2.bias");
    this.headW = getF32("latn.mlp.head.weight");
    this.headB = getF32("latn.mlp.head.bias");
    this.skipW = getF32("latn.mlp.skip.weight");
    this.skipB = getF32("latn.mlp.skip.bias");

    this.fnvIdf = getF32("latn.fnv.idf");
    this.fnvCoefQ = getInt8("latn.fnv.coef_q");
    this.fnvCoefS = getF32("latn.fnv.coef_s");
    this.fnvInt = getF32("latn.fnv.intercept");

    this.nativeModels = new Map();
    for (const [scName, meta] of Object.entries<any>(header.native)) {
      this.nativeModels.set(scName, {
        buckets: meta.buckets,
        labels: meta.labels,
        temp: meta.temp,
        idf: getF32(`nat.${scName}.idf`),
        coefQ: getInt8(`nat.${scName}.coef_q`),
        coefS: getF32(`nat.${scName}.coef_s`),
        intercept: getF32(`nat.${scName}.intercept`),
      });
    }
  }

  /** Load Lipi model in Browser (via URL/fetch) or Node.js (via filesystem or custom path). */
  static async load(options: LoadOptions = {}): Promise<Lipi> {
    if (options.modelBytes) {
      const u8 =
        options.modelBytes instanceof Uint8Array
          ? options.modelBytes
          : new Uint8Array(options.modelBytes);
      return new Lipi(await gunzipBytes(u8));
    }

    const isBrowser = typeof window !== "undefined" && typeof fetch !== "undefined";
    if (options.modelPath && (options.modelPath.startsWith("http://") || options.modelPath.startsWith("https://") || options.modelPath.startsWith("/") || isBrowser)) {
      const resp = await fetch(options.modelPath);
      if (!resp.ok) {
        throw new Error(`Failed to fetch Lipi weights from ${options.modelPath}: HTTP ${resp.status}`);
      }
      const ab = await resp.arrayBuffer();
      return new Lipi(await gunzipBytes(new Uint8Array(ab)));
    }

    // Node.js filesystem loading
    const fs = await import("node:fs/promises");
    const path = await import("node:path");
    const url = await import("node:url");

    let targetPath = options.modelPath;
    if (!targetPath) {
      let here = "";
      if (typeof __dirname !== "undefined") {
        here = __dirname;
      } else if (typeof import.meta !== "undefined" && import.meta.url) {
        here = path.dirname(url.fileURLToPath(import.meta.url));
      }
      const candidates = [
        path.resolve(here, "../weights/lipi-v1.bin.gz"),
        path.resolve(here, "../../weights/lipi-v1.bin.gz"),
      ];
      for (const c of candidates) {
        try {
          await fs.access(c);
          targetPath = c;
          break;
        } catch {
          // continue
        }
      }
    }
    if (!targetPath) {
      throw new Error("Could not locate Lipi weights (lipi-v1.bin.gz). Pass { modelPath } explicitly.");
    }
    const buf = await fs.readFile(targetPath);
    return new Lipi(await gunzipBytes(new Uint8Array(buf)));
  }

  private scoreLatin(hashes: Uint32Array): Float32Array {
    const D = this.mlpEmbDim;
    const H = this.mlpHiddenDim;
    const C = this.latinLabels.length;

    // 1. SubwordMLP embedding pooling (dequantizing only active buckets!)
    const pooled = new Float32Array(D);
    const invN = 1.0 / hashes.length;
    for (let i = 0; i < hashes.length; i++) {
      const b = hashes[i] % this.mlpBuckets;
      const scale = this.embS[b] * invN;
      const rowOff = b * D;
      for (let d = 0; d < D; d++) {
        pooled[d] += this.embQ[rowOff + d] * scale;
      }
    }

    const x = layerNorm(pooled, this.norm1W, this.norm1B);
    const hRaw = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      let acc = this.fc1B[j];
      const rowOff = j * D;
      for (let d = 0; d < D; d++) acc += x[d] * this.fc1W[rowOff + d];
      hRaw[j] = acc;
    }
    const hNorm = layerNorm(hRaw, this.norm2W, this.norm2B);
    for (let j = 0; j < H; j++) {
      const v = hNorm[j];
      hNorm[j] = 0.5 * v * (1.0 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    }

    const mlpLogits = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      let acc = this.headB[c] + this.skipB[c];
      const hOff = c * H;
      for (let j = 0; j < H; j++) acc += hNorm[j] * this.headW[hOff + j];
      const sOff = c * D;
      for (let d = 0; d < D; d++) acc += x[d] * this.skipW[sOff + d];
      mlpLogits[c] = acc;
    }
    const mlpProbs = softmaxInPlace(mlpLogits, this.mlpTemp);

    // 2. FNV-1a Linear TF-IDF scoring
    const fnvCounts = new Map<number, number>();
    for (let i = 0; i < hashes.length; i++) {
      const b = hashes[i] % this.fnvBuckets;
      fnvCounts.set(b, (fnvCounts.get(b) || 0) + 1);
    }

    const activeIds: number[] = [];
    const activeW: number[] = [];
    let normSq = 0;
    for (const [b, cnt] of fnvCounts.entries()) {
      const w = (1.0 + Math.log(cnt)) * this.fnvIdf[b];
      activeIds.push(b);
      activeW.push(w);
      normSq += w * w;
    }
    const invNorm = normSq > 0 ? 1.0 / Math.sqrt(normSq) : 1.0;

    const fnvLogits = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      let dot = 0;
      const rowOff = c * this.fnvBuckets;
      for (let k = 0; k < activeIds.length; k++) {
        dot += activeW[k] * this.fnvCoefQ[rowOff + activeIds[k]];
      }
      fnvLogits[c] = dot * invNorm * this.fnvCoefS[c] + this.fnvInt[c];
    }
    const fnvProbs = softmaxInPlace(fnvLogits, this.fnvTemp);

    const out = new Float32Array(C);
    const wLin = 1.0 - this.wMlp;
    for (let c = 0; c < C; c++) {
      out[c] = this.wMlp * mlpProbs[c] + wLin * fnvProbs[c];
    }
    return out;
  }

  private scoreNative(hashes: Uint32Array, scriptFamily: string): { labels: string[]; probs: Float32Array } {
    const m = this.nativeModels.get(scriptFamily)!;
    const C = m.labels.length;
    const counts = new Map<number, number>();
    for (let i = 0; i < hashes.length; i++) {
      const b = hashes[i] % m.buckets;
      counts.set(b, (counts.get(b) || 0) + 1);
    }
    const ids: number[] = [];
    const ws: number[] = [];
    let normSq = 0;
    for (const [b, cnt] of counts.entries()) {
      const w = (1.0 + Math.log(cnt)) * m.idf[b];
      ids.push(b);
      ws.push(w);
      normSq += w * w;
    }
    const invNorm = normSq > 0 ? 1.0 / Math.sqrt(normSq) : 1.0;
    const logits = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      let dot = 0;
      const rowOff = c * m.buckets;
      for (let k = 0; k < ids.length; k++) {
        dot += ws[k] * m.coefQ[rowOff + ids[k]];
      }
      logits[c] = dot * invNorm * m.coefS[c] + m.intercept[c];
    }
    return { labels: m.labels, probs: softmaxInPlace(logits, m.temp) };
  }

  detect(text: string, topK = 3): DetectionResult {
    const t0 = performance.now();
    if (typeof text !== "string") {
      throw new TypeError("Input text must be a string");
    }

    const norm = normalizeInput(text);
    const sc = profileScripts(norm);

    if (!norm || sc.totalAlpha === 0) {
      return {
        language: "unknown",
        languageName: "Unknown",
        writingStyle: "unknown",
        confidence: 0,
        codeMixed: false,
        isUncertain: true,
        isAmbiguous: false,
        script: "Unknown",
        alternatives: [],
        latencyMs: Number((performance.now() - t0).toFixed(3)),
      };
    }

    let domScript = sc.dominantScript;
    const isMixed = sc.isMixedScript;
    let scoringText = norm;

    if (domScript === "Latin" && isMixed) {
      let topIndic = "";
      let topCnt = 0;
      for (const [k, v] of Object.entries(sc.counts)) {
        if (k !== "Latin" && v > topCnt) {
          topCnt = v;
          topIndic = k;
        }
      }
      if (topIndic && topCnt >= 3 && topCnt / sc.totalAlpha >= 0.15) {
        domScript = topIndic;
      }
    }

    if (domScript !== "Latin" && isMixed) {
      let buf = "";
      for (let i = 0; i < norm.length; ) {
        const cp = norm.codePointAt(i)!;
        const step = cp > 0xffff ? 2 : 1;
        const ch = norm.slice(i, i + step);
        i += step;
        buf += classifyCharScript(cp) === domScript || ch === " " ? ch : " ";
      }
      const filtered = buf.trim().replace(/\s+/g, " ");
      if (filtered) scoringText = filtered;
    }

    if (domScript in UNIQUE_SCRIPT_LANG) {
      const lang = UNIQUE_SCRIPT_LANG[domScript];
      const conf = Number(Math.min(0.999, Math.max(0.8, sc.dominantRatio)).toFixed(4));
      return {
        language: lang,
        languageName: LANGUAGE_NAMES[lang] || lang,
        writingStyle: isMixed ? "mixed" : "native",
        confidence: conf,
        codeMixed: isMixed,
        isUncertain: sc.totalAlpha < 3,
        isAmbiguous: false,
        script: domScript,
        alternatives: [{ language: lang, languageName: LANGUAGE_NAMES[lang] || lang, confidence: conf }],
        latencyMs: Number((performance.now() - t0).toFixed(3)),
      };
    }

    const hashes = extractFnvHashes(scoringText, this.maxTokens);
    let candLabels: string[];
    let probs: Float32Array;
    let baseStyle: "latin" | "native" | "mixed";

    if (this.nativeModels.has(domScript)) {
      const res = this.scoreNative(hashes, domScript);
      candLabels = res.labels;
      probs = res.probs;
      baseStyle = isMixed ? "mixed" : "native";
    } else {
      candLabels = this.latinLabels;
      probs = this.scoreLatin(hashes);
      baseStyle = "latin";
    }

    const indices = Array.from({ length: probs.length }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    const top1Lang = candLabels[indices[0]];
    const top1Prob = probs[indices[0]];
    const top2Lang = indices.length > 1 ? candLabels[indices[1]] : top1Lang;
    const top2Prob = indices.length > 1 ? probs[indices[1]] : 0;

    const isUncertain = sc.totalAlpha < 4 || top1Prob < 0.45;
    const margin = top1Prob - top2Prob;
    const isAmbiguous =
      margin < 0.16 ||
      (isAmbiguousPair(top1Lang, top2Lang) && top1Prob < 0.72 && top2Prob >= 0.15);

    let writingStyle: WritingStyle;
    if (baseStyle === "latin") {
      if (top1Lang === "en") writingStyle = "english";
      else if (isMixed) writingStyle = "mixed";
      else writingStyle = "romanized";
    } else {
      writingStyle = baseStyle;
    }

    const codeMixed = detectLexicalCodemix(norm, top1Lang, isMixed);
    const k = Math.max(1, topK);
    const alternatives: PredictionAlternative[] = indices.slice(0, k).map((idx) => ({
      language: candLabels[idx],
      languageName: LANGUAGE_NAMES[candLabels[idx]] || candLabels[idx],
      confidence: Number(probs[idx].toFixed(4)),
    }));

    return {
      language: top1Lang,
      languageName: LANGUAGE_NAMES[top1Lang] || top1Lang,
      writingStyle,
      confidence: Number(top1Prob.toFixed(4)),
      codeMixed,
      isUncertain,
      isAmbiguous,
      script: domScript,
      alternatives,
      latencyMs: Number((performance.now() - t0).toFixed(3)),
    };
  }

  detectBatch(texts: string[], topK = 3): DetectionResult[] {
    return texts.map((t) => this.detect(t, topK));
  }
}

export { LANGUAGE_NAMES };
