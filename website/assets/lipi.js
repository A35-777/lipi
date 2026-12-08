// src/languages.ts
var LANGUAGE_NAMES = {
  hi: "Hindi",
  ta: "Tamil",
  bn: "Bengali",
  te: "Telugu",
  mr: "Marathi",
  gu: "Gujarati",
  kn: "Kannada",
  ml: "Malayalam",
  pa: "Punjabi",
  ur: "Urdu",
  sd: "Sindhi",
  en: "English",
  as: "Assamese",
  ne: "Nepali",
  or: "Odia",
  sa: "Sanskrit",
  mai: "Maithili",
  kok: "Konkani",
  ks: "Kashmiri",
  brx: "Bodo",
  mni: "Manipuri",
  doi: "Dogri",
  sat: "Santali",
  unknown: "Unknown"
};
var UNIQUE_SCRIPT_LANG = {
  Tamil: "ta",
  Telugu: "te",
  Kannada: "kn",
  Malayalam: "ml",
  Gujarati: "gu",
  Gurmukhi: "pa",
  Oriya: "or",
  Meitei: "mni",
  Ol_Chiki: "sat"
};
var AMBIGUOUS_PAIR_KEYS = /* @__PURE__ */ new Set([
  "hi:ur",
  "hi:mr",
  "pa:sd",
  "as:bn",
  "ml:ta",
  "hi:mai",
  "kok:mr"
]);
function isAmbiguousPair(a, b) {
  if (a === b) return false;
  return AMBIGUOUS_PAIR_KEYS.has(a < b ? `${a}:${b}` : `${b}:${a}`);
}
var SCRIPT_RANGES = [
  ["Devanagari", 2304, 2431],
  ["Devanagari", 43232, 43263],
  ["Bengali", 2432, 2559],
  ["Gurmukhi", 2560, 2687],
  ["Gujarati", 2688, 2815],
  ["Oriya", 2816, 2943],
  ["Tamil", 2944, 3071],
  ["Telugu", 3072, 3199],
  ["Kannada", 3200, 3327],
  ["Malayalam", 3328, 3455],
  ["Arabic", 1536, 1791],
  ["Arabic", 1872, 1919],
  ["Arabic", 64336, 65023],
  ["Arabic", 65136, 65279],
  ["Meitei", 43968, 44031],
  ["Meitei", 43744, 43775],
  ["Ol_Chiki", 7248, 7295]
];
var ENGLISH_MARKERS = /* @__PURE__ */ new Set([
  "the",
  "and",
  "that",
  "this",
  "with",
  "for",
  "from",
  "they",
  "have",
  "has",
  "had",
  "was",
  "were",
  "are",
  "been",
  "being",
  "will",
  "would",
  "could",
  "should",
  "can",
  "about",
  "which",
  "when",
  "where",
  "what",
  "who",
  "why",
  "how",
  "there",
  "their",
  "these",
  "those",
  "your",
  "our",
  "you",
  "she",
  "his",
  "her",
  "but",
  "not",
  "just",
  "very",
  "more",
  "most",
  "some",
  "any",
  "all",
  "only",
  "also",
  "after",
  "before",
  "because",
  "while",
  "during",
  "into",
  "over",
  "under",
  "between",
  "through",
  "without",
  "within",
  "still",
  "really",
  "actually",
  "basically",
  "already",
  "always",
  "never",
  "maybe",
  "today",
  "tomorrow",
  "yesterday",
  "morning",
  "evening",
  "night",
  "weekend",
  "meeting",
  "office",
  "college",
  "project",
  "problem",
  "message",
  "video",
  "movie",
  "movies",
  "internet",
  "online",
  "phone",
  "call",
  "friend",
  "friends",
  "brother",
  "sister",
  "family",
  "people",
  "person",
  "things",
  "something",
  "everything",
  "nothing",
  "anything",
  "someone",
  "everyone",
  "working",
  "going",
  "coming",
  "doing",
  "making",
  "getting",
  "trying",
  "looking",
  "waiting",
  "talking",
  "telling",
  "saying",
  "playing",
  "watching",
  "reading",
  "writing",
  "cancel",
  "cancelled",
  "update",
  "updated",
  "deploy",
  "deployed",
  "please",
  "thanks",
  "thank",
  "sorry",
  "hello",
  "good",
  "great",
  "nice",
  "awesome",
  "better",
  "best",
  "late",
  "early",
  "busy",
  "free",
  "ready",
  "happy",
  "check",
  "start",
  "started",
  "finish",
  "finished",
  "email",
  "app",
  "ticket",
  "train",
  "flight",
  "hotel",
  "dinner",
  "lunch",
  "breakfast",
  "birthday",
  "party",
  "work",
  "time",
  "week",
  "month",
  "year"
]);
function normalizeInput(text) {
  if (!text) return "";
  return text.normalize("NFC").replace(/[\u200b\u200c\u200d\ufeff\u00ad]/g, "").replace(/\s+/g, " ").trim();
}
function classifyCharScript(cp) {
  if (cp >= 65 && cp <= 90 || cp >= 97 && cp <= 122 || cp >= 192 && cp <= 591 || cp >= 7680 && cp <= 7935) {
    return "Latin";
  }
  for (let i = 0; i < SCRIPT_RANGES.length; i++) {
    const [name, lo, hi] = SCRIPT_RANGES[i];
    if (cp >= lo && cp <= hi) return name;
  }
  return null;
}
function profileScripts(text) {
  const counts = {};
  let totalAlpha = 0;
  for (let i = 0; i < text.length; ) {
    const cp = text.codePointAt(i);
    i += cp > 65535 ? 2 : 1;
    const sc = classifyCharScript(cp);
    if (sc !== null) {
      counts[sc] = (counts[sc] || 0) + 1;
      totalAlpha++;
    }
  }
  if (totalAlpha === 0) {
    return {
      counts: {},
      totalAlpha: 0,
      dominantScript: "Unknown",
      dominantRatio: 0,
      isMixedScript: false
    };
  }
  let domScript = "Unknown";
  let domCount = 0;
  const vals = [];
  for (const [k, v] of Object.entries(counts)) {
    vals.push(v);
    if (v > domCount) {
      domCount = v;
      domScript = k;
    }
  }
  vals.sort((a, b) => b - a);
  const isMixedScript = vals.length > 1 && vals[1] >= 2 && vals[1] / totalAlpha >= 0.1;
  return {
    counts,
    totalAlpha,
    dominantScript: domScript,
    dominantRatio: domCount / totalAlpha,
    isMixedScript
  };
}
function detectLexicalCodemix(text, predictedLang, isMixedScript) {
  if (isMixedScript) return true;
  if (predictedLang === "en") return false;
  const words = text.toLowerCase().match(/[a-z]+/g) || [];
  if (words.length < 4) return false;
  let enHits = 0;
  for (const w of words) {
    if (ENGLISH_MARKERS.has(w)) enHits++;
  }
  return enHits >= 2 && enHits / words.length >= 0.25;
}

// src/index.ts
var TEXT_ENCODER = new TextEncoder();
var TEXT_DECODER = new TextDecoder();
function fnv1a32Bytes(bytes, start, end) {
  let h = 2166136261;
  for (let i = start; i < end; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}
function extractFnvHashes(text, maxTokens = 520) {
  const norm = text.toLowerCase().trim().replace(/\s+/g, " ");
  if (!norm) return new Uint32Array([0]);
  const feats = [];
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
function f16ToF32(h) {
  const s = (h & 32768) >> 15;
  const e = (h & 31744) >> 10;
  const f = h & 1023;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 31) {
    return f ? NaN : (s ? -1 : 1) * Infinity;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
function decodeFloat16Array(buf, byteOffset, count) {
  const u16 = new Uint16Array(buf, byteOffset, count);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = f16ToF32(u16[i]);
  return out;
}
function softmaxInPlace(logits, temp) {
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
function layerNorm(x, w, b, eps = 1e-5) {
  const n = x.length;
  let mu = 0;
  for (let i = 0; i < n; i++) mu += x[i];
  mu /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mu;
    v += d * d;
  }
  const invStd = 1 / Math.sqrt(v / n + eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] - mu) * invStd * w[i] + b[i];
  }
  return out;
}
async function gunzipBytes(bytes) {
  if (bytes[0] !== 31 || bytes[1] !== 139) return bytes;
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("gzip");
    const writer = ds.writable.getWriter();
    writer.write(bytes);
    writer.close();
    const res = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(res);
  }
  const nodeZlib = await import("node:zlib");
  return new Uint8Array(nodeZlib.gunzipSync(bytes));
}
var Lipi = class _Lipi {
  latinLabels;
  wMlp;
  mlpBuckets;
  mlpEmbDim;
  mlpHiddenDim;
  mlpTemp;
  fnvBuckets;
  fnvTemp;
  maxTokens;
  embQ;
  embS;
  norm1W;
  norm1B;
  fc1W;
  fc1B;
  norm2W;
  norm2B;
  headW;
  headB;
  skipW;
  skipB;
  fnvIdf;
  fnvCoefQ;
  fnvCoefS;
  fnvInt;
  nativeModels;
  constructor(rawBytes) {
    const aligned = rawBytes.byteOffset % 4 === 0 ? rawBytes : rawBytes.slice();
    const buf = aligned.buffer;
    const baseOff = aligned.byteOffset;
    const magic = TEXT_DECODER.decode(aligned.subarray(0, 4));
    if (magic !== "LIPI") {
      throw new Error("Invalid Lipi model bundle");
    }
    const dv = new DataView(buf, baseOff, aligned.byteLength);
    const headerLen = dv.getUint32(4, true);
    const header = JSON.parse(TEXT_DECODER.decode(aligned.subarray(8, 8 + headerLen)));
    const payloadBase = baseOff + 8 + headerLen;
    const tensors = header.tensors;
    const getCount = (shape) => shape.reduce((a, b) => a * b, 1);
    const getInt8 = (name) => {
      const t = tensors[name];
      return new Int8Array(buf, payloadBase + t.offset, getCount(t.shape));
    };
    const getF32 = (name) => {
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
    this.nativeModels = /* @__PURE__ */ new Map();
    for (const [scName, meta] of Object.entries(header.native)) {
      this.nativeModels.set(scName, {
        buckets: meta.buckets,
        labels: meta.labels,
        temp: meta.temp,
        idf: getF32(`nat.${scName}.idf`),
        coefQ: getInt8(`nat.${scName}.coef_q`),
        coefS: getF32(`nat.${scName}.coef_s`),
        intercept: getF32(`nat.${scName}.intercept`)
      });
    }
  }
  /** Load Lipi model in Browser (via URL/fetch) or Node.js (via filesystem or custom path). */
  static async load(options = {}) {
    if (options.modelBytes) {
      const u8 = options.modelBytes instanceof Uint8Array ? options.modelBytes : new Uint8Array(options.modelBytes);
      return new _Lipi(await gunzipBytes(u8));
    }
    const isBrowser = typeof window !== "undefined" && typeof fetch !== "undefined";
    if (options.modelPath && (options.modelPath.startsWith("http://") || options.modelPath.startsWith("https://") || options.modelPath.startsWith("/") || isBrowser)) {
      const resp = await fetch(options.modelPath);
      if (!resp.ok) {
        throw new Error(`Failed to fetch Lipi weights from ${options.modelPath}: HTTP ${resp.status}`);
      }
      const ab = await resp.arrayBuffer();
      return new _Lipi(await gunzipBytes(new Uint8Array(ab)));
    }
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
        path.resolve(here, "../../weights/lipi-v1.bin.gz")
      ];
      for (const c of candidates) {
        try {
          await fs.access(c);
          targetPath = c;
          break;
        } catch {
        }
      }
    }
    if (!targetPath) {
      throw new Error("Could not locate Lipi weights (lipi-v1.bin.gz). Pass { modelPath } explicitly.");
    }
    const buf = await fs.readFile(targetPath);
    return new _Lipi(await gunzipBytes(new Uint8Array(buf)));
  }
  scoreLatin(hashes) {
    const D = this.mlpEmbDim;
    const H = this.mlpHiddenDim;
    const C = this.latinLabels.length;
    const pooled = new Float32Array(D);
    const invN = 1 / hashes.length;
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
      hNorm[j] = 0.5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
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
    const fnvCounts = /* @__PURE__ */ new Map();
    for (let i = 0; i < hashes.length; i++) {
      const b = hashes[i] % this.fnvBuckets;
      fnvCounts.set(b, (fnvCounts.get(b) || 0) + 1);
    }
    const activeIds = [];
    const activeW = [];
    let normSq = 0;
    for (const [b, cnt] of fnvCounts.entries()) {
      const w = (1 + Math.log(cnt)) * this.fnvIdf[b];
      activeIds.push(b);
      activeW.push(w);
      normSq += w * w;
    }
    const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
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
    const wLin = 1 - this.wMlp;
    for (let c = 0; c < C; c++) {
      out[c] = this.wMlp * mlpProbs[c] + wLin * fnvProbs[c];
    }
    return out;
  }
  scoreNative(hashes, scriptFamily) {
    const m = this.nativeModels.get(scriptFamily);
    const C = m.labels.length;
    const counts = /* @__PURE__ */ new Map();
    for (let i = 0; i < hashes.length; i++) {
      const b = hashes[i] % m.buckets;
      counts.set(b, (counts.get(b) || 0) + 1);
    }
    const ids = [];
    const ws = [];
    let normSq = 0;
    for (const [b, cnt] of counts.entries()) {
      const w = (1 + Math.log(cnt)) * m.idf[b];
      ids.push(b);
      ws.push(w);
      normSq += w * w;
    }
    const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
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
  detect(text, topK = 3) {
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
        latencyMs: Number((performance.now() - t0).toFixed(3))
      };
    }
    let domScript = sc.dominantScript;
    const isMixed = sc.isMixedScript;
    let scoringText = norm;
    if (domScript === "Latin" && isMixed) {
      let topIndic = "";
      let topCnt = 0;
      for (const [k2, v] of Object.entries(sc.counts)) {
        if (k2 !== "Latin" && v > topCnt) {
          topCnt = v;
          topIndic = k2;
        }
      }
      if (topIndic && topCnt >= 3 && topCnt / sc.totalAlpha >= 0.15) {
        domScript = topIndic;
      }
    }
    if (domScript !== "Latin" && isMixed) {
      let buf = "";
      for (let i = 0; i < norm.length; ) {
        const cp = norm.codePointAt(i);
        const step = cp > 65535 ? 2 : 1;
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
        latencyMs: Number((performance.now() - t0).toFixed(3))
      };
    }
    const hashes = extractFnvHashes(scoringText, this.maxTokens);
    let candLabels;
    let probs;
    let baseStyle;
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
    const isAmbiguous = margin < 0.16 || isAmbiguousPair(top1Lang, top2Lang) && top1Prob < 0.72 && top2Prob >= 0.15;
    let writingStyle;
    if (baseStyle === "latin") {
      if (top1Lang === "en") writingStyle = "english";
      else if (isMixed) writingStyle = "mixed";
      else writingStyle = "romanized";
    } else {
      writingStyle = baseStyle;
    }
    const codeMixed = detectLexicalCodemix(norm, top1Lang, isMixed);
    const k = Math.max(1, topK);
    const alternatives = indices.slice(0, k).map((idx) => ({
      language: candLabels[idx],
      languageName: LANGUAGE_NAMES[candLabels[idx]] || candLabels[idx],
      confidence: Number(probs[idx].toFixed(4))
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
      latencyMs: Number((performance.now() - t0).toFixed(3))
    };
  }
  detectBatch(texts, topK = 3) {
    return texts.map((t) => this.detect(t, topK));
  }
};
export {
  LANGUAGE_NAMES,
  Lipi
};
