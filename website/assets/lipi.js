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
  unknown: "Unknown",
  uncertain: "Uncertain",
  other: "Other"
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
  ["Devanagari", 7376, 7423],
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
  ["Arabic", 2208, 2303],
  ["Arabic", 64336, 65023],
  ["Arabic", 65136, 65279],
  ["Meitei", 43968, 44031],
  ["Meitei", 43744, 43775],
  ["Ol_Chiki", 7248, 7295]
];
var NON_ALPHA_SCRIPT_RANGES = [
  [1548, 1548],
  [1563, 1563],
  [1567, 1567],
  [1632, 1645],
  [1748, 1748],
  [1776, 1785],
  [2404, 2416],
  [2534, 2545],
  [2546, 2554],
  [2662, 2671],
  [2790, 2799],
  [2801, 2801],
  [2918, 2928],
  [3046, 3066],
  [3174, 3183],
  [3192, 3199],
  [3302, 3311],
  [3430, 3449],
  [44011, 44011],
  [44016, 44025],
  [7248, 7257],
  [7294, 7295]
];
var EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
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
  let s = text.normalize("NFC");
  if (/[\uff01-\uff5e]/.test(s)) {
    s = s.replace(/[\uff01-\uff5e]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 65248));
  }
  return s.replace(/[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]/g, "").replace(/\s+/g, " ").trim();
}
function isNonLinguisticToken(tok) {
  const t = tok.trim();
  if (!t) return true;
  const low = t.toLowerCase();
  if (t.startsWith("@") || low.startsWith("http://") || low.startsWith("https://") || low.startsWith("www.")) {
    return true;
  }
  if (t.includes("@") && EMAIL_RE.test(t)) return true;
  return false;
}
function classifyCharScript(cp) {
  if (cp >= 65 && cp <= 90 || cp >= 97 && cp <= 122) {
    return "Latin";
  }
  if (cp < 128) return null;
  if (cp >= 192 && cp <= 591 || cp >= 7680 && cp <= 7935) {
    return "Latin";
  }
  for (let i = 0; i < NON_ALPHA_SCRIPT_RANGES.length; i++) {
    const [lo, hi] = NON_ALPHA_SCRIPT_RANGES[i];
    if (cp >= lo && cp <= hi) return null;
  }
  for (let i = 0; i < SCRIPT_RANGES.length; i++) {
    const [name, lo, hi] = SCRIPT_RANGES[i];
    if (cp >= lo && cp <= hi) return name;
  }
  return null;
}
function countScriptAlpha(text) {
  let total = 0;
  for (let i = 0; i < text.length; ) {
    const cp = text.codePointAt(i);
    i += cp > 65535 ? 2 : 1;
    if (classifyCharScript(cp) !== null) total++;
  }
  return total;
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
var ALPHA_RE = /[a-zA-Z]/;
var HYPH_SUFFIX_RE = /^([a-z0-9']+)-(e|r|er|te|ta|il|ku|la|oda|nu|ki|lo|na|chi|cha|chya|mein|se)$/;
function fnv1a32Str(str) {
  let h = 2166136261;
  const n = str.length;
  for (let i = 0; i < n; i++) {
    const c = str.charCodeAt(i);
    if (c >= 128) {
      const b = TEXT_ENCODER.encode(str);
      h = 2166136261;
      for (let j = 0; j < b.length; j++) {
        h ^= b[j];
        h = Math.imul(h, 16777619) >>> 0;
      }
      return h;
    }
    h ^= c;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}
function extractV1Hashes(text, maxTokens = 520) {
  const norm = text.toLowerCase().trim().replace(/\s+/g, " ");
  if (!norm) return new Uint32Array([0]);
  const feats = [];
  const words = norm.split(" ");
  const wLimit = Math.min(45, words.length);
  for (let i = 0; i < wLimit; i++) {
    const w = words[i];
    if (w.length >= 2) feats.push(fnv1a32Str("w:" + w));
  }
  const chars = Array.from(`^${norm}$`);
  const n = chars.length;
  const perKCap = Math.max(80, Math.floor((maxTokens - 45) / 4));
  for (const k of [3, 4, 5, 2]) {
    if (n >= k) {
      const limit = Math.min(n - k + 1, perKCap);
      for (let i = 0; i < limit; i++) {
        feats.push(fnv1a32Str(chars.slice(i, i + k).join("")));
      }
    }
  }
  if (feats.length === 0) feats.push(0);
  return Uint32Array.from(feats.slice(0, maxTokens));
}
function extractDualHashes(text, maxWords = 84, maxChars = 440) {
  const norm = text.toLowerCase().trim().replace(/\s+/g, " ");
  if (!norm) return { wa: new Uint32Array([0]), ca: new Uint32Array([0]), wc: 0 };
  const words = norm.split(" ").slice(0, 45);
  const wc = words.length;
  const lbin = wc <= 2 ? "s1" : wc <= 4 ? "s2" : wc <= 10 ? "s3" : "s4";
  const wFeats = [fnv1a32Str("L:" + lbin)];
  for (let wi = 0; wi < wc; wi++) {
    const w = words[wi];
    wFeats.push(fnv1a32Str("w:" + w));
    if (wi + 1 < wc) {
      wFeats.push(fnv1a32Str(`b:${w}_${words[wi + 1]}`));
    }
  }
  const chars = Array.from(`^${norm}$`);
  const pn = chars.length;
  const perKCap = Math.max(72, Math.floor(maxChars / 4));
  const cFeats = [];
  for (const k of [3, 4, 5, 2]) {
    if (pn >= k) {
      const limit = Math.min(pn - k + 1, perKCap);
      for (let i = 0; i < limit; i++) {
        cFeats.push(fnv1a32Str(chars.slice(i, i + k).join("")));
      }
    }
  }
  if (cFeats.length === 0) cFeats.push(0);
  return {
    wa: Uint32Array.from(wFeats.slice(0, maxWords)),
    ca: Uint32Array.from(cFeats.slice(0, maxChars)),
    wc
  };
}
function isOtherToken(tok) {
  if (isNonLinguisticToken(tok)) return true;
  return !ALPHA_RE.test(tok);
}
function cleanWord(tok) {
  return tok.toLowerCase().replace(/^[#@"'([{\u201c\u2018]+/, "").replace(/[.,!?;:"')\]}\u201d\u2019\u2026\u2014\u2013]+$/, "");
}
function onlyLowerAscii(w) {
  return w.replace(/[^a-z]/g, "");
}
function extractWordCtxHashes(tokens, idx) {
  const raw = tokens[idx];
  const w = onlyLowerAscii(cleanWord(raw));
  if (!w) return [0];
  const feats = [fnv1a32Str("W:" + w)];
  if (raw.includes("-")) {
    const parts = raw.toLowerCase().split("-");
    if (parts.length >= 2 && parts[parts.length - 1]) {
      feats.push(fnv1a32Str("HY:" + parts[parts.length - 1]));
    }
  }
  const padded = `^${w}$`;
  const n = padded.length;
  for (const k of [2, 3, 4, 5]) {
    if (n >= k) {
      for (let i = 0; i <= n - k; i++) {
        feats.push(fnv1a32Str("C:" + padded.slice(i, i + k)));
      }
    }
  }
  const lbin = w.length <= 2 ? "1" : w.length <= 4 ? "2" : w.length <= 7 ? "3" : "4";
  feats.push(fnv1a32Str("LEN:" + lbin));
  if (idx > 0) {
    const pw = onlyLowerAscii(cleanWord(tokens[idx - 1]));
    if (pw && !isOtherToken(tokens[idx - 1])) {
      feats.push(fnv1a32Str("PW:" + pw));
      if (pw.length >= 2) feats.push(fnv1a32Str("PSUF:" + pw.slice(-2)));
    }
  } else {
    feats.push(fnv1a32Str("PW:<BOS>"));
  }
  if (idx + 1 < tokens.length) {
    const nw = onlyLowerAscii(cleanWord(tokens[idx + 1]));
    if (nw && !isOtherToken(tokens[idx + 1])) {
      feats.push(fnv1a32Str("NW:" + nw));
      if (nw.length >= 2) feats.push(fnv1a32Str("NSUF:" + nw.slice(0, 2)));
    }
  } else {
    feats.push(fnv1a32Str("NW:<EOS>"));
  }
  return feats;
}
function f16ToF32(h) {
  const s = (h & 32768) >> 15;
  const e = (h & 31744) >> 10;
  const f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -1 : 1) * Infinity;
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
  for (let i = 0; i < n; i++) out[i] = (x[i] - mu) * invStd * w[i] + b[i];
  return out;
}
async function gunzipBytes(bytes) {
  if (bytes.length < 2) {
    throw new Error("Invalid Lipi weights buffer: data is empty or truncated");
  }
  if (bytes[0] !== 31 || bytes[1] !== 139) return bytes;
  try {
    const proc = globalThis.process;
    const isNode = Boolean(proc?.versions?.node);
    if (!isNode && typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("gzip");
      const writer = ds.writable.getWriter();
      writer.write(bytes);
      writer.close();
      const res = await new Response(ds.readable).arrayBuffer();
      return new Uint8Array(res);
    }
    const nodeZlib = await import("node:zlib");
    return new Uint8Array(nodeZlib.gunzipSync(bytes));
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to decompress Lipi weights bundle: ${msg}`);
  }
}
var Lipi = class _Lipi {
  bundleFormat;
  version;
  latinLabels;
  enIdx;
  // V2 fields
  wMlpShort;
  wMlpLong;
  wBuckets;
  wDim;
  cBuckets;
  cDim;
  maxWords;
  maxChars;
  wEmbQ;
  wEmbS;
  cEmbQ;
  cEmbS;
  linBuckets;
  linTemp;
  linIdf;
  linCoefQ;
  linCoefS;
  linInt;
  // V2 span fields
  hasSpan;
  spanBuckets;
  spanCoefS;
  spanInt;
  spanIdf;
  spanCoefQ;
  // Legacy V1 fallback fields
  wMlpV1;
  mlpBucketsV1;
  mlpEmbDimV1;
  fnvBucketsV1;
  fnvTempV1;
  maxTokensV1;
  embQV1;
  embSV1;
  fnvIdfV1;
  fnvCoefQV1;
  fnvCoefSV1;
  fnvIntV1;
  // Shared MLP weights
  mlpHiddenDim;
  mlpTemp;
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
  nativeModels;
  constructor(rawBytes) {
    const aligned = rawBytes.byteOffset % 4 === 0 ? rawBytes : rawBytes.slice();
    const buf = aligned.buffer;
    const baseOff = aligned.byteOffset;
    if (aligned.byteLength < 8 || TEXT_DECODER.decode(aligned.subarray(0, 4)) !== "LIPI") {
      throw new Error("Invalid Lipi model bundle: missing 'LIPI' header");
    }
    const dv = new DataView(buf, baseOff, aligned.byteLength);
    const headerLen = dv.getUint32(4, true);
    if (headerLen === 0 || 8 + headerLen > aligned.byteLength) {
      throw new Error("Corrupted Lipi model bundle: invalid header length");
    }
    let header;
    try {
      header = JSON.parse(TEXT_DECODER.decode(aligned.subarray(8, 8 + headerLen)));
    } catch (err) {
      throw new Error(`Corrupted Lipi model bundle header JSON: ${err.message}`);
    }
    if (!header?.latin || !header?.native || !header?.tensors) {
      throw new Error("Corrupted Lipi model bundle: missing required metadata sections");
    }
    const payloadBase = baseOff + 8 + headerLen;
    const payloadLen = aligned.byteLength - 8 - headerLen;
    const tensors = header.tensors;
    const getCount = (shape) => shape.reduce((a, b) => a * b, 1);
    const assertTensor = (name) => {
      const t = tensors[name];
      if (!t || typeof t.offset !== "number" || typeof t.length !== "number" || t.offset < 0 || t.length < 0 || t.offset + t.length > payloadLen) {
        throw new Error(`Corrupted Lipi model bundle: truncated tensor payload for '${name}'`);
      }
      return t;
    };
    const getInt8 = (name) => {
      const t = assertTensor(name);
      return new Int8Array(buf, payloadBase + t.offset, getCount(t.shape));
    };
    const getF32 = (name) => {
      const t = assertTensor(name);
      if (t.dtype === "float16") return decodeFloat16Array(buf, payloadBase + t.offset, getCount(t.shape));
      return new Float32Array(buf, payloadBase + t.offset, getCount(t.shape));
    };
    this.bundleFormat = header.format || "lipi-v1";
    this.version = header.version || "1.0.0";
    const lm = header.latin;
    this.latinLabels = lm.labels;
    this.enIdx = this.latinLabels.indexOf("en");
    if (this.bundleFormat === "lipi-next-v2") {
      this.wMlpShort = lm.w_mlp_short;
      this.wMlpLong = lm.w_mlp_long;
      this.wBuckets = lm.w_buckets;
      this.wDim = lm.w_dim;
      this.cBuckets = lm.c_buckets;
      this.cDim = lm.c_dim;
      this.mlpHiddenDim = lm.hidden_dim;
      this.mlpTemp = lm.mlp_temp;
      this.linBuckets = lm.lin_buckets;
      this.linTemp = lm.lin_temp;
      this.maxWords = lm.max_words || 84;
      this.maxChars = lm.max_chars || 440;
      this.wEmbQ = getInt8("latn.mlp.w_emb_q");
      this.wEmbS = getF32("latn.mlp.w_emb_s");
      this.cEmbQ = getInt8("latn.mlp.c_emb_q");
      this.cEmbS = getF32("latn.mlp.c_emb_s");
      this.linIdf = getF32("latn.lin.idf");
      this.linCoefQ = getInt8("latn.lin.coef_q");
      this.linCoefS = getF32("latn.lin.coef_s");
      this.linInt = getF32("latn.lin.intercept");
      const sm = header.span;
      this.hasSpan = true;
      this.spanBuckets = sm.buckets;
      this.spanCoefS = sm.coef_s;
      this.spanInt = sm.intercept;
      this.spanIdf = getF32("span.idf");
      this.spanCoefQ = getInt8("span.coef_q");
      this.wMlpV1 = 0;
      this.mlpBucketsV1 = 0;
      this.mlpEmbDimV1 = 0;
      this.fnvBucketsV1 = 0;
      this.fnvTempV1 = 1;
      this.maxTokensV1 = 520;
    } else {
      this.wMlpV1 = lm.w_mlp;
      this.mlpBucketsV1 = lm.mlp_buckets;
      this.mlpEmbDimV1 = lm.mlp_emb_dim;
      this.mlpHiddenDim = lm.mlp_hidden_dim;
      this.mlpTemp = lm.mlp_temp;
      this.fnvBucketsV1 = lm.fnv_buckets;
      this.fnvTempV1 = lm.fnv_temp;
      this.maxTokensV1 = lm.max_tokens || 520;
      this.embQV1 = getInt8("latn.mlp.emb_q");
      this.embSV1 = getF32("latn.mlp.emb_s");
      this.fnvIdfV1 = getF32("latn.fnv.idf");
      this.fnvCoefQV1 = getInt8("latn.fnv.coef_q");
      this.fnvCoefSV1 = getF32("latn.fnv.coef_s");
      this.fnvIntV1 = getF32("latn.fnv.intercept");
      this.wMlpShort = 0;
      this.wMlpLong = 0;
      this.wBuckets = 0;
      this.wDim = 0;
      this.cBuckets = 0;
      this.cDim = 0;
      this.maxWords = 84;
      this.maxChars = 440;
      this.linBuckets = 0;
      this.linTemp = 1;
      this.hasSpan = false;
      this.spanBuckets = 0;
      this.spanCoefS = 1;
      this.spanInt = 0;
    }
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
  /** Return a mapping of the 23 supported language codes to English names. */
  static supportedLanguages() {
    const out = {};
    for (const [code, name] of Object.entries(LANGUAGE_NAMES)) {
      if (code !== "unknown" && code !== "uncertain" && code !== "other") {
        out[code] = name;
      }
    }
    return out;
  }
  /** Load Lipi model in Browser (via URL/fetch) or Node.js (via filesystem or custom path). */
  static async load(options = {}) {
    const resolvedOpts = typeof options === "string" ? { modelPath: options } : options;
    if (!resolvedOpts || typeof resolvedOpts !== "object") {
      throw new TypeError("Lipi.load expects an options object or model path string");
    }
    if (resolvedOpts.modelBytes !== void 0) {
      if (!(resolvedOpts.modelBytes instanceof Uint8Array || resolvedOpts.modelBytes instanceof ArrayBuffer)) {
        throw new TypeError("options.modelBytes must be a Uint8Array or ArrayBuffer");
      }
      const u8 = resolvedOpts.modelBytes instanceof Uint8Array ? resolvedOpts.modelBytes : new Uint8Array(resolvedOpts.modelBytes);
      return new _Lipi(await gunzipBytes(u8));
    }
    if (resolvedOpts.modelPath !== void 0 && typeof resolvedOpts.modelPath !== "string") {
      throw new TypeError("options.modelPath must be a string");
    }
    const isBrowser = typeof window !== "undefined" && typeof fetch !== "undefined";
    if (isBrowser && !resolvedOpts.modelPath) {
      throw new Error("In browser environments, Lipi.load() requires { modelPath } or { modelBytes }.");
    }
    const isHttp = !!resolvedOpts.modelPath && (resolvedOpts.modelPath.startsWith("http://") || resolvedOpts.modelPath.startsWith("https://") || resolvedOpts.modelPath.startsWith("blob:") || resolvedOpts.modelPath.startsWith("data:"));
    if (resolvedOpts.modelPath && (isBrowser || isHttp)) {
      const resp = await fetch(resolvedOpts.modelPath);
      if (!resp.ok) throw new Error(`Failed to fetch Lipi weights from ${resolvedOpts.modelPath}: HTTP ${resp.status}`);
      return new _Lipi(await gunzipBytes(new Uint8Array(await resp.arrayBuffer())));
    }
    const fs = await import("node:fs/promises");
    const path = await import("node:path");
    const url = await import("node:url");
    let targetPath = resolvedOpts.modelPath;
    if (targetPath && targetPath.startsWith("file://")) {
      targetPath = url.fileURLToPath(targetPath);
    }
    if (!targetPath) {
      let here = "";
      try {
        if (import.meta && import.meta.url) {
          here = path.dirname(url.fileURLToPath(import.meta.url));
        }
      } catch {
      }
      if (!here && typeof __dirname !== "undefined") {
        here = __dirname;
      }
      const candidates = [
        path.resolve(here, "../weights/lipi-next-v2.bin.gz"),
        path.resolve(here, "../../weights/lipi-next-v2.bin.gz"),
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
      throw new Error("Could not locate Lipi weights (lipi-next-v2.bin.gz). Pass { modelPath } explicitly.");
    }
    const buf = await fs.readFile(targetPath);
    return new _Lipi(await gunzipBytes(new Uint8Array(buf)));
  }
  scoreLatinV1(text) {
    const hashes = extractV1Hashes(text, this.maxTokensV1);
    const D = this.mlpEmbDimV1;
    const H = this.mlpHiddenDim;
    const C = this.latinLabels.length;
    const pooled = new Float32Array(D);
    const invN = 1 / hashes.length;
    for (let i = 0; i < hashes.length; i++) {
      const b = hashes[i] % this.mlpBucketsV1;
      const scale = this.embSV1[b] * invN;
      const rowOff = b * D;
      for (let d = 0; d < D; d++) pooled[d] += this.embQV1[rowOff + d] * scale;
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
      const b = hashes[i] % this.fnvBucketsV1;
      fnvCounts.set(b, (fnvCounts.get(b) || 0) + 1);
    }
    const activeIds = [];
    const activeW = [];
    let normSq = 0;
    for (const [b, cnt] of fnvCounts.entries()) {
      const w = (1 + Math.log(cnt)) * this.fnvIdfV1[b];
      activeIds.push(b);
      activeW.push(w);
      normSq += w * w;
    }
    const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
    const fnvLogits = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      let dot = 0;
      const rowOff = c * this.fnvBucketsV1;
      for (let k = 0; k < activeIds.length; k++) dot += activeW[k] * this.fnvCoefQV1[rowOff + activeIds[k]];
      fnvLogits[c] = dot * invNorm * this.fnvCoefSV1[c] + this.fnvIntV1[c];
    }
    const fnvProbs = softmaxInPlace(fnvLogits, this.fnvTempV1);
    const out = new Float32Array(C);
    const wLin = 1 - this.wMlpV1;
    for (let c = 0; c < C; c++) out[c] = this.wMlpV1 * mlpProbs[c] + wLin * fnvProbs[c];
    return out;
  }
  scoreLatin(text) {
    if (this.bundleFormat !== "lipi-next-v2") return this.scoreLatinV1(text);
    const { wa, ca, wc } = extractDualHashes(text, this.maxWords, this.maxChars);
    const D = this.wDim + this.cDim;
    const H = this.mlpHiddenDim;
    const C = this.latinLabels.length;
    const pooled = new Float32Array(D);
    const invW = 1 / wa.length;
    for (let i = 0; i < wa.length; i++) {
      const b = wa[i] % this.wBuckets;
      const sc = this.wEmbS[b] * invW;
      const rowOff = b * this.wDim;
      for (let d = 0; d < this.wDim; d++) pooled[d] += this.wEmbQ[rowOff + d] * sc;
    }
    const invC = 1 / ca.length;
    for (let i = 0; i < ca.length; i++) {
      const b = ca[i] % this.cBuckets;
      const sc = this.cEmbS[b] * invC;
      const rowOff = b * this.cDim;
      for (let d = 0; d < this.cDim; d++) pooled[this.wDim + d] += this.cEmbQ[rowOff + d] * sc;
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
    const counts = /* @__PURE__ */ new Map();
    for (let i = 0; i < wa.length; i++) {
      const b = wa[i] % this.linBuckets;
      counts.set(b, (counts.get(b) || 0) + 1);
    }
    for (let i = 0; i < ca.length; i++) {
      const b = ca[i] % this.linBuckets;
      counts.set(b, (counts.get(b) || 0) + 1);
    }
    const ids = [];
    const ws = [];
    let normSq = 0;
    for (const [b, cnt] of counts.entries()) {
      const w = (1 + Math.log(cnt)) * this.linIdf[b];
      ids.push(b);
      ws.push(w);
      normSq += w * w;
    }
    const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
    const linLogits = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      let dot = 0;
      const rowOff = c * this.linBuckets;
      for (let k = 0; k < ids.length; k++) dot += ws[k] * this.linCoefQ[rowOff + ids[k]];
      linLogits[c] = dot * invNorm * this.linCoefS[c] + this.linInt[c];
    }
    const linProbs = softmaxInPlace(linLogits, this.linTemp);
    const wMlp = wc <= 4 ? this.wMlpShort : this.wMlpLong;
    const wLin = 1 - wMlp;
    const out = new Float32Array(C);
    for (let c = 0; c < C; c++) out[c] = wMlp * mlpProbs[c] + wLin * linProbs[c];
    return out;
  }
  scoreNative(text, scriptFamily) {
    const m = this.nativeModels.get(scriptFamily);
    const C = m.labels.length;
    const counts = /* @__PURE__ */ new Map();
    if (this.bundleFormat === "lipi-next-v2") {
      const { wa, ca } = extractDualHashes(text, 84, 440);
      for (let i = 0; i < wa.length; i++) {
        const b = wa[i] % m.buckets;
        counts.set(b, (counts.get(b) || 0) + 1);
      }
      for (let i = 0; i < ca.length; i++) {
        const b = ca[i] % m.buckets;
        counts.set(b, (counts.get(b) || 0) + 1);
      }
    } else {
      const hashes = extractV1Hashes(text, this.maxTokensV1);
      for (let i = 0; i < hashes.length; i++) {
        const b = hashes[i] % m.buckets;
        counts.set(b, (counts.get(b) || 0) + 1);
      }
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
      for (let k = 0; k < ids.length; k++) dot += ws[k] * m.coefQ[rowOff + ids[k]];
      logits[c] = dot * invNorm * m.coefS[c] + m.intercept[c];
    }
    return { labels: m.labels, probs: softmaxInPlace(logits, m.temp) };
  }
  scoreSpanTokens(tokens) {
    if (!this.hasSpan) return tokens.map((tk) => isOtherToken(tk) ? null : 0.5);
    const probs = [];
    const b = this.spanBuckets;
    for (let idx = 0; idx < tokens.length; idx++) {
      const tk = tokens[idx];
      if (isOtherToken(tk)) {
        probs.push(null);
        continue;
      }
      const hs = extractWordCtxHashes(tokens, idx);
      const counts = /* @__PURE__ */ new Map();
      for (let i = 0; i < hs.length; i++) {
        const bk = hs[i] % b;
        counts.set(bk, (counts.get(bk) || 0) + 1);
      }
      let normSq = 0;
      let dot = 0;
      for (const [bk, cnt] of counts.entries()) {
        const w = (1 + Math.log(cnt)) * this.spanIdf[bk];
        normSq += w * w;
        dot += w * this.spanCoefQ[bk];
      }
      const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
      const logit = Math.max(-20, Math.min(20, dot * invNorm * this.spanCoefS + this.spanInt));
      let p = 1 / (1 + Math.exp(-logit));
      if (HYPH_SUFFIX_RE.test(tk.toLowerCase().replace(/[.,!?;:]+$/, ""))) p = Math.max(p, 0.85);
      probs.push(p);
    }
    return probs;
  }
  buildSegments(norm, primaryLang, tokenProbs, cachedMatrixIndic = null) {
    const toks = norm.split(" ");
    if (toks.length === 0 || toks.length === 1 && !toks[0]) return { segments: [], languagesDetected: [] };
    const tProbs = tokenProbs ?? (this.hasSpan ? this.scoreSpanTokens(toks) : null);
    let matrixIndic = cachedMatrixIndic || primaryLang;
    if (primaryLang === "en" && !cachedMatrixIndic && tProbs) {
      const indToks = toks.filter((_, i) => tProbs[i] !== null && tProbs[i] >= 0.62);
      if (indToks.length > 0) {
        const pInd = this.scoreLatin(indToks.join(" "));
        if (this.enIdx >= 0) pInd[this.enIdx] = 0;
        let bestI = 0;
        for (let i = 1; i < pInd.length; i++) if (pInd[i] > pInd[bestI]) bestI = i;
        matrixIndic = this.latinLabels[bestI];
      }
    }
    const tokScripts = toks.map((tk) => profileScripts(tk));
    const hasNativeIndic = tokScripts.some(
      (sc) => sc.dominantScript !== "Latin" && sc.dominantScript !== "Unknown"
    );
    const rawTagged = [];
    for (let idx = 0; idx < toks.length; idx++) {
      const tk = toks[idx];
      const sc = tokScripts[idx];
      if (sc.totalAlpha === 0 || isNonLinguisticToken(tk)) {
        rawTagged.push([tk, "other", "other", 1, false]);
        continue;
      }
      const dom = sc.dominantScript;
      if (dom !== "Latin") {
        let lg = primaryLang;
        if (dom in UNIQUE_SCRIPT_LANG) {
          lg = UNIQUE_SCRIPT_LANG[dom];
        } else if (this.nativeModels.has(dom)) {
          const nm = this.nativeModels.get(dom);
          if (nm.labels.includes(primaryLang)) {
            lg = primaryLang;
          } else {
            const res = this.scoreNative(tk, dom);
            let bi = 0;
            for (let i = 1; i < res.probs.length; i++) if (res.probs[i] > res.probs[bi]) bi = i;
            lg = res.labels[bi];
          }
        }
        rawTagged.push([tk, lg, "native", 0.98, false]);
        continue;
      }
      const pInd = tProbs && tProbs[idx] !== null ? tProbs[idx] : 0.5;
      const alphaLen = sc.totalAlpha;
      if (alphaLen < 2 || pInd >= 0.4 && pInd <= 0.6 || hasNativeIndic && alphaLen <= 2 && pInd < 0.9) {
        rawTagged.push([tk, "uncertain", "uncertain", Number(Math.max(pInd, 1 - pInd).toFixed(4)), true]);
      } else if (pInd > 0.6) {
        const lg = matrixIndic !== "en" ? matrixIndic : primaryLang;
        rawTagged.push([tk, lg, "romanized", Number(pInd.toFixed(4)), false]);
      } else {
        rawTagged.push([tk, "en", "english", Number((1 - pInd).toFixed(4)), false]);
      }
    }
    const merged = [];
    for (const [tk, lg, st, conf, unc] of rawTagged) {
      if (merged.length > 0 && merged[merged.length - 1][1] === lg && merged[merged.length - 1][2] === st) {
        const prev = merged[merged.length - 1];
        prev[0] = `${prev[0]} ${tk}`;
        prev[3] += conf;
        prev[4] += 1;
        prev[5] = unc;
      } else {
        merged.push([tk, lg, st, conf, 1, unc]);
      }
    }
    const segments = merged.map(([txt, lg, st, cSum, cnt, unc]) => ({
      text: txt,
      language: lg,
      languageName: LANGUAGE_NAMES[lg] || lg,
      writingStyle: st,
      confidence: Number((cSum / cnt).toFixed(4)),
      isUncertain: unc
    }));
    const counts = /* @__PURE__ */ new Map();
    for (const seg of segments) {
      if (seg.language !== "other" && seg.language !== "uncertain" && seg.language !== "unknown") {
        counts.set(seg.language, (counts.get(seg.language) || 0) + seg.text.split(" ").length);
      }
    }
    const ordered = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).map((e) => e[0]);
    if (primaryLang !== "unknown" && primaryLang !== "uncertain") {
      const i = ordered.indexOf(primaryLang);
      if (i > 0) ordered.splice(i, 1);
      if (i !== 0) ordered.unshift(primaryLang);
    }
    return { segments, languagesDetected: ordered };
  }
  runCore(text, topK, computeSegments) {
    const t0 = performance.now();
    if (typeof text !== "string") throw new TypeError("Input text must be a string");
    if (typeof topK !== "number" || !Number.isFinite(topK)) throw new TypeError("topK must be a finite number");
    const norm = normalizeInput(text);
    const toks = norm ? norm.split(" ") : [];
    const lowNorm = norm.toLowerCase();
    const scoringBase = toks.length > 0 && (norm.includes("@") || lowNorm.includes("http") || lowNorm.includes("www.")) ? toks.filter((tk) => !isNonLinguisticToken(tk)).join(" ") : norm;
    const sc = profileScripts(scoringBase);
    if (!scoringBase || sc.totalAlpha === 0) {
      let segments2 = [];
      if (computeSegments && toks.length > 0) {
        segments2 = this.buildSegments(norm, "unknown", null).segments;
      }
      return {
        primaryLanguage: "unknown",
        language: "unknown",
        languageName: "Unknown",
        writingStyle: "unknown",
        confidence: 0,
        isCodeMixed: false,
        codeMixed: false,
        isUncertain: true,
        isAmbiguous: false,
        script: "Unknown",
        languagesDetected: [],
        segments: segments2,
        alternatives: [],
        latencyMs: Number((performance.now() - t0).toFixed(3))
      };
    }
    let domScript = sc.dominantScript;
    const isMixed = sc.isMixedScript;
    let scoringText = scoringBase;
    if (domScript === "Latin" && isMixed) {
      let topIndic = "";
      let topCnt = 0;
      for (const [k, v] of Object.entries(sc.counts)) {
        if (k !== "Latin" && v > topCnt) {
          topCnt = v;
          topIndic = k;
        }
      }
      if (topIndic && topCnt >= 2 && topCnt / sc.totalAlpha >= 0.15) domScript = topIndic;
    }
    let scoringAlpha = sc.totalAlpha;
    if (domScript !== "Latin" && isMixed) {
      let buf = "";
      for (let i = 0; i < scoringBase.length; ) {
        const cp = scoringBase.codePointAt(i);
        const step = cp > 65535 ? 2 : 1;
        const ch = scoringBase.slice(i, i + step);
        i += step;
        buf += classifyCharScript(cp) === domScript || ch === " " ? ch : " ";
      }
      const filtered = buf.trim().replace(/\s+/g, " ");
      if (filtered) {
        scoringText = filtered;
        scoringAlpha = countScriptAlpha(filtered);
      }
    }
    if (domScript in UNIQUE_SCRIPT_LANG) {
      const lang = UNIQUE_SCRIPT_LANG[domScript];
      const conf = Number(Math.min(0.999, Math.max(0.8, sc.dominantRatio)).toFixed(4));
      let segments2 = [];
      let languagesDetected2 = [lang];
      if (computeSegments) {
        const built = this.buildSegments(norm, lang, null);
        segments2 = built.segments;
        languagesDetected2 = built.languagesDetected;
      } else if (isMixed && (sc.counts["Latin"] || 0) >= 2) {
        languagesDetected2 = [lang, "en"];
      }
      return {
        primaryLanguage: lang,
        language: lang,
        languageName: LANGUAGE_NAMES[lang] || lang,
        writingStyle: isMixed ? "mixed" : "native",
        confidence: conf,
        isCodeMixed: isMixed,
        codeMixed: isMixed,
        isUncertain: scoringAlpha < 3,
        isAmbiguous: false,
        script: domScript,
        languagesDetected: languagesDetected2,
        segments: segments2,
        alternatives: [{ language: lang, languageName: LANGUAGE_NAMES[lang] || lang, confidence: conf }],
        latencyMs: Number((performance.now() - t0).toFixed(3))
      };
    }
    let tokProbs = null;
    let cachedMatrixIndic = null;
    let candLabels;
    let probs;
    let baseStyle;
    let spanCm = false;
    if (this.nativeModels.has(domScript)) {
      const res = this.scoreNative(scoringText, domScript);
      candLabels = res.labels;
      probs = res.probs;
      baseStyle = isMixed ? "mixed" : "native";
    } else {
      candLabels = this.latinLabels;
      const probsFull = this.scoreLatin(scoringText);
      probs = probsFull;
      baseStyle = "latin";
      if (this.hasSpan && toks.length >= 2) {
        const enProbFull = this.enIdx >= 0 ? probsFull[this.enIdx] : 0;
        let topFullIdx = 0;
        for (let i = 1; i < probsFull.length; i++) if (probsFull[i] > probsFull[topFullIdx]) topFullIdx = i;
        const hasHyphCand = toks.some((tk) => tk.includes("-") && HYPH_SUFFIX_RE.test(tk.toLowerCase().replace(/[.,!?;:]+$/, "")));
        if (computeSegments || enProbFull >= 0.05 || hasHyphCand || detectLexicalCodemix(scoringBase, candLabels[topFullIdx], isMixed)) {
          tokProbs = this.scoreSpanTokens(toks);
          const indToks = [];
          const lowerIndToks = [];
          let enCnt = 0;
          let hasHyph = false;
          let maxP = 0;
          for (let i = 0; i < toks.length; i++) {
            const tk = toks[i];
            const p = tokProbs[i];
            if (p === null) continue;
            if (p > maxP) maxP = p;
            const isH = tk.includes("-") && HYPH_SUFFIX_RE.test(tk.toLowerCase().replace(/[.,!?;:]+$/, ""));
            if (isH) hasHyph = true;
            const alphaOnly = tk.replace(/[^a-zA-Z]/g, "");
            const isTitle = alphaOnly.length >= 2 && alphaOnly[0] >= "A" && alphaOnly[0] <= "Z" && alphaOnly.slice(1) === alphaOnly.slice(1).toLowerCase();
            if (p >= 0.68) {
              indToks.push(tk);
              if (!isTitle && p >= 0.72 || isH) lowerIndToks.push(tk);
            } else if (p <= 0.35) {
              enCnt++;
            }
          }
          const strongCodemix = lowerIndToks.length >= 2 && enCnt >= 1 || hasHyph && indToks.length >= 1 && enCnt >= 1;
          const singleStrong = lowerIndToks.length === 1 && enCnt >= 2 && maxP >= 0.92 && enProbFull < 0.96;
          if (strongCodemix || singleStrong) {
            spanCm = true;
            const pInd = this.scoreLatin(indToks.join(" "));
            if (this.enIdx >= 0) {
              pInd[this.enIdx] = 0;
              let sVal = 0;
              let bestIndIdx = 0;
              for (let j = 0; j < pInd.length; j++) {
                sVal += pInd[j];
                if (pInd[j] > pInd[bestIndIdx]) bestIndIdx = j;
              }
              if (sVal > 0) {
                cachedMatrixIndic = this.latinLabels[bestIndIdx];
                const wInd = lowerIndToks.length >= 2 || hasHyph || enProbFull < 0.92 ? 0.72 : 0.55;
                const fused = new Float32Array(pInd.length);
                for (let j = 0; j < pInd.length; j++) fused[j] = (1 - wInd) * probsFull[j] + wInd * (pInd[j] / sVal);
                probs = fused;
              }
            }
          }
        }
      }
    }
    const indices = Array.from({ length: probs.length }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    const top1Lang = candLabels[indices[0]];
    const top1Prob = probs[indices[0]];
    const top2Lang = indices.length > 1 ? candLabels[indices[1]] : top1Lang;
    const top2Prob = indices.length > 1 ? probs[indices[1]] : 0;
    const minAlphaReq = this.nativeModels.has(domScript) ? 3 : 4;
    const isUncertain = scoringAlpha < minAlphaReq || top1Prob < 0.45;
    const margin = top1Prob - top2Prob;
    const isAmbiguous = margin < 0.16 || isAmbiguousPair(top1Lang, top2Lang) && top1Prob < 0.72 && top2Prob >= 0.15;
    const lexCm = detectLexicalCodemix(scoringBase, top1Lang, isMixed);
    const codeMixed = Boolean(isMixed || spanCm || lexCm);
    let writingStyle;
    if (baseStyle === "latin") {
      if (top1Lang === "en" && !codeMixed) writingStyle = "english";
      else if (isMixed || codeMixed && top1Lang === "en") writingStyle = "mixed";
      else writingStyle = "romanized";
    } else {
      writingStyle = baseStyle;
    }
    const alternatives = indices.slice(0, Math.max(1, topK)).map((idx) => ({
      language: candLabels[idx],
      languageName: LANGUAGE_NAMES[candLabels[idx]] || candLabels[idx],
      confidence: Number(probs[idx].toFixed(4))
    }));
    let segments = [];
    let languagesDetected = [top1Lang];
    if (computeSegments) {
      const built = this.buildSegments(norm, top1Lang, tokProbs, cachedMatrixIndic);
      segments = built.segments;
      languagesDetected = built.languagesDetected;
    } else if (codeMixed && top1Lang !== "en") {
      languagesDetected = [top1Lang, "en"];
    }
    return {
      primaryLanguage: top1Lang,
      language: top1Lang,
      languageName: LANGUAGE_NAMES[top1Lang] || top1Lang,
      writingStyle,
      confidence: Number(top1Prob.toFixed(4)),
      isCodeMixed: codeMixed,
      codeMixed,
      isUncertain,
      isAmbiguous,
      script: domScript,
      languagesDetected,
      segments,
      alternatives,
      latencyMs: Number((performance.now() - t0).toFixed(3))
    };
  }
  detect(text, topK = 3) {
    const res = this.runCore(text, topK, false);
    return {
      language: res.language,
      languageName: res.languageName,
      writingStyle: res.writingStyle,
      confidence: res.confidence,
      codeMixed: res.codeMixed,
      isUncertain: res.isUncertain,
      isAmbiguous: res.isAmbiguous,
      script: res.script,
      alternatives: res.alternatives,
      latencyMs: res.latencyMs
    };
  }
  detectDetailed(text, topK = 3) {
    return this.runCore(text, topK, true);
  }
  detectBatch(texts, topK = 3) {
    if (!Array.isArray(texts)) {
      throw new TypeError("detectBatch expects an array of strings");
    }
    return texts.map((t) => this.detect(t, topK));
  }
  detectDetailedBatch(texts, topK = 3) {
    if (!Array.isArray(texts)) {
      throw new TypeError("detectDetailedBatch expects an array of strings");
    }
    return texts.map((t) => this.detectDetailed(t, topK));
  }
};
export {
  LANGUAGE_NAMES,
  Lipi
};
