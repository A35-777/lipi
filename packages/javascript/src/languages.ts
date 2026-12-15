export const LANGUAGE_NAMES: Record<string, string> = {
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
  other: "Other",
};

export const UNIQUE_SCRIPT_LANG: Record<string, string> = {
  Tamil: "ta",
  Telugu: "te",
  Kannada: "kn",
  Malayalam: "ml",
  Gujarati: "gu",
  Gurmukhi: "pa",
  Oriya: "or",
  Meitei: "mni",
  Ol_Chiki: "sat",
};

const AMBIGUOUS_PAIR_KEYS = new Set([
  "hi:ur",
  "hi:mr",
  "pa:sd",
  "as:bn",
  "ml:ta",
  "hi:mai",
  "kok:mr",
]);

export function isAmbiguousPair(a: string, b: string): boolean {
  if (a === b) return false;
  return AMBIGUOUS_PAIR_KEYS.has(a < b ? `${a}:${b}` : `${b}:${a}`);
}

const SCRIPT_RANGES: Array<[string, number, number]> = [
  ["Devanagari", 0x0900, 0x097f],
  ["Devanagari", 0xa8e0, 0xa8ff],
  ["Devanagari", 0x1cd0, 0x1cff],
  ["Bengali", 0x0980, 0x09ff],
  ["Gurmukhi", 0x0a00, 0x0a7f],
  ["Gujarati", 0x0a80, 0x0aff],
  ["Oriya", 0x0b00, 0x0b7f],
  ["Tamil", 0x0b80, 0x0bff],
  ["Telugu", 0x0c00, 0x0c7f],
  ["Kannada", 0x0c80, 0x0cff],
  ["Malayalam", 0x0d00, 0x0d7f],
  ["Arabic", 0x0600, 0x06ff],
  ["Arabic", 0x0750, 0x077f],
  ["Arabic", 0x08a0, 0x08ff],
  ["Arabic", 0xfb50, 0xfdff],
  ["Arabic", 0xfe70, 0xfeff],
  ["Meitei", 0xabc0, 0xabff],
  ["Meitei", 0xaae0, 0xaaff],
  ["Ol_Chiki", 0x1c50, 0x1c7f],
];

const NON_ALPHA_SCRIPT_RANGES: Array<[number, number]> = [
  [0x060c, 0x060c],
  [0x061b, 0x061b],
  [0x061f, 0x061f],
  [0x0660, 0x066d],
  [0x06d4, 0x06d4],
  [0x06f0, 0x06f9],
  [0x0964, 0x0970],
  [0x09e6, 0x09f1],
  [0x09f2, 0x09fa],
  [0x0a66, 0x0a6f],
  [0x0ae6, 0x0aef],
  [0x0af1, 0x0af1],
  [0x0b66, 0x0b70],
  [0x0be6, 0x0bfa],
  [0x0c66, 0x0c6f],
  [0x0c78, 0x0c7f],
  [0x0ce6, 0x0cef],
  [0x0d66, 0x0d79],
  [0xabeb, 0xabeb],
  [0xabf0, 0xabf9],
  [0x1c50, 0x1c59],
  [0x1c7e, 0x1c7f],
];

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const ENGLISH_MARKERS = new Set([
  "the", "and", "that", "this", "with", "for", "from", "they", "have", "has",
  "had", "was", "were", "are", "been", "being", "will", "would", "could",
  "should", "can", "about", "which", "when", "where", "what", "who", "why",
  "how", "there", "their", "these", "those", "your", "our", "you", "she",
  "his", "her", "but", "not", "just", "very", "more", "most", "some", "any",
  "all", "only", "also", "after", "before", "because", "while", "during",
  "into", "over", "under", "between", "through", "without", "within", "still",
  "really", "actually", "basically", "already", "always", "never", "maybe",
  "today", "tomorrow", "yesterday", "morning", "evening", "night", "weekend",
  "meeting", "office", "college", "project", "problem", "message", "video",
  "movie", "movies", "internet", "online", "phone", "call", "friend", "friends",
  "brother", "sister", "family", "people", "person", "things", "something",
  "everything", "nothing", "anything", "someone", "everyone", "working",
  "going", "coming", "doing", "making", "getting", "trying", "looking",
  "waiting", "talking", "telling", "saying", "playing", "watching", "reading",
  "writing", "cancel", "cancelled", "update", "updated", "deploy", "deployed",
  "please", "thanks", "thank", "sorry", "hello", "good", "great", "nice",
  "awesome", "better", "best", "late", "early", "busy", "free", "ready",
  "happy", "check", "start", "started", "finish", "finished", "email", "app",
  "ticket", "train", "flight", "hotel", "dinner", "lunch", "breakfast",
  "birthday", "party", "work", "time", "week", "month", "year",
]);

export function normalizeInput(text: string): string {
  if (!text) return "";
  let s = text.normalize("NFC");
  if (/[\uff01-\uff5e]/.test(s)) {
    s = s.replace(/[\uff01-\uff5e]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0xfee0));
  }
  return s
    .replace(/[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function isNonLinguisticToken(tok: string): boolean {
  const t = tok.trim();
  if (!t) return true;
  const low = t.toLowerCase();
  if (t.startsWith("@") || low.startsWith("http://") || low.startsWith("https://") || low.startsWith("www.")) {
    return true;
  }
  if (t.includes("@") && EMAIL_RE.test(t)) return true;
  return false;
}

export function classifyCharScript(cp: number): string | null {
  if ((cp >= 0x0041 && cp <= 0x005a) || (cp >= 0x0061 && cp <= 0x007a)) {
    return "Latin";
  }
  if (cp < 0x0080) return null;
  if ((cp >= 0x00c0 && cp <= 0x024f) || (cp >= 0x1e00 && cp <= 0x1eff)) {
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

export function countScriptAlpha(text: string): number {
  let total = 0;
  for (let i = 0; i < text.length; ) {
    const cp = text.codePointAt(i)!;
    i += cp > 0xffff ? 2 : 1;
    if (classifyCharScript(cp) !== null) total++;
  }
  return total;
}

export interface ScriptProfile {
  counts: Record<string, number>;
  totalAlpha: number;
  dominantScript: string;
  dominantRatio: number;
  isMixedScript: boolean;
}

export function profileScripts(text: string): ScriptProfile {
  const counts: Record<string, number> = {};
  let totalAlpha = 0;
  for (let i = 0; i < text.length; ) {
    const cp = text.codePointAt(i)!;
    i += cp > 0xffff ? 2 : 1;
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
      isMixedScript: false,
    };
  }
  let domScript = "Unknown";
  let domCount = 0;
  const vals: number[] = [];
  for (const [k, v] of Object.entries(counts)) {
    vals.push(v);
    if (v > domCount) {
      domCount = v;
      domScript = k;
    }
  }
  vals.sort((a, b) => b - a);
  const isMixedScript =
    vals.length > 1 && vals[1] >= 2 && vals[1] / totalAlpha >= 0.1;

  return {
    counts,
    totalAlpha,
    dominantScript: domScript,
    dominantRatio: domCount / totalAlpha,
    isMixedScript,
  };
}

export function detectLexicalCodemix(
  text: string,
  predictedLang: string,
  isMixedScript: boolean
): boolean {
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
