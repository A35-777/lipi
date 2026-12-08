import { Lipi } from "./assets/lipi.js";

const EXAMPLES = [
  { label: "Hinglish", text: "kal tum kya kar rahe ho?" },
  { label: "Tanglish", text: "naan school ku poren" },
  { label: "Banglish", text: "ami aaj college jabo na" },
  { label: "Tenglish", text: "nenu repu office ki veltunnanu" },
  { label: "Code-Mixed", text: "kal morning meeting cancel ho gaya because of internet problem" },
  { label: "Devanagari", text: "मैं आज स्कूल जा रहा हूँ" },
  { label: "Tamil Script", text: "தமிழ் ஒரு செம்மொழி ஆகும்" },
  { label: "Mixed Script", text: "आज का meeting बहुत important है" },
  { label: "Hindustani (Hi/Ur)", text: "kal school mein bahut maza aaya" },
  { label: "English", text: "A tiny privacy-first detector built for Indian languages." },
];

const SUPPORTED_LANGS = [
  ["Hindi", "hi", "Devanagari / Hinglish", "Tier 1"],
  ["Tamil", "ta", "Tamil / Tanglish", "Tier 1"],
  ["Bengali", "bn", "Bengali / Banglish", "Tier 1"],
  ["Telugu", "te", "Telugu / Tenglish", "Tier 1"],
  ["Marathi", "mr", "Devanagari / Marathinglish", "Tier 1"],
  ["Gujarati", "gu", "Gujarati / Gujlish", "Tier 1"],
  ["Kannada", "kn", "Kannada / Kanglish", "Tier 1"],
  ["Malayalam", "ml", "Malayalam / Manglish", "Tier 1"],
  ["Punjabi", "pa", "Gurmukhi / Punglish", "Tier 1"],
  ["Urdu", "ur", "Perso-Arabic / Roman Urdu", "Tier 1"],
  ["Sindhi", "sd", "Perso-Arabic / Roman Sindhi", "Tier 1"],
  ["English", "en", "Latin", "Tier 1"],
  ["Assamese", "as", "Bengali / Romanized", "Tier 2"],
  ["Nepali", "ne", "Devanagari / Romanized", "Tier 2"],
  ["Odia", "or", "Odia / Romanized", "Tier 2"],
  ["Sanskrit", "sa", "Devanagari / Romanized", "Tier 2"],
  ["Maithili", "mai", "Devanagari / Romanized", "Tier 2"],
  ["Konkani", "kok", "Devanagari / Romanized", "Tier 2"],
  ["Kashmiri", "ks", "Perso-Arabic / Romanized", "Tier 2"],
  ["Bodo", "brx", "Devanagari / Romanized", "Tier 2"],
  ["Manipuri", "mni", "Meitei Mayek / Romanized", "Tier 2"],
  ["Dogri", "doi", "Devanagari (Native)", "Native"],
  ["Santali", "sat", "Ol Chiki (Native)", "Native"],
];

let detector = null;

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("lipi-theme", theme);
  const btn = document.getElementById("theme-toggle");
  if (btn) btn.textContent = theme === "light" ? "Dark" : "Light";
}

function initTheme() {
  const saved = localStorage.getItem("lipi-theme") || "dark";
  setTheme(saved);
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    setTheme(cur === "dark" ? "light" : "dark");
  });
}

function initCopyButtons() {
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const txt = btn.getAttribute("data-copy");
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        const old = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => (btn.textContent = old), 1400);
      } catch {
        // ignore clipboard restrictions
      }
    });
  });
}

function initCodeTabs() {
  const tabs = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll("[data-tab-panel]");
  tabs.forEach((t) => {
    t.addEventListener("click", () => {
      const target = t.getAttribute("data-tab");
      tabs.forEach((x) => x.classList.toggle("active", x === t));
      panels.forEach((p) => {
        p.hidden = p.getAttribute("data-tab-panel") !== target;
      });
    });
  });
}

function renderLanguages() {
  const grid = document.getElementById("supported-lang-grid");
  if (!grid) return;
  grid.innerHTML = SUPPORTED_LANGS.map(
    ([name, code, scripts, tier]) => `
    <div class="lang-chip">
      <strong>${name} <code>${code}</code></strong>
      <span>${scripts} · ${tier}</span>
    </div>`
  ).join("");
}

function renderDetection(res) {
  const langEl = document.getElementById("pg-lang");
  const codeEl = document.getElementById("pg-code");
  const badgesEl = document.getElementById("pg-badges");
  const barEl = document.getElementById("pg-conf-bar");
  const confTextEl = document.getElementById("pg-conf-text");
  const altsEl = document.getElementById("pg-alts");
  const scriptEl = document.getElementById("pg-script");
  const latEl = document.getElementById("pg-latency");

  if (!langEl) return;
  langEl.textContent = res.languageName;
  codeEl.textContent = res.language;
  const pct = (res.confidence * 100).toFixed(1);
  barEl.style.width = `${Math.min(100, Math.max(0, res.confidence * 100))}%`;
  confTextEl.textContent = `${pct}% calibrated confidence`;

  const badges = [];
  badges.push(`<span class="badge badge-accent">${res.writingStyle}</span>`);
  if (res.codeMixed) badges.push(`<span class="badge badge-indigo">code-mixed: true</span>`);
  else badges.push(`<span class="badge">code-mixed: false</span>`);
  if (res.isUncertain) badges.push(`<span class="badge badge-warn">low evidence / uncertain</span>`);
  else if (res.isAmbiguous) badges.push(`<span class="badge badge-warn">ambiguous pair</span>`);
  else badges.push(`<span class="badge badge-success">confident</span>`);
  badgesEl.innerHTML = badges.join("");

  if (res.alternatives.length === 0) {
    altsEl.innerHTML = `<div class="alt-row"><span style="color:var(--text-muted)">No linguistic signal</span></div>`;
  } else {
    altsEl.innerHTML = res.alternatives
      .map(
        (alt) => `
      <div class="alt-row">
        <span>${alt.languageName} <small style="color:var(--text-muted)">(${alt.language})</small></span>
        <div class="alt-track"><div class="alt-fill" style="width:${(alt.confidence * 100).toFixed(1)}%"></div></div>
        <span style="text-align:right;font-family:var(--font-mono)">${(alt.confidence * 100).toFixed(1)}%</span>
      </div>`
      )
      .join("");
  }

  scriptEl.textContent = `Script: ${res.script}`;
  latEl.textContent = `Browser inference: ${res.latencyMs.toFixed(2)} ms`;
}

async function initPlayground() {
  const input = document.getElementById("pg-input");
  const statusEl = document.getElementById("pg-status");
  const pillsWrap = document.getElementById("example-pills");

  if (pillsWrap) {
    pillsWrap.innerHTML = EXAMPLES.map(
      (ex, i) => `<button class="pill ${i === 0 ? "active" : ""}" type="button" data-idx="${i}">${ex.label}</button>`
    ).join("");
    pillsWrap.querySelectorAll(".pill").forEach((p) => {
      p.addEventListener("click", () => {
        pillsWrap.querySelectorAll(".pill").forEach((x) => x.classList.remove("active"));
        p.classList.add("active");
        const ex = EXAMPLES[Number(p.getAttribute("data-idx"))];
        if (input && ex) {
          input.value = ex.text;
          if (detector) renderDetection(detector.detect(input.value, 4));
        }
      });
    });
  }

  if (input) {
    input.value = EXAMPLES[0].text;
    input.addEventListener("input", () => {
      if (detector) renderDetection(detector.detect(input.value, 4));
    });
  }

  try {
    const t0 = performance.now();
    detector = await Lipi.load({ modelPath: "./weights/lipi-v1.bin.gz" });
    const loadMs = (performance.now() - t0).toFixed(0);
    if (statusEl) {
      statusEl.innerHTML = `<span class="eyebrow-dot"></span> Model loaded locally (${loadMs} ms) · 100% offline`;
    }
    if (input) renderDetection(detector.detect(input.value, 4));
  } catch (err) {
    if (statusEl) {
      statusEl.textContent = `Failed to load local model: ${err?.message || err}`;
    }
  }
}

async function loadBenchmarks() {
  try {
    const res = await fetch("./data/results.json");
    if (!res.ok) return;
    const data = await res.json();
    const subs = data.lipi_subsets || {};
    const lat = data.latency || {};
    const comp = data.competitors || {};

    const fmtPct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(2)}%` : "—");
    document.getElementById("kpi-rom-acc").textContent = fmtPct(subs.romanized_plus_en?.core12_accuracy);
    document.getElementById("kpi-rom-f1").textContent = fmtPct(subs.romanized_plus_en?.core12_macro_f1);
    document.getElementById("kpi-size").textContent = lat.weights_compressed_mb ? `${lat.weights_compressed_mb} MB` : "—";
    document.getElementById("kpi-lat").textContent = lat.single_avg_ms ? `${lat.single_avg_ms.toFixed(2)} ms` : "—";

    // Competitor comparison table
    const tbody = document.getElementById("comp-table-body");
    if (tbody) {
      const rows = [
        {
          name: "Lipi v1.0.0 (Ours)",
          highlight: true,
          size: `${lat.weights_compressed_mb ?? "—"} MB (gz)`,
          romAcc: fmtPct(subs.romanized_plus_en?.accuracy),
          core12: fmtPct(subs.romanized_plus_en?.core12_accuracy),
          bhashaRom: fmtPct(subs.bhasha_romanized?.accuracy),
          native: fmtPct(subs.native_bhasha?.accuracy),
          codemix: fmtPct(subs.codemix_dakshina?.accuracy),
          latency: `${lat.single_avg_ms?.toFixed(2) ?? "—"} ms`,
        },
      ];

      if (comp.fastText_baseline_latn) {
        const ft = comp.fastText_baseline_latn;
        rows.push({
          name: "fastText Supervised Baseline (reproduced)",
          size: `${ft.model_size_mb} MB`,
          romAcc: fmtPct(ft.test_romanized_all?.accuracy),
          core12: fmtPct(ft.test_romanized_all?.core12_accuracy),
          bhashaRom: fmtPct(ft.test_bhasha_romanized?.accuracy),
          native: "— (Latin only)",
          codemix: fmtPct(ft.test_codemix?.accuracy),
          latency: `${ft.test_romanized_all?.avg_latency_ms?.toFixed(2) ?? "—"} ms`,
        });
      }
      if (comp.IndicLID_FTR || comp.IndicLID_FTN) {
        const ftr = comp.IndicLID_FTR || {};
        const ftn = comp.IndicLID_FTN || {};
        const totalSize = ((ftr.model_size_mb || 0) + (ftn.model_size_mb || 0)).toFixed(1);
        rows.push({
          name: "AI4Bharat IndicLID (FTR + FTN)",
          size: `${totalSize} MB`,
          romAcc: fmtPct(ftr.test_romanized_all?.accuracy),
          core12: fmtPct(ftr.test_romanized_all?.core12_accuracy),
          bhashaRom: fmtPct(ftr.test_bhasha_romanized?.accuracy),
          native: fmtPct(ftn.test_native?.accuracy),
          codemix: fmtPct(ftr.test_codemix?.accuracy),
          latency: `${ftr.test_romanized_all?.avg_latency_ms?.toFixed(2) ?? "—"} ms`,
        });
      }
      if (comp.GlotLID_v4_small) {
        const gl = comp.GlotLID_v4_small;
        rows.push({
          name: "GlotLID v4 small (.ftz)",
          size: `${gl.model_size_mb} MB`,
          romAcc: fmtPct(gl.test_romanized_all?.accuracy),
          core12: fmtPct(gl.test_romanized_all?.core12_accuracy),
          bhashaRom: fmtPct(gl.test_bhasha_romanized?.accuracy),
          native: fmtPct(gl.test_native?.accuracy),
          codemix: fmtPct(gl.test_codemix?.accuracy),
          latency: `${gl.test_romanized_all?.avg_latency_ms?.toFixed(2) ?? "—"} ms`,
        });
      }

      tbody.innerHTML = rows
        .map(
          (r) => `
        <tr class="${r.highlight ? "highlight-row" : ""}">
          <td>${r.name}</td>
          <td>${r.size}</td>
          <td>${r.romAcc}</td>
          <td>${r.core12}</td>
          <td>${r.bhashaRom}</td>
          <td>${r.native}</td>
          <td>${r.codemix}</td>
          <td>${r.latency}</td>
        </tr>`
        )
        .join("");
    }

    // Per-language table
    const csvRes = await fetch("./data/per_language.csv");
    if (csvRes.ok) {
      const csvTxt = await csvRes.text();
      const lines = csvTxt.trim().split(/\r?\n/).slice(1);
      const romRows = lines
        .map((l) => l.split(","))
        .filter((cols) => cols[0] === "romanized_plus_en");
      const plBody = document.getElementById("per-lang-body");
      if (plBody) {
        plBody.innerHTML = romRows
          .map(
            ([, code, name, prec, rec, f1, sup]) => `
          <tr>
            <td><strong>${name}</strong> <code>${code}</code></td>
            <td>${(Number(prec) * 100).toFixed(2)}%</td>
            <td>${(Number(rec) * 100).toFixed(2)}%</td>
            <td><strong>${(Number(f1) * 100).toFixed(2)}%</strong></td>
            <td>${sup}</td>
          </tr>`
          )
          .join("");
      }
    }
  } catch {
    // benchmarks load silently if local preview lacks data
  }
}

initTheme();
initCopyButtons();
initCodeTabs();
renderLanguages();
initPlayground();
loadBenchmarks();
