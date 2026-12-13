import { Lipi } from "./assets/lipi.js";

const LANGUAGES = [
  ["hi", "Hindi", "Devanagari + Romanized (Hinglish)"],
  ["ta", "Tamil", "Tamil + Romanized (Tanglish)"],
  ["bn", "Bengali", "Bengali + Romanized (Banglish)"],
  ["te", "Telugu", "Telugu + Romanized (Tenglish)"],
  ["mr", "Marathi", "Devanagari + Romanized"],
  ["gu", "Gujarati", "Gujarati + Romanized"],
  ["kn", "Kannada", "Kannada + Romanized"],
  ["ml", "Malayalam", "Malayalam + Romanized"],
  ["pa", "Punjabi", "Gurmukhi + Romanized"],
  ["ur", "Urdu", "Arabic + Romanized"],
  ["sd", "Sindhi", "Arabic + Romanized"],
  ["en", "English", "Latin"],
  ["as", "Assamese", "Bengali + Romanized"],
  ["ne", "Nepali", "Devanagari + Romanized"],
  ["or", "Odia", "Odia + Romanized"],
  ["sa", "Sanskrit", "Devanagari + Romanized"],
  ["mai", "Maithili", "Devanagari + Romanized (Cleaned)"],
  ["kok", "Konkani", "Devanagari + Romi Konkani"],
  ["ks", "Kashmiri", "Arabic/Devanagari + Romanized"],
  ["brx", "Bodo", "Devanagari + Romanized"],
  ["mni", "Manipuri", "Bengali/Meitei + Romanized"],
  ["doi", "Dogri", "Devanagari (Native primary)"],
  ["sat", "Santali", "Ol Chiki (Native primary)"],
];

const detectors = {
  next: null,
  v1: null,
};
let activeModel = "next";
let compareMode = false;

function pct(v) {
  return typeof v === "number" ? `${(v * 100).toFixed(2)}%` : "—";
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function setupTheme() {
  const btn = document.getElementById("theme-toggle");
  const saved = localStorage.getItem("lipi-theme");
  if (saved) document.documentElement.setAttribute("data-theme", saved);
  const updateLabel = () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    btn.textContent = cur === "light" ? "Dark Mode" : "Light Mode";
  };
  updateLabel();
  btn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("lipi-theme", next);
    updateLabel();
  });
}

function setupCopyButtons() {
  document.querySelectorAll("[data-copy], [data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.getAttribute("data-copy-target");
      const txt = targetId
        ? document.getElementById(targetId)?.textContent || ""
        : btn.getAttribute("data-copy") || "";
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        const old = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = old), 1200);
      } catch {
        // ignore clipboard permission errors
      }
    });
  });
}

function setupCodeTabs() {
  const btns = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  btns.forEach((btn) => {
    btn.addEventListener("click", () => {
      btns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.getAttribute("data-tab");
      panels.forEach((p) => {
        p.hidden = p.id !== `tab-${target}`;
      });
    });
  });
}

function renderLanguagesGrid() {
  const grid = document.getElementById("lang-grid");
  grid.innerHTML = LANGUAGES.map(
    ([code, name, desc]) => `
      <div class="lang-chip">
        <strong>${name} <code>(${code})</code></strong>
        <span>${desc}</span>
      </div>`
  ).join("");
}

function renderSegments(segments) {
  const segEl = document.getElementById("pg-segments");
  if (!segments || segments.length === 0) {
    segEl.innerHTML = '<span style="color: var(--text-muted); font-size: 0.82rem;">No segments</span>';
    return;
  }
  segEl.innerHTML = segments
    .map((seg) => {
      const cls =
        seg.language === "en"
          ? "seg-en"
          : seg.isUncertain || seg.language === "uncertain"
          ? "seg-unc"
          : "seg-indic";
      return `<span class="seg-chip ${cls}"><span>${escapeHtml(seg.text)}</span><span class="seg-tag">${escapeHtml(seg.language)}</span></span>`;
    })
    .join("");
}

function renderPrediction(res, otherRes = null, otherLabel = "") {
  document.getElementById("pg-lang").textContent = res.languageName;
  document.getElementById("pg-code").textContent = `(${res.language})`;
  document.getElementById("pg-conf").textContent = `${(res.confidence * 100).toFixed(1)}%`;
  document.getElementById("pg-conf-bar").style.width = `${Math.max(2, Math.round(res.confidence * 100))}%`;
  document.getElementById("pg-latency").textContent = `Inference: ${res.latencyMs.toFixed(2)} ms (browser JS)`;
  document.getElementById("pg-model-footer").textContent =
    activeModel === "next"
      ? "Lipi Next v2.0.0 (9.55 MiB) · Local Browser JS"
      : "Lipi v1.0.0 (5.91 MiB) · Legacy Model";

  const badges = [];
  badges.push(`<span class="badge badge-accent">${escapeHtml(res.writingStyle)}</span>`);
  badges.push(`<span class="badge badge-indigo">Script: ${escapeHtml(res.script)}</span>`);
  if (res.languagesDetected && res.languagesDetected.length > 0) {
    badges.push(`<span class="badge badge-indigo">Detected: ${res.languagesDetected.map(escapeHtml).join(" + ")}</span>`);
  }
  if (res.codeMixed) {
    badges.push(`<span class="badge badge-warn">Code-Mixed</span>`);
  }
  if (res.isUncertain) {
    badges.push(`<span class="badge badge-warn">Uncertain</span>`);
  } else if (res.isAmbiguous) {
    badges.push(`<span class="badge badge-warn">Ambiguous Pair</span>`);
  } else {
    badges.push(`<span class="badge badge-success">High Confidence</span>`);
  }
  document.getElementById("pg-badges").innerHTML = badges.join("");

  renderSegments(res.segments);

  const altsEl = document.getElementById("pg-alts");
  altsEl.innerHTML = (res.alternatives || [])
    .slice(0, 4)
    .map(
      (alt) => `
      <div class="alt-row">
        <span>${escapeHtml(alt.languageName)} (${escapeHtml(alt.language)})</span>
        <div class="alt-track"><div class="alt-fill" style="width: ${Math.max(1, Math.round(alt.confidence * 100))}%"></div></div>
        <span style="text-align: right;">${(alt.confidence * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  const compareStrip = document.getElementById("pg-compare-strip");
  if (compareMode && otherRes) {
    compareStrip.style.display = "block";
    compareStrip.innerHTML =
      `<strong>${escapeHtml(otherLabel)}:</strong> ${escapeHtml(otherRes.languageName)} (<code>${escapeHtml(otherRes.language)}</code>) · ${(otherRes.confidence * 100).toFixed(1)}% · codeMixed=${otherRes.codeMixed} · ${otherRes.latencyMs.toFixed(2)} ms`;
  } else {
    compareStrip.style.display = "none";
  }

  const rawJsonEl = document.getElementById("pg-raw-json");
  if (rawJsonEl) {
    rawJsonEl.textContent = JSON.stringify(res, null, 2);
  }
}

async function ensureDetector(which) {
  if (detectors[which]) return detectors[which];
  const statusEl = document.getElementById("pg-status");
  const modelPath = which === "next" ? "./weights/lipi-next-v2.bin.gz" : "./weights/lipi-v1.bin.gz";
  const label = which === "next" ? "Lipi Next v2.0.0 (9.55 MiB)" : "Lipi v1.0.0 (5.91 MiB)";
  statusEl.textContent = `Loading ${label}...`;
  const t0 = performance.now();
  detectors[which] = await Lipi.load({ modelPath });
  const loadMs = (performance.now() - t0).toFixed(0);
  statusEl.textContent = `Ready · ${label} (${loadMs} ms)`;
  return detectors[which];
}

async function runInferenceNow() {
  const input = document.getElementById("pg-input");
  const statusEl = document.getElementById("pg-status");
  try {
    const mainDet = await ensureDetector(activeModel);
    const res = mainDet.detectDetailed(input.value, 4);
    let otherRes = null;
    let otherLabel = "";
    if (compareMode) {
      const otherKey = activeModel === "next" ? "v1" : "next";
      const otherDet = await ensureDetector(otherKey);
      otherRes = otherDet.detectDetailed(input.value, 4);
      otherLabel = otherKey === "v1" ? "Lipi v1.0.0 Comparison" : "Lipi Next v2.0.0 Comparison";
      statusEl.textContent = "Ready · Both v2.0.0 & v1.0.0 loaded locally";
    }
    renderPrediction(res, otherRes, otherLabel);
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

async function initPlayground() {
  const input = document.getElementById("pg-input");
  const nextBtn = document.getElementById("ver-next-btn");
  const v1Btn = document.getElementById("ver-v1-btn");
  const cmpBtn = document.getElementById("compare-toggle-btn");

  await ensureDetector("next");
  await runInferenceNow();

  input.addEventListener("input", () => {
    document.querySelectorAll("#example-pills .pill").forEach((p) => p.classList.remove("active"));
    runInferenceNow();
  });

  nextBtn.addEventListener("click", async () => {
    activeModel = "next";
    nextBtn.classList.add("active");
    v1Btn.classList.remove("active");
    await runInferenceNow();
  });

  v1Btn.addEventListener("click", async () => {
    activeModel = "v1";
    v1Btn.classList.add("active");
    nextBtn.classList.remove("active");
    await runInferenceNow();
  });

  cmpBtn.addEventListener("click", async () => {
    compareMode = !compareMode;
    cmpBtn.classList.toggle("active", compareMode);
    await runInferenceNow();
  });

  document.querySelectorAll("#example-pills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("#example-pills .pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      input.value = pill.getAttribute("data-text") || "";
      runInferenceNow();
    });
  });
}

function deltaHtml(vNext, vOld, lowerIsBetter = false) {
  if (typeof vNext !== "number" || typeof vOld !== "number") return "—";
  const diff = (vNext - vOld) * (lowerIsBetter ? 1 : 100);
  const sign = diff > 0 ? "+" : "";
  const unit = lowerIsBetter ? " ms" : " pp";
  const isGood = lowerIsBetter ? diff <= 0 : diff >= 0;
  const cls = isGood ? "badge-success" : "badge-warn";
  return `<span class="badge ${cls}">${sign}${diff.toFixed(2)}${unit}</span>`;
}

async function loadBenchmarks() {
  try {
    const [v1VsNextResp, compResp, resNextResp, csvResp] = await Promise.all([
      fetch("./data/v1_vs_next.json"),
      fetch("./data/competitors_next.json"),
      fetch("./data/results_next.json"),
      fetch("./data/per_language_next.csv"),
    ]);
    const v1VsNext = await v1VsNextResp.json();
    const comps = await compResp.json();
    const resNext = await resNextResp.json();
    const csvText = await csvResp.text();

    const v1 = v1VsNext["v1.0.0"];
    const nx = v1VsNext["lipi_next_v2.0.0"];
    const nxSubs = resNext.lipi_next_subsets || {};
    const origComp = resNext.competitors_original || {};

    const comparisonRows = [
      ["Strict Zero-Exposure External OOD (9 unseen corpora)", nxSubs.strict_ood_rom_all?.count || 3981, pct(v1.strict_ood_rom_acc), pct(nx.strict_ood_rom_acc), deltaHtml(nx.strict_ood_rom_acc, v1.strict_ood_rom_acc)],
      ["Unseen Dakshina Code-Mixed Sentences", nxSubs.codemix_dakshina?.count || 723, pct(v1.codemix_dakshina_acc), pct(nx.codemix_dakshina_acc), deltaHtml(nx.codemix_dakshina_acc, v1.codemix_dakshina_acc)],
      ["CodeMixBench Word/Span Macro-F1 (11,790 tokens)", resNext.span_codemix_benchmark?.lipi_next?.tokens_evaluated || 11790, pct(v1.span_token_f1_macro), pct(nx.span_token_f1_macro), deltaHtml(nx.span_token_f1_macro, v1.span_token_f1_macro)],
      ["Dedicated Short Messages (<= 4 words, Rom+En)", nxSubs.short_messages_rom?.count || 1952, pct(v1.short_messages_rom_acc), pct(nx.short_messages_rom_acc), deltaHtml(nx.short_messages_rom_acc, v1.short_messages_rom_acc)],
      ["Cleaned Bhasha Romanized + English", nxSubs.bhasha_clean_rom?.count || 12974, pct(v1.bhasha_clean_rom_acc), pct(nx.bhasha_clean_rom_acc), deltaHtml(nx.bhasha_clean_rom_acc, v1.bhasha_clean_rom_acc)],
      ["Original Overall Test (test.jsonl)", nxSubs.overall_test?.count || 25520, pct(v1.overall_test_acc), pct(nx.overall_test_acc), deltaHtml(nx.overall_test_acc, v1.overall_test_acc)],
      ["Native Scripts (Bhasha Test)", nxSubs.native_bhasha?.count || 12523, pct(v1.native_bhasha_acc), pct(nx.native_bhasha_acc), deltaHtml(nx.native_bhasha_acc, v1.native_bhasha_acc)],
      ["Native Strict OOD (Cleaned Konkani + Maithili)", nxSubs.strict_ood_native?.count || 1700, pct(nxSubs.v1_on_strict_ood_native?.accuracy), pct(nxSubs.strict_ood_native?.accuracy), deltaHtml(nxSubs.strict_ood_native?.accuracy, nxSubs.v1_on_strict_ood_native?.accuracy)],
      ["Avg CPU Inference Latency", 1000, `${v1.avg_latency_ms.toFixed(2)} ms`, `${nx.avg_latency_ms.toFixed(2)} ms`, deltaHtml(nx.avg_latency_ms, v1.avg_latency_ms, true)],
    ];

    document.getElementById("v1-vs-next-body").innerHTML = comparisonRows
      .map(
        ([name, n, a, b, d], i) => `
        <tr class="${i < 4 ? "highlight-row" : ""}">
          <td>${name}</td>
          <td>${Number(n).toLocaleString()}</td>
          <td>${a}</td>
          <td><strong>${b}</strong></td>
          <td>${d}</td>
        </tr>`
      )
      .join("");

    const compRows = [
      ["Lipi Next (v2.0.0)", "9.55 MiB (10.01 MB)", pct(nx.strict_ood_rom_acc), pct(nx.short_messages_rom_acc), pct(nx.codemix_dakshina_acc), pct(nx.native_bhasha_acc), true],
      ["Lipi v1.0.0", "5.91 MiB (6.20 MB)", pct(v1.strict_ood_rom_acc), pct(v1.short_messages_rom_acc), pct(v1.codemix_dakshina_acc), pct(v1.native_bhasha_acc), false],
      ["Custom fastText Baseline", `${comps.fastText_baseline_latn?.size_mib?.toFixed(2) || "287.09"} MiB`, pct(comps.fastText_baseline_latn?.strict_ood_rom_all?.accuracy), pct(comps.fastText_baseline_latn?.short_messages_rom?.accuracy), pct(origComp.fastText_baseline_latn?.test_codemix?.accuracy), "— (Latin only)", false],
      ["IndicLID-FTR / FTN", `${comps.IndicLID_FTR?.size_mib?.toFixed(2) || "269.35"} / ${comps.IndicLID_FTN?.size_mib?.toFixed(2) || "248.48"} MiB`, pct(comps.IndicLID_FTR?.strict_ood_rom_all?.accuracy), pct(comps.IndicLID_FTR?.short_messages_rom?.accuracy), pct(origComp.IndicLID_FTR?.test_codemix?.accuracy), pct(origComp.IndicLID_FTN?.test_native?.accuracy), false],
      ["GlotLID-v4-small", `${comps.GlotLID_v4_small?.size_mib?.toFixed(2) || "33.71"} MiB`, pct(comps.GlotLID_v4_small?.strict_ood_rom_all?.accuracy), pct(comps.GlotLID_v4_small?.short_messages_rom?.accuracy), pct(origComp.GlotLID_v4_small?.test_codemix?.accuracy), pct(origComp.GlotLID_v4_small?.test_native?.accuracy), false],
    ];

    document.getElementById("competitor-table-body").innerHTML = compRows
      .map(
        ([name, size, ood, shortAcc, cm, nat, hi]) => `
        <tr class="${hi ? "highlight-row" : ""}">
          <td>${name}</td>
          <td>${size}</td>
          <td>${ood}</td>
          <td>${shortAcc}</td>
          <td>${cm}</td>
          <td>${nat}</td>
        </tr>`
      )
      .join("");

    const lines = csvText.trim().split(/\r?\n/).slice(1);
    const byLang = {};
    for (const [code, name] of LANGUAGES) {
      byLang[code] = { code, name };
    }
    for (const line of lines) {
      const cols = line.split(",");
      if (cols.length < 7) continue;
      const [split, code, name, , , f1] = cols;
      if (!byLang[code]) byLang[code] = { code, name };
      byLang[code][split] = parseFloat(f1);
    }
    const fmtCsv = (num) => (Number.isFinite(num) ? `${(num * 100).toFixed(2)}%` : "—");
    document.getElementById("per-lang-table-body").innerHTML = LANGUAGES
      .map(([code]) => {
        const row = byLang[code];
        return `
          <tr>
            <td><code>${escapeHtml(code)}</code></td>
            <td>${escapeHtml(row.name)}</td>
            <td>${fmtCsv(row.bhasha_clean_rom)}</td>
            <td>${fmtCsv(row.native_bhasha)}</td>
            <td>${fmtCsv(row.strict_ood_rom_all)}</td>
            <td>${fmtCsv(row.short_messages_rom)}</td>
          </tr>`;
      })
      .join("");
  } catch (err) {
    console.error("Failed to load benchmarks", err);
  }
}

setupTheme();
setupCopyButtons();
setupCodeTabs();
renderLanguagesGrid();
loadBenchmarks();
initPlayground();
