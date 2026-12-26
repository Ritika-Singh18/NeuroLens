"use strict";
mountNav("analyze");

const BAND_COL = { high: "#1b7f4b", moderate: "#b26a00", low: "#b3261e" };
const NS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}, ...kids) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  kids.forEach((k) => n.append(k));
  return n;
}
const LOGO_SVG = () => el("img", { src: "/logo.svg", alt: "", width: 40, height: 40 });

const section = (label, ...kids) => el("section", { class: "p-sec fx" }, el("h3", { class: "p-lab" }, label), ...kids);
const kv = (pairs) => el("div", { class: "kv" }, pairs.map(([k, v]) => el("div", {}, el("small", {}, k), el("b", {}, v))));

function buildPaper(r) {
  const found = r.found, col = found ? BAND_COL[r.band] || "#0e7c86" : "#5b6b78";
  const paper = el("article", { class: "paper", id: "paper" });
  paper.style.setProperty("--c", col);

  /* letterhead */
  paper.append(
    el("header", { class: "p-head" },
      el("div", { class: "p-brand" }, LOGO_SVG(), el("div", {}, el("b", {}, "NeuroLens"), el("small", {}, "AI-assisted brain MRI analysis"))),
      el("div", { class: "p-title" }, el("h1", {}, "Brain MRI Tumor Analysis Report"), el("span", {}, `Report no. ${r.report_no}`))),
    el("div", { class: "ribbon" }, "Research prototype · AI-generated · not a diagnosis · requires clinician review"));

  /* study details */
  const study = [["Patient code", r.patient_id], ["Report no.", r.report_no], ["Analysis date", when(r.created_at)],
    ["Examination", "Brain MRI, single 2-D slice"], ["Source file", r.filename || "n/a"], ["Processed size", `${r.img_size || 256} × ${r.img_size || 256} px`]];
  const s1 = section("Study details", kv(study));
  if (r.note) s1.append(el("p", { class: "note" }, el("b", {}, "Operator note: "), r.note));
  paper.append(s1);

  /* impression */
  const head = found
    ? [el("small", {}, "Impression"), el("h2", {}, "Tumor region detected: ", el("em", {}, cap(r.type_name))),
       el("p", {}, `Predicted tumor type with ${pct(r.confidence)} model confidence `, el("span", { class: "bandpill" }, `${r.band}`),
          `. Located in the ${r.location}. Estimated size ${r.area_px} px (${r.area_pct.toFixed(1)}% of the image).`)]
    : [el("small", {}, "Impression"), el("h2", {}, "No tumor region ", el("em", {}, "found")),
       el("p", {}, "The segmentation model found no tumor on this slice. This does not rule out a tumor: a small or unusual lesion may be missed.")];
  const impr = el("div", { class: "impr" }, el("div", {}, head));
  if (found) {
    const off = 289 * (1 - r.confidence);
    const g = el("div", { class: "gauge", role: "img", "aria-label": `Confidence ${pct(r.confidence)}` });
    g.style.setProperty("--off", off.toFixed(1));
    g.append(svg("svg", { viewBox: "0 0 108 108" }, svg("circle", { class: "bg", cx: 54, cy: 54, r: 46 }), svg("circle", { class: "fg", cx: 54, cy: 54, r: 46 })),
      el("div", {}, el("strong", { id: "gauge-n" }, "0%"), el("span", {}, "confidence")));
    impr.append(g);
  } else impr.style.gridTemplateColumns = "1fr";
  paper.append(el("section", { class: "p-sec fx" }, el("h3", { class: "p-lab" }, "Impression"), impr));

  /* imaging */
  paper.append(section("Imaging", buildViewer(r)));

  /* probabilities */
  if (found) {
    const rows = Object.entries(r.probs).sort((a, b) => b[1] - a[1]).map(([name, p]) => {
      const i = el("i"); i.style.setProperty("--w", (p * 100).toFixed(1) + "%");
      return el("div", { class: "pr" + (name === r.type_name ? " top" : "") }, el("span", {}, cap(name)), el("div", { class: "tr" }, i), el("span", { class: "v" }, `${(p * 100).toFixed(1)}%`));
    });
    const sec = section("Classification probabilities", el("div", { class: "probs" }, rows),
      el("p", { class: "note" }, "The three probabilities add up to 100%. A high top probability means the model is sure between these three types only; it cannot recognise other tumor types."));
    if (r.band === "low") sec.append(el("p", { class: "note" }, el("b", {}, "Low confidence. "), "Treat this predicted type with extra caution."));
    paper.append(sec);
  }

  /* reference comparison (only for dataset .mat files) */
  if (r.truth) {
    const t = r.truth, match = t.type && found ? (t.type === r.type_name ? "Yes" : "No") : "n/a";
    const box = (k, v) => el("div", {}, el("small", {}, k), el("strong", {}, v));
    paper.append(section("Reference comparison (research data only)",
      el("div", { class: "ref" }, box("Overlap with expert outline (Dice)", t.dice.toFixed(3)), box("Expert tumor type", cap(t.type || "n/a")), box("Type matches expert", match)),
      el("p", { class: "note" }, `Shown only because this file came from the research dataset with expert annotations (expert tumor area ${t.area_px} px). Real patient files do not carry this.`)));
  }

  /* generated text */
  const lines = r.report.split("\n");
  const pre = el("pre", { class: "rtext" }, el("span", { class: "h" }, lines[0] + "\n"), lines.slice(1).join("\n"));
  paper.append(section("Report text", pre, el("p", { class: "note" }, "Generated from a fixed template that only inserts the model outputs above. It does not write free text.")));

  /* method, limits, sign-off */
  paper.append(section("Method and limitations",
    el("p", { class: "note", style: "margin:0 0 14px;color:#33424f" }, "The slice is resized and intensity-normalised; a U-Net outlines the tumor and the largest connected region is kept; a square crop around it goes to a ResNet18 classifier (meningioma, glioma, pituitary tumor)."),
    el("div", { class: "limits" }, el("b", {}, "Limitations. "), "Research prototype trained on a public dataset of 2-D slices from a limited set of patients. It handles three tumor types only, analyses one slice at a time, and has not been clinically validated. Output can be wrong, especially for unusual lesions or scans from other scanners. It must not be used for diagnosis or treatment decisions."),
    el("div", { class: "sig" }, el("div", {}, "Reviewed by (name, designation)"), el("div", {}, "Signature"), el("div", {}, "Date"))));

  paper.append(el("footer", { class: "p-foot" }, el("span", {}, `NeuroLens · ${r.report_no} · patient ${r.patient_id}`), el("span", {}, "Machine-generated. Must be reviewed by a qualified clinician.")));
  return paper;
}

function buildViewer(r) {
  const wrap = el("div", { class: "view" });
  const left = el("div", {});
  const frame = el("div", { class: "frame" });
  const tabsEl = el("div", { class: "vtabs", role: "tablist" });
  const cap_ = el("p", { class: "cap" });
  const modes = r.found ? [["compare", "Compare"], ["outline", "Outline"], ["original", "Original"], ["crop", "Classifier crop"]] : [["original", "Original"]];
  const CAPS = {
    compare: "Drag across the image: outline on the left, original on the right.",
    outline: "Yellow line: tumor outline found by the U-Net. Blue box: area passed to the classifier.",
    original: "The slice as the model saw it (resized to 256×256, brightness rescaled).",
    crop: "The 128×128 crop (enlarged) that ResNet18 used to decide the tumor type.",
  };
  function show(mode) {
    $$("button", tabsEl).forEach((b) => b.setAttribute("aria-selected", String(b.dataset.m === mode)));
    cap_.textContent = CAPS[mode];
    frame.replaceChildren();
    const im = (src, cls = "", alt = "") => el("img", { src, class: cls, alt, draggable: "false" });
    if (mode === "compare") {
      const range = el("input", { type: "range", min: 0, max: 100, value: 55, "aria-label": "Slide to compare the outline with the original slice" });
      const set = (v) => frame.style.setProperty("--pos", v + "%");
      range.addEventListener("input", () => set(range.value));
      frame.append(im(r.images.original, "", "Original slice"), im(r.images.overlay, "top", "Slice with tumor outline"),
        el("div", { class: "handle" }), el("span", { class: "lbl l" }, "Outline"), el("span", { class: "lbl r" }, "Original"), range);
      set(100);
      requestAnimationFrame(() => requestAnimationFrame(() => { frame.style.transition = "none"; let v = 100; const t0 = performance.now();
        (function a(n) { const p = Math.min(1, (n - t0) / 900); v = 100 - 45 * (1 - Math.pow(1 - p, 3)); set(v); range.value = v; if (p < 1) requestAnimationFrame(a); })(t0); }));
    } else frame.append(im(r.images[{ outline: "overlay" }[mode] || mode], "", { outline: "Slice with tumor outline", original: "Original slice", crop: "Classifier crop" }[mode]));
  }
  modes.forEach(([m, label]) => tabsEl.append(el("button", { type: "button", role: "tab", "data-m": m, onclick: () => show(m) }, label)));
  left.append(tabsEl, frame, cap_);
  wrap.append(left);

  const side = el("div", { class: "side-col" });
  if (r.found) {
    const [row, col] = r.grid;
    const cells = Array.from({ length: 9 }, (_, i) => el("i", { class: i === row * 3 + col ? "on" : "" }));
    const dot = el("u"); dot.style.left = (r.cx / r.img_size * 100) + "%"; dot.style.top = (r.cy / r.img_size * 100) + "%";
    side.append(el("div", {},
      el("h3", { class: "p-lab" }, "Location"),
      el("div", { class: "locmap" }, el("div", { class: "grid3", role: "img", "aria-label": `Tumor in the ${r.location}` }, ...cells, dot),
        el("p", {}, el("b", {}, cap(r.location.replace(" of the image", ""))), "Position of the tumor centre on a 3×3 grid of the slice."))),
      el("div", {}, el("h3", { class: "p-lab" }, "Measurements"),
        el("div", { class: "meas" },
          ...[["Estimated area", `${r.area_px} px`], ["Share of image", `${r.area_pct.toFixed(1)}%`], ["Centroid (x, y)", `${Math.round(r.cx)}, ${Math.round(r.cy)} px`], ["Physical size", "not available"]]
            .map(([k, v]) => el("div", {}, el("span", {}, k), el("b", {}, v))))));
  } else side.append(el("div", {}, el("h3", { class: "p-lab" }, "Measurements"), el("p", { class: "note", style: "margin:0" }, "Nothing to measure: no tumor region was found.")));
  wrap.append(side);
  show(modes[0][0]);
  return wrap;
}

function animateReveal(paper, r) {
  const items = $$(".fx", paper);
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.08 });
  items.forEach((i, n) => { i.style.transitionDelay = `${Math.min(n, 3) * 90}ms`; io.observe(i); });
  requestAnimationFrame(() => paper.classList.add("go"));
  const g = $("#gauge-n");
  if (g) { const t0 = performance.now() + 300; (function f(n) { const p = Math.max(0, Math.min(1, (n - t0) / 1300)); g.textContent = Math.round(r.confidence * 100 * (1 - Math.pow(1 - p, 3))) + "%"; if (p < 1) requestAnimationFrame(f); })(performance.now()); }
}

(async function main() {
  const id = Number(new URLSearchParams(location.search).get("id"));
  const err = $("#error");
  if (!id) { $("#loading").hidden = true; err.hidden = false; err.textContent = "No report selected. Open a report from the Patients page or run a new analysis."; return; }
  try {
    const r = await api(`/api/records/${id}`);
    document.title = `Report ${r.report_no} - NeuroLens`;
    const paper = buildPaper(r);
    $("#paper").replaceWith(paper);
    $("#loading").hidden = true; $("#actions").hidden = false;
    $("#a-patient").href = `/history?patient=${encodeURIComponent(r.patient_id)}`;
    const pdf = $("#a-pdf"); pdf.href = `/api/records/${r.id}/report.pdf`;
    pdf.addEventListener("click", () => { $("#a-pdf-t").textContent = "Preparing PDF…"; setTimeout(() => ($("#a-pdf-t").textContent = "Download PDF"), 2200); });
    $("#a-print").addEventListener("click", () => window.print());
    $("#a-copy").addEventListener("click", async (e) => {
      const txt = `NeuroLens report ${r.report_no}\nPatient code: ${r.patient_id}\nDate: ${when(r.created_at)}\n\n${r.report}`;
      try { await navigator.clipboard.writeText(txt); e.target.textContent = "Copied"; } catch (_) { e.target.textContent = "Copy not allowed here"; }
      setTimeout(() => (e.target.textContent = "Copy summary"), 1800);
    });
    animateReveal(paper, r);
  } catch (e) {
    $("#loading").hidden = true; err.hidden = false; err.textContent = e.message;
  }
})();
