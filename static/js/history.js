"use strict";
mountNav("history");
const S = { records: [], selected: [], pid: null };

async function loadPatients(prefer) {
  try {
    const list = await api("/api/patients");
    const sel = $("#pid");
    sel.replaceChildren(...list.map((p) => el("option", { value: p.patient_id }, `${p.patient_id} (${p.n} scan${p.n === 1 ? "" : "s"})`)));
    S.pid = prefer && list.some((p) => p.patient_id === prefer) ? prefer : list.some((p) => p.patient_id === S.pid) ? S.pid : list[0]?.patient_id || null;
    if (S.pid) sel.value = S.pid;
    sel.hidden = !list.length;
    await loadRecords();
  } catch (e) { $("#banner-err").hidden = false; $("#banner-err").textContent = e.message; }
}

async function loadRecords() {
  S.selected = [];
  $("#del").disabled = !S.pid;
  $("#add").href = S.pid ? `/analyze?patient=${encodeURIComponent(S.pid)}` : "/analyze";
  if (!S.pid) { $("#tl").replaceChildren(); $("#empty").hidden = false; $("#count").textContent = ""; sync(); return; }
  S.records = await api(`/api/patients/${encodeURIComponent(S.pid)}/records`);
  $("#empty").hidden = S.records.length > 0;
  $("#count").textContent = (S.records.length === 1 ? "1 analysis" : `${S.records.length} analyses`);
  $("#tl").replaceChildren(...S.records.map(card));
  sync();
}

function sync() { $("#compare").disabled = S.selected.length !== 2; $$(".rec").forEach((c) => c.classList.toggle("sel", S.selected.includes(Number(c.dataset.id)))); }

function card(r, i) {
  const cb = el("input", { type: "checkbox", class: "chk", "aria-label": `Select scan from ${when(r.created_at)} for comparison` });
  cb.addEventListener("change", () => {
    if (cb.checked) S.selected.push(r.id); else S.selected = S.selected.filter((x) => x !== r.id);
    if (S.selected.length > 2) { const drop = S.selected.shift(); $$(".rec").find((c) => Number(c.dataset.id) === drop).querySelector("input").checked = false; }
    sync();
  });
  const title = el("h3", {}, r.found ? cap(r.type_name) : "No tumor found");
  if (r.found) title.append(el("span", { class: "pill " + r.band }, `${pct(r.confidence)} · ${r.band}`));
  const prev = S.records[i + 1];                                    // records are newest first
  let delta = "";
  if (r.found && prev?.found) { const d = r.area_px - prev.area_px; delta = ` · ${d >= 0 ? "+" : ""}${d} px since previous`; }
  const meta = r.found ? `${r.area_px} px (${r.area_pct.toFixed(1)}% of image)${delta}` : "Segmentation model found no tumor region";
  const body = el("div", {}, title, el("div", { class: "m" }, `${r.report_no} · ${when(r.created_at)}`), el("div", { class: "m" }, meta));
  if (r.note) body.append(el("div", { class: "n" }, `“${r.note}”`));
  const del = el("button", { class: "mini del", type: "button", onclick: async () => {
    if (!confirm("Delete this analysis permanently?")) return;
    await api(`/api/records/${r.id}`, { method: "DELETE" }); await loadPatients(S.pid);
  } }, "Delete");
  const acts = el("div", { class: "acts" }, el("a", { class: "mini", href: `/report?id=${r.id}` }, "Open report"), el("a", { class: "mini", href: `/api/records/${r.id}/report.pdf`, download: "" }, "PDF"), del);
  const c = el("div", { class: "rec", "data-id": r.id }, cb, el("a", { href: `/report?id=${r.id}` }, el("img", { src: r.images.overlay, alt: "Scan thumbnail with tumor outline", loading: "lazy" })), body, acts);
  return c;
}

$("#pid").addEventListener("change", (e) => { S.pid = e.target.value; loadRecords(); });
$("#del").addEventListener("click", async () => {
  if (!S.pid || !confirm(`Delete ALL analyses for ${S.pid}? This cannot be undone.`)) return;
  await api(`/api/patients/${encodeURIComponent(S.pid)}`, { method: "DELETE" }); S.pid = null; await loadPatients();
});

$("#compare").addEventListener("click", () => {
  const [a, b] = S.records.filter((r) => S.selected.includes(r.id)).sort((p, q) => p.created_at.localeCompare(q.created_at) || p.id - q.id);
  const col = (r, label) => el("div", {}, el("h3", {}, `${label}: ${when(r.created_at)}`), el("img", { src: r.images.overlay, alt: `${label} scan with outline` }),
    el("p", { class: "muted" }, r.found ? `${cap(r.type_name)} (${pct(r.confidence)})` : "No tumor found"));
  const row = (k, v) => el("tr", {}, el("th", {}, k), el("td", {}, v));
  const rows = [];
  if (a.found && b.found) {
    const d = b.area_px - a.area_px, dp = a.area_px ? (d / a.area_px) * 100 : 0, days = (new Date(b.created_at) - new Date(a.created_at)) / 864e5;
    rows.push(row("Tumor type", a.type_name === b.type_name ? `Same (${a.type_name})` : `Changed: ${a.type_name} → ${b.type_name}`),
      row("Confidence", `${pct(a.confidence)} → ${pct(b.confidence)}`),
      row("Estimated size", `${a.area_px} px → ${b.area_px} px (${d >= 0 ? "+" : ""}${d} px, ${dp >= 0 ? "+" : ""}${dp.toFixed(1)}%)`),
      row("Time between scans", days < 1 ? "less than a day" : `${days.toFixed(1)} days`));
  } else rows.push(row("Result", "At least one scan has no detected tumor, so sizes cannot be compared."));
  $("#cmp").replaceChildren(el("div", { class: "cmp" }, col(a, "Earlier"), col(b, "Later")), el("table", { class: "t" }, ...rows),
    el("p", { class: "muted" }, "Differences can also come from different scan settings or slice position. Compare the same slice level only, and always have a clinician review."));
  $("#dlg").showModal();
});
$("#dlg-close").addEventListener("click", () => $("#dlg").close());

loadPatients(new URLSearchParams(location.search).get("patient"));
