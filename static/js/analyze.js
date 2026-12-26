"use strict";
mountNav("analyze");

const form = $("#form"), fileIn = $("#file"), drop = $("#drop"), msg = $("#msg"), go = $("#go");
const vp = $("#viewport"), vpImg = $("#vp-img"), pipeItems = $$("#pipe li");

(async function init() {
  const h = await health();
  $("#banner-demo").hidden = !h.demo;
  if (h.status !== "ok") {
    $("#banner-err").hidden = false;
    $("#banner-err").textContent = h.status === "down" ? h.error : "The models could not be loaded, so analysis is unavailable. " + (h.error || "");
    go.disabled = true;
  }
  try {
    const list = await api("/api/patients");
    $("#pid-list").replaceChildren(...list.map((p) => el("option", { value: p.patient_id })));
  } catch (_) {}
  const q = new URLSearchParams(location.search).get("patient");   // coming from the Patients page
  if (q) $("#pid").value = q;
})();

/* ---- file choice, preview and drag & drop ---- */
function chosen() {
  const f = fileIn.files[0];
  drop.classList.toggle("has", !!f);
  $("#drop-text").textContent = f ? f.name : "Drop a file or click to choose";
  $("#drop-sub").textContent = f ? `${(f.size / 1024).toFixed(0)} KB · click to change` : "PNG, JPG, NumPy (.npy) or dataset (.mat) · up to 25 MB";
  if (f && /\.(png|jpe?g)$/i.test(f.name)) {
    if (vpImg.src.startsWith("blob:")) URL.revokeObjectURL(vpImg.src);
    vpImg.src = URL.createObjectURL(f); vpImg.hidden = false; $("#vp-empty").hidden = true;
  } else {
    vpImg.hidden = true; $("#vp-empty").hidden = false;
    $("#vp-empty").textContent = f ? "Preview is not available for this file type. The slice will be shown in the report." : "Your slice will appear here";
  }
}
fileIn.addEventListener("change", chosen);
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) { fileIn.files = e.dataTransfer.files; chosen(); } });

/* ---- run: the four stages light up in order while the server works, then we open the report page ---- */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function stage(i, state) { pipeItems[i].className = state; pipeItems[i].querySelector("i").textContent = state === "done" ? "✓" : ""; }

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  msg.className = "form-msg"; msg.textContent = "";
  go.disabled = true;
  pipeItems.forEach((_, i) => stage(i, ""));
  vp.style.setProperty("--h", vp.clientHeight + "px");
  vp.classList.add("scan");

  let stepIdx = 0, finished = false;
  stage(0, "run");
  const ticker = setInterval(() => {                 // visual progress only; the real result arrives with the response
    if (finished || stepIdx >= 2) return;            // hold on "Crop and classify" until the server answers
    stage(stepIdx, "done"); stepIdx++; stage(stepIdx, "run");
  }, 900);

  try {
    const [rec] = await Promise.all([api("/api/analyze", { method: "POST", body: new FormData(form) }), sleep(1800)]);
    finished = true; clearInterval(ticker);
    for (let i = stepIdx; i < 4; i++) { stage(i, "done"); await sleep(220); }
    msg.textContent = "Done. Opening your report…";
    await sleep(350);
    location.href = `/report?id=${rec.id}`;
  } catch (err) {
    finished = true; clearInterval(ticker);
    vp.classList.remove("scan");
    pipeItems.forEach((_, i) => stage(i, ""));
    msg.className = "form-msg err"; msg.textContent = err.message;
    go.disabled = false;
  }
});
