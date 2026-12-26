"use strict";
/* NeuroLens - shared helpers: DOM builder, API wrapper, nav bar, reveal-on-scroll */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

/* Text goes through text nodes only, so user-provided strings (patient code, file name, note) can never inject HTML. */
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return n;
}

async function api(path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch (e) { throw new Error("Cannot reach the server. Is it running?"); }
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : Array.isArray(j.detail) ? j.detail.map((d) => d.msg).join("; ") : JSON.stringify(j.detail);
    } catch (_) {}
    throw new Error(msg);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}

const pct = (x) => `${Math.round(x * 100)}%`;
const when = (s) => new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

const LOGO = `<img src="/logo.svg" alt="" width="34" height="34">`;

function mountNav(active) {
  const host = $("#nav");
  if (!host) return;
  host.className = "nav";
  host.innerHTML = `<div class="wrap nav-in">
    <a class="logo" href="/" aria-label="NeuroLens home">${LOGO}<span>Neuro<b>Lens</b></span></a>
    <nav class="links" aria-label="Main">
      <a href="/#how"${active === "how" ? ' aria-current="page"' : ""}>How it works</a>
      <a href="/analyze"${active === "analyze" ? ' aria-current="page"' : ""}>Analyze</a>
      <a href="/history"${active === "history" ? ' aria-current="page"' : ""}>Patients</a>
    </nav>
    <a class="btn primary" href="/analyze">New scan</a></div>`;
  const on = () => host.classList.toggle("solid", window.scrollY > 24);
  on();
  addEventListener("scroll", on, { passive: true });
}

function reveal() {
  const items = $$(".reveal");
  if (!("IntersectionObserver" in window)) return items.forEach((i) => i.classList.add("in"));
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.12 });
  items.forEach((i, n) => { i.style.transitionDelay = `${(n % 4) * 70}ms`; io.observe(i); });
}

async function health() {
  try { return await api("/api/health"); } catch (e) { return { status: "down", error: e.message }; }
}
