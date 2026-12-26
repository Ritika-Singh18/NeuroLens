"use strict";
/* NeuroLens cover animation: a rotating 3-D point-cloud brain. A scan plane sweeps through it; the tumor cluster lights up when the plane passes.
   Move the mouse to push the dots, drag to rotate. Pure canvas, no libraries. */
(function () {
  const cv = document.getElementById("cover");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const tag = document.getElementById("tag");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- build the point cloud ---- */
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const P = []; // x,y,z,kind(0 brain,1 cerebellum/stem,2 tumor), phase
  function gyri(x, y, z) {
    return 0.055 * Math.sin(9 * x + 3 * z) * Math.cos(7 * y - 2 * x) + 0.04 * Math.sin(13 * z + 5 * y) + 0.03 * Math.cos(17 * x - 6 * y + 4 * z);
  }
  // Brain surface drawn as wavy contour lines (like gyri) plus a faint random fill, so it reads as a brain and not as a ball.
  function surf(u, v) {
    let x = Math.sin(v) * Math.cos(u), y = Math.cos(v), z = Math.sin(v) * Math.sin(u);
    const g = 1 + gyri(x, y, z);
    let X = 1.22 * x * g, Y = 0.84 * y * g, Z = 0.88 * z * g;
    if (Y < -0.2) Y = -0.2 + (Y + 0.2) * 0.45;
    if (Y > 0.35) Z *= 1 - 0.22 * Math.exp(-Math.pow(Z / 0.1, 2));
    return [X, Y, Z];
  }
  const LINES = 46;
  for (let k = 0; k < LINES; k++) {
    const v0 = 0.12 * Math.PI + (k / (LINES - 1)) * 0.82 * Math.PI, ph = rnd() * 6.28, fr = 5 + Math.floor(rnd() * 5), am = 0.07 + rnd() * 0.06;
    for (let j = 0; j < 150; j++) {
      const u = (j / 150) * Math.PI * 2;
      const q = surf(u, v0 + am * Math.sin(fr * u + ph));
      P.push([q[0], q[1], q[2], 0, rnd() * 6.28]);
    }
  }
  for (let i = 0; i < 1400; i++) {
    const q = surf(rnd() * 6.28, Math.acos(2 * rnd() - 1));
    P.push([q[0], q[1], q[2], 0, rnd() * 6.28]);
  }
  for (let i = 0; i < 380; i++) {                          // cerebellum (back, below)
    const u = rnd() * 6.28, v = Math.acos(2 * rnd() - 1);
    P.push([-0.7 + 0.42 * Math.sin(v) * Math.cos(u), -0.62 + 0.24 * Math.cos(v) + 0.03 * Math.sin(40 * Math.cos(v)), 0.46 * Math.sin(v) * Math.sin(u) * 0.9, 1, rnd() * 6.28]);
  }
  for (let i = 0; i < 90; i++) {                           // brain stem
    const t = rnd();
    P.push([-0.18 + 0.1 * Math.cos(rnd() * 6.28) * 0.4 - t * 0.12, -0.5 - t * 0.5, 0.09 * Math.sin(rnd() * 6.28), 1, rnd() * 6.28]);
  }
  const TUMOR = [0.42, 0.22, 0.34];
  for (let i = 0; i < 170; i++) {                          // tumor cluster
    const u = rnd() * 6.28, v = Math.acos(2 * rnd() - 1), r = 0.17 * Math.cbrt(rnd());
    P.push([TUMOR[0] + r * Math.sin(v) * Math.cos(u), TUMOR[1] + r * Math.cos(v), TUMOR[2] + r * Math.sin(v) * Math.sin(u), 2, rnd() * 6.28]);
  }
  const N = P.length, sx = new Float32Array(N), sy = new Float32Array(N), sz = new Float32Array(N);

  /* ---- state ---- */
  let W = 0, H = 0, DPR = 1, yaw = 0.5, pitch = -0.12, vyaw = 0, drag = false, lx = 0, ly = 0;
  const mouse = { x: -9999, y: -9999, nx: 0, ny: 0 };
  let t0 = performance.now(), running = true;

  function resize() {
    DPR = Math.min(2, window.devicePixelRatio || 1);
    const r = cv.getBoundingClientRect();
    W = r.width; H = r.height;
    cv.width = W * DPR; cv.height = H * DPR;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }
  addEventListener("resize", resize);
  resize();

  const pt = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  cv.addEventListener("pointermove", (e) => {
    [mouse.x, mouse.y] = pt(e);
    mouse.nx = mouse.x / W - 0.5; mouse.ny = mouse.y / H - 0.5;
    if (drag) { vyaw = (e.clientX - lx) * 0.006; yaw += vyaw; pitch = Math.max(-0.7, Math.min(0.7, pitch + (e.clientY - ly) * 0.004)); lx = e.clientX; ly = e.clientY; }
  });
  cv.addEventListener("pointerleave", () => { mouse.x = mouse.y = -9999; drag = false; cv.classList.remove("drag"); });
  cv.addEventListener("pointerdown", (e) => { drag = true; lx = e.clientX; ly = e.clientY; cv.classList.add("drag"); cv.setPointerCapture(e.pointerId); });
  addEventListener("pointerup", () => { drag = false; cv.classList.remove("drag"); });
  document.addEventListener("visibilitychange", () => { running = !document.hidden; if (running) requestAnimationFrame(frame); });

  /* ---- render ---- */
  function frame(now) {
    if (!running) return;
    const t = (now - t0) / 1000;
    if (!drag) { yaw += 0.0035 + vyaw; vyaw *= 0.94; }
    const cy = Math.cos(yaw), sy_ = Math.sin(yaw), cp = Math.cos(pitch + mouse.ny * 0.25), sp = Math.sin(pitch + mouse.ny * 0.25);
    const mobile = W < 900;
    const scale = Math.min(W * (mobile ? 0.36 : 0.27), H * 0.4);
    const cx = mobile ? W * 0.5 : W * 0.66, cyy = mobile ? H * 0.62 : H * 0.5;
    const scanPos = Math.sin(t * 0.7) * 1.15;               // scan plane position along the (rotating) brain's x axis

    ctx.clearRect(0, 0, W, H);
    ctx.globalCompositeOperation = "lighter";
    let tx = 0, ty = 0, tn = 0, tumorLit = 0;
    for (let i = 0; i < N; i++) {
      const p = P[i];
      // rotate around y (yaw), then x (pitch)
      let x = p[0] * cy - p[2] * sy_, z = p[0] * sy_ + p[2] * cy, y = p[1];
      const y2 = y * cp - z * sp, z2 = y * sp + z * cp;
      const persp = 3.2 / (3.2 - z2 * 0.5);
      let X = cx + (x + mouse.nx * 0.08) * scale * persp, Y = cyy - y2 * scale * persp;
      // mouse repulsion
      const dx = X - mouse.x, dy = Y - mouse.y, d2 = dx * dx + dy * dy;
      if (d2 < 9000) { const f = (1 - d2 / 9000) * 26, d = Math.sqrt(d2) || 1; X += (dx / d) * f; Y += (dy / d) * f; }
      sx[i] = X; sy[i] = Y; sz[i] = z2;
      const depth = (z2 + 1.3) / 2.6;                         // 0 far .. 1 near
      const near = scanPos - p[0]; const band = Math.exp(-near * near * 38); // glow when scan plane crosses the dot (in brain space)
      let r, g, b, a, s;
      if (p[3] === 2) {
        const pulse = 0.65 + 0.35 * Math.sin(t * 3 + p[4]);
        tumorLit = Math.max(tumorLit, band);
        r = 255; g = 110 + 100 * band; b = 50; a = (0.5 + 0.5 * band) * pulse * (0.45 + 0.55 * depth); s = 1.5 + 1.4 * depth + band * 1.2;
        tx += X; ty += Y; tn++;
      } else {
        const base = p[3] === 1 ? 0.7 : 0.8;
        r = 60 + 140 * band; g = 150 + 90 * band; b = 235 + 20 * band;
        a = (base * (0.22 + 0.78 * depth) + band * 0.9) * (0.85 + 0.15 * Math.sin(t * 1.3 + p[4]));
        s = 1.1 + 1.6 * depth + band * 1.4;
      }
      ctx.fillStyle = `rgba(${r | 0},${g | 0},${b | 0},${Math.min(1, a).toFixed(3)})`;
      ctx.fillRect(X - s / 2, Y - s / 2, s, s);
    }
    ctx.globalCompositeOperation = "source-over";
    // tumor halo + tag
    if (tn) {
      tx /= tn; ty /= tn;
      const g = ctx.createRadialGradient(tx, ty, 0, tx, ty, 70);
      g.addColorStop(0, `rgba(255,122,61,${0.16 + 0.3 * tumorLit})`); g.addColorStop(1, "rgba(255,122,61,0)");
      ctx.fillStyle = g; ctx.fillRect(tx - 70, ty - 70, 140, 140);
      if (tag) {
        const hostW = cv.parentElement.getBoundingClientRect().width;
        tag.style.transform = `translate(${Math.min(hostW - 190, tx + 26)}px, ${Math.max(90, ty - 70)}px)`;
        tag.classList.toggle("on", tumorLit > 0.35);
      }
      ctx.strokeStyle = `rgba(255,214,10,${0.15 + 0.55 * tumorLit})`; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(tx, ty, 34 + 4 * Math.sin(t * 3), 0, 6.283); ctx.stroke();
    }
    if (reduce) return;
    requestAnimationFrame(frame);
  }
  if (reduce) { yaw = 0.7; frame(performance.now() + 2200); } else requestAnimationFrame(frame);
})();
