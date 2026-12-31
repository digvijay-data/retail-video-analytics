const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); };
const image = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });
let shop, page = "day";

document.querySelectorAll("nav button").forEach((b) => b.onclick = () => {
  page = b.dataset.page;
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll("main > section").forEach((s) => s.hidden = s.id !== page);
  if (page === "floor") openFloor();
  if (page === "shelf" && !shelf.img) openSample(0);
  if (page === "setup") openSetup();
});

/* ---------- the day ---------- */
const KIND = { queue_long: "Long queue", unattended: "Nobody serving", shelf_empty: "Empty shelf", camera_off: "Camera offline" };
const clock = (ts) => new Date(ts * 1000).toLocaleTimeString("en-GB", { timeZone: shop.timezone, hour: "2-digit", minute: "2-digit" });
const length = (s) => s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`;

async function openDay(day) {
  const d = await get(`/api/day/${day}`);
  $("csv").href = `/api/day/${day}/export.csv`;
  const queues = Object.entries(d.zones).filter(([, z]) => z.kind === "queue");
  const [key, q] = queues[0] || [];
  const hasDoor = shop.cameras.some((c) => c.doors.length);
  const k = [];
  if (hasDoor) k.push(["Came in", d.in], ["Went out", d.out]);
  if (q) k.push(["At the counter, average", q.mean.toFixed(1)], ["At the counter, most", q.peak], ["Waiting with nobody serving", `${q.unattended_minutes} min`]);
  $("kpis").innerHTML = k.map(([a, b]) => `<div><span>${a}</span><b>${b}</b></div>`).join("");
  bars($("doorChart"), d.timeline.map((s) => ({ label: s.time, values: [s.in, s.out], tip: `${s.time}\nIn ${s.in}, out ${s.out}` })));
  $("queueNote").textContent = "average, with the most seen at once above";
  bars($("queueChart"), d.timeline.map((s) => { const v = s.queues[key] || { mean: 0, peak: 0 }; return { label: s.time, values: [v.mean], mark: v.peak, tip: `${s.time}\nAverage ${v.mean}, most ${v.peak}` }; }));
  $("alerts").innerHTML = d.alerts.length ? `<table><tr><th>Start</th><th>Lasted</th><th>Type</th><th>What</th></tr>${d.alerts.map((a) => `<tr><td>${clock(a.started)}</td><td>${a.ended ? length(a.ended - a.started) : "still open"}</td><td>${KIND[a.kind] || esc(a.kind)}</td><td>${esc(a.message)}</td></tr>`).join("")}</table>` : `<p class="empty">No alerts on this day.</p>`;
  $("table").innerHTML = `<table><tr><th>From</th><th>In</th><th>Out</th>${q ? "<th>Counter, average</th><th>Counter, most</th>" : ""}</tr>${d.timeline.map((s) => { const v = s.queues[key]; return `<tr><td>${s.time}</td><td>${s.in}</td><td>${s.out}</td>${q ? `<td>${v ? v.mean : ""}</td><td>${v ? v.peak : ""}</td>` : ""}</tr>`; }).join("")}</table>`;
}

function bars(el, rows) {
  if (!rows.length) { el.innerHTML = `<p class="empty">Nothing recorded yet.</p>`; return; }
  const W = Math.max(280, el.clientWidth || 560), H = 230, L = 30, B = 26, T = 18, top = Math.max(1, ...rows.flatMap((r) => [...r.values, r.mark || 0]));
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((s) => top / s <= 5) || Math.ceil(top / 5);
  const max = Math.ceil(top / step) * step, y = (v) => H - B - v / max * (H - B - T), slot = (W - L) / rows.length;
  const n = rows[0].values.length, w = Math.min(24, (slot - 8) / n - 2), every = Math.ceil(rows.length / Math.floor((W - L) / 56));
  let s = "";
  for (let v = 0; v <= max; v += step) s += `<line class="grid" x1="${L}" x2="${W}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  rows.forEach((r, i) => {
    const c = L + slot * (i + .5), x0 = c - (n * (w + 2) - 2) / 2;
    r.values.forEach((v, j) => {
      const h = y(0) - y(v), x = x0 + j * (w + 2), q = Math.min(4, h, w / 2);
      if (h > 0) s += `<path fill="var(--s${j + 1})" d="M${x} ${y(0)}v${-(h - q)}q0 ${-q} ${q} ${-q}h${w - 2 * q}q${q} 0 ${q} ${q}v${h - q}z"/>`;
    });
    if (r.mark) s += `<line x1="${c - w / 2}" x2="${c + w / 2}" y1="${y(r.mark)}" y2="${y(r.mark)}" stroke="var(--ink)" stroke-width="2"/>`;
    if (i % every === 0) s += `<text x="${c}" y="${H - 8}" text-anchor="middle">${r.label}</text>`;
    s += `<rect data-i="${i}" x="${L + slot * i}" y="0" width="${slot}" height="${H}" fill="transparent"/>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bar chart, numbers in the table below">${s}</svg>`;
  el.onpointermove = (e) => { const r = rows[e.target.dataset?.i]; $("tip").hidden = !r; if (r) { $("tip").textContent = r.tip; $("tip").style.left = Math.min(e.clientX + 14, innerWidth - 170) + "px"; $("tip").style.top = e.clientY + 14 + "px"; } };
  el.onpointerleave = () => $("tip").hidden = true;
}

/* ---------- shop floor ---------- */
let replay, playing = false, liveTimer;
function shapes(g, cam, W, H, over = () => {}) {
  g.lineWidth = Math.max(2, W / 500); g.font = `600 ${W / 64}px system-ui`;
  const tags = [], tag = (...a) => tags.push(a), write = (t, x, y, c) => { const w = g.measureText(t).width + 12; x = Math.min(Math.max(x, 0), W - w); g.fillStyle = c; g.fillRect(x, y - W / 50, w, W / 48); g.fillStyle = "#fff"; g.fillText(t, x + 6, y - W / 200); };
  for (const z of cam.zones) {
    const c = z.kind === "staff" ? "#6a4ce2" : "#0b7a5e";
    g.beginPath(); z.polygon.forEach(([x, y]) => g.lineTo(x * W, y * H)); g.closePath(); g.fillStyle = c + "33"; g.fill(); g.strokeStyle = c; g.stroke();
    const p = z.polygon.reduce((a, b) => b[1] < a[1] ? b : a); tag(z.name, p[0] * W, p[1] * H, c);
  }
  for (const d of cam.doors) { const [a, b] = d.line; g.beginPath(); g.moveTo(a[0] * W, a[1] * H); g.lineTo(b[0] * W, b[1] * H); g.strokeStyle = "#c92a2b"; g.stroke(); tag(d.name, a[0] * W, a[1] * H - 8, "#c92a2b"); }
  for (const s of cam.shelves) { g.beginPath(); s.corners.forEach(([x, y]) => g.lineTo(x * W, y * H)); g.closePath(); g.strokeStyle = "#b86e00"; g.stroke(); tag(s.name, s.corners[0][0] * W, s.corners[0][1] * H, "#b86e00"); }
  over(); tags.forEach((t) => write(...t));
}
async function openFloor() {
  if (!shop.demo) {
    $("replay").hidden = true; $("live").hidden = false;
    $("floorBar").innerHTML = `<label>Camera <select id="cam">${shop.cameras.map((c) => `<option>${esc(c.name)}</option>`).join("")}</select></label><span id="liveText"></span>`;
    const tick = async () => {
      if (page !== "floor") return clearInterval(liveTimer);
      const n = $("cam").value, l = (await get("/api/live"))[n] || {};
      $("live").src = `/api/camera/${encodeURIComponent(n)}/preview.jpg?${Date.now()}`;
      $("liveText").textContent = `${l.status || "off"}${Object.entries(l.zones || {}).map(([k, z]) => `, ${k}: ${z.count}`).join("")}`;
    };
    clearInterval(liveTimer); liveTimer = setInterval(tick, 1000); tick();
    $("floorNote").textContent = "People are turned into blocks before the picture leaves the camera process.";
    return;
  }
  if (!replay) {
    replay = await get("/demo/replay.json"); replay.bg = await image("/demo/floor.jpg"); replay.i = 0;
    $("floorBar").innerHTML = `<button id="play">Pause</button><input id="seek" type="range" min="0" max="${replay.frames.length - 1}" value="0" aria-label="Time" style="flex:1;min-width:160px"><b id="floorText"></b>`;
    $("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "Pause" : "Play"; };
    $("seek").oninput = () => { replay.i = +$("seek").value; drawFloor(); };
    $("floorNote").textContent = "Real positions from the test footage, drawn on a picture of the empty room. A real shop stores only the counts, not even these positions.";
    playing = true;
    setInterval(() => { if (playing && page === "floor") { replay.i = (replay.i + 1) % replay.frames.length; $("seek").value = replay.i; drawFloor(); } }, 1000 / replay.fps);
  }
  drawFloor();
}
function drawFloor() {
  const c = $("replay"), W = c.width = replay.bg.width, H = c.height = replay.bg.height, g = c.getContext("2d"), f = replay.frames[replay.i];
  g.drawImage(replay.bg, 0, 0);
  shapes(g, shop.cameras[0], W, H, () => { for (const [x1, y1, x2, y2, where] of f.people) {
    const x = x1 / 1000 * W, y = y1 / 1000 * H, w = (x2 - x1) / 1000 * W, h = (y2 - y1) / 1000 * H, r = w * .22;
    g.fillStyle = ["#191b1acc", "#0b7a5ee6", "#6a4ce2e6"][where];
    g.beginPath(); g.arc(x + w / 2, y + r * 1.1, r, 0, 7); g.fill();
    g.beginPath(); g.roundRect(x + w * .14, y + r * 2.3, w * .72, Math.max(h - r * 2.3, 4), w * .22); g.fill();
  } });
  $("floorText").textContent = `${f.time}   Queue ${f.queue}   In ${f.in}   Out ${f.out}`;
}

/* ---------- shelf check ---------- */
const shelf = { img: null, blob: null, pts: [], cells: null, drag: -1 };
let samples = [], shelfRun = 0;
async function openSample(i) { const s = samples[i]; if (!s) return; $("rows").value = s.rows; $("cols").value = s.cols; const b = await (await fetch(`/demo/${s.file}`)).blob(); await setShelf(b, s.corners); }
async function setShelf(blob, pts) { shelf.blob = blob; shelf.img = await image(URL.createObjectURL(blob)); shelf.pts = pts || [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]; checkShelf(); }
async function checkShelf() {
  if (!shelf.blob) return;
  const run = ++shelfRun; shelf.cells = null; drawShelf();
  const f = new FormData(); f.append("photo", shelf.blob, "photo.jpg"); f.append("corners", JSON.stringify(shelf.pts)); f.append("rows", $("rows").value); f.append("cols", $("cols").value);
  const r = await fetch("/api/shelf-check", { method: "POST", body: f }), d = await r.json(); if (run !== shelfRun) return;
  if (!r.ok) { $("shelfResult").innerHTML = `<p class="bad">${esc(typeof d.detail === "string" ? d.detail : "Check rows and columns.")}</p>`; return; }
  shelf.cells = d.cells; drawShelf();
  $("shelfResult").innerHTML = `<b class="big">${Math.round(d.empty_share * 100)}%</b>of the shelf looks empty<p class="note">${d.cells.filter((c) => c.empty > .5).length} of ${d.cells.length} cells. Red cells with a cross are empty. Move the pointer over a cell for its score.</p>`;
}
function drawShelf() {
  const c = $("shelfCanvas"), im = shelf.img, W = c.width = Math.min(1200, im.width), H = c.height = Math.round(W * im.height / im.width), g = c.getContext("2d");
  g.drawImage(im, 0, 0, W, H);
  for (const q of shelf.cells || []) { const e = q.empty > .5; g.beginPath(); q.polygon.forEach(([x, y]) => g.lineTo(x * W, y * H)); g.closePath(); g.fillStyle = e ? "#c92a2b55" : "#0000"; g.fill(); g.lineWidth = e ? 3 : 1.5; g.strokeStyle = e ? "#ff4d4e" : "#ffffffcc"; g.stroke(); if (e) { const [a, b, d, f] = q.polygon, m = (p, r) => [(p[0] * .6 + r[0] * .4) * W, (p[1] * .6 + r[1] * .4) * H]; g.beginPath(); g.moveTo(...m(a, d)); g.lineTo(...m(d, a)); g.moveTo(...m(b, f)); g.lineTo(...m(f, b)); g.strokeStyle = "#fff"; g.stroke(); } }
  for (const [x, y] of shelf.pts) { g.beginPath(); g.arc(x * W, y * H, 11, 0, 7); g.fillStyle = "#fff"; g.fill(); g.lineWidth = 4; g.strokeStyle = "#257de0"; g.stroke(); }
}
const at = (c, e) => { const r = c.getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; };
const within = ([x, y], p) => { let s = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) s = !s; return s; };
const sc = $("shelfCanvas");
sc.onpointerdown = (e) => { if (!shelf.img) return; const p = at(sc, e); shelf.drag = shelf.pts.findIndex((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < .04); if (shelf.drag >= 0) sc.setPointerCapture(e.pointerId); };
sc.onpointermove = (e) => { if (!shelf.img) return; const p = at(sc, e); if (shelf.drag >= 0) { shelf.pts[shelf.drag] = p; shelf.cells = null; drawShelf(); return; } const q = (shelf.cells || []).find((c) => within(p, c.polygon)); $("tip").hidden = !q; if (q) { $("tip").textContent = `Empty: ${Math.round(q.empty * 100)}%`; $("tip").style.left = e.clientX + 14 + "px"; $("tip").style.top = e.clientY + 14 + "px"; } };
sc.onpointerup = () => { if (shelf.drag >= 0) { shelf.drag = -1; checkShelf(); } };
sc.onpointerleave = () => $("tip").hidden = true;
$("photo").onchange = (e) => e.target.files[0] && setShelf(e.target.files[0]);
$("rows").onchange = $("cols").onchange = checkShelf;

/* ---------- set up ---------- */
const setup = { img: null, items: [], pts: [] };
const NEED = { door: 3, shelf: 4 }, NAMES = { door: "Main door", queue: "Counter", staff: "Staff side", area: "Area", shelf: "Shelf 1" };
const f3 = (p) => `[${p.map((v) => +v.toFixed(3)).join(", ")}]`;
function asCamera() { const o = { doors: [], zones: [], shelves: [] }; for (const i of setup.items) { if (i.kind === "door") o.doors.push({ name: i.name, line: i.pts.slice(0, 2) }); else if (i.kind === "shelf") o.shelves.push({ name: i.name, corners: i.pts }); else o.zones.push({ name: i.name, kind: i.kind, polygon: i.pts }); } return o; }
async function openSetup() { if (shop.demo && !setup.img) setup.img = await image("/demo/floor.jpg"); drawSetup(); }
function drawSetup() {
  const c = $("setupCanvas"), g = c.getContext("2d"), W = c.width = setup.img ? Math.min(1280, setup.img.width) : 960, H = c.height = setup.img ? Math.round(W * setup.img.height / setup.img.width) : 540;
  if (setup.img) g.drawImage(setup.img, 0, 0, W, H); else { g.fillStyle = css("--soft"); g.font = "20px system-ui"; g.textAlign = "center"; g.fillText("Load a still to begin", W / 2, H / 2); g.textAlign = "start"; }
  shapes(g, asCamera(), W, H);
  g.strokeStyle = g.fillStyle = "#257de0"; g.beginPath(); setup.pts.forEach(([x, y]) => g.lineTo(x * W, y * H)); g.stroke(); setup.pts.forEach(([x, y]) => { g.beginPath(); g.arc(x * W, y * H, 6, 0, 7); g.fill(); });
  const by = (t) => setup.items.filter((i) => t.includes(i.kind)), q = (s) => JSON.stringify(s); let y = "";
  if (by(["door"]).length) y += "doors:\n" + by(["door"]).map((i) => `  - name: ${q(i.name)}\n    line: [${i.pts.slice(0, 2).map(f3).join(", ")}]\n    inside: ${f3(i.pts[2])}\n`).join("");
  if (by(["queue", "staff", "area"]).length) y += "zones:\n" + by(["queue", "staff", "area"]).map((i) => `  - name: ${q(i.name)}\n    kind: ${i.kind}\n    polygon: [${i.pts.map(f3).join(", ")}]\n`).join("");
  if (by(["shelf"]).length) y += "shelves:\n" + by(["shelf"]).map((i) => `  - name: ${q(i.name)}\n    corners: [${i.pts.map(f3).join(", ")}]\n    rows: 4\n    cols: 8\n`).join("");
  $("yaml").textContent = y || "Shapes you draw appear here.";
}
function finish() { const k = $("kind").value; if (setup.pts.length < (NEED[k] || 3)) return; setup.items.push({ kind: k, name: $("itemName").value || NAMES[k], pts: setup.pts }); setup.pts = []; drawSetup(); }
$("still").onchange = async (e) => { if (e.target.files[0]) { setup.img = await image(URL.createObjectURL(e.target.files[0])); drawSetup(); } };
$("setupCanvas").onclick = (e) => { if (!setup.img) return; setup.pts.push(at($("setupCanvas"), e)); if (setup.pts.length === NEED[$("kind").value]) finish(); else drawSetup(); };
$("kind").onchange = () => { $("itemName").value = NAMES[$("kind").value]; setup.pts = []; drawSetup(); };
$("done").onclick = finish; $("undo").onclick = () => { if (setup.pts.length) setup.pts.pop(); else setup.items.pop(); drawSetup(); };
$("copy").onclick = async () => { await navigator.clipboard.writeText($("yaml").textContent); $("copy").textContent = "Copied"; setTimeout(() => $("copy").textContent = "Copy", 1500); };

/* ---------- start ---------- */
(async () => {
  shop = await get("/api/shop"); $("shop").textContent = shop.name;
  $("sub").textContent = shop.demo ? "Demo: real CCTV from a public research dataset, analysed by this software" : `${shop.cameras.length} camera${shop.cameras.length > 1 ? "s" : ""}`;
  $("pick").innerHTML = shop.days.map((d) => `<option value="${d}">${new Date(d + "T12:00").toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric" })}</option>`).join("");
  $("pick").onchange = () => openDay($("pick").value);
  if (shop.demo) { samples = await get("/demo/samples.json"); $("samples").innerHTML = samples.map((s, i) => `<button data-s="${i}">${esc(s.name)}</button>`).join(" "); $("samples").onclick = (e) => e.target.dataset.s && openSample(+e.target.dataset.s); }
  if (shop.days.length) { const first = shop.demo ? shop.days.at(-1) : shop.days[0]; $("pick").value = first; openDay(first); if (!shop.demo) setInterval(() => page === "day" && openDay($("pick").value), 30000); }
  else $("kpis").innerHTML = "<div>Nothing recorded yet. Numbers appear about a minute after a camera starts.</div>";
})().catch((e) => { document.querySelector("main").innerHTML = `<p class="bad">The dashboard could not load: ${esc(e.message)}</p>`; });
