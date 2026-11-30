/* ucalib GUI front end: plain JavaScript, talks to the local Flask server (see server.py). */
const $ = (id) => document.getElementById(id);
let files = [];          // image paths known to the server
let pollTimer = null;
let summary = null;
let selected = 0;

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tabs button").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $("tab-" + b.dataset.tab).classList.add("active");
  });
});
$("family").addEventListener("change", () => $("circle-row").classList.toggle("hidden", $("family").value !== "KB"));

// ---------------------------------------------------------------- mode: image folder / live camera
let mode = "folder";
let camTimer = null;
document.querySelectorAll("#mode button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
function setMode(m) {
  mode = m;
  document.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("active", x.dataset.mode === m));
  $("folder-block").classList.toggle("hidden", m !== "folder");
  $("live-block").classList.toggle("hidden", m !== "live");
  $("tab-btn-live").classList.toggle("hidden", m !== "live");
  if (m === "live") { document.querySelector(".tabs button[data-tab=live]").click(); if (!camTimer) camTimer = setInterval(camPoll, 700); }
  else { if (camTimer) { clearInterval(camTimer); camTimer = null; } document.querySelector(".tabs button[data-tab=summary]").click(); }
}
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || "request failed");
  return j;
}
$("cam-start").addEventListener("click", async () => {
  try {
    const st = await post("/api/camera/start", { source: $("cam-source").value, nx: +$("nx").value, ny: +$("ny").value,
      width: $("cam-w").value, height: $("cam-h").value, save_dir: $("cam-dir").value });
    $("stream").src = "/api/camera/stream?t=" + Date.now();
    $("cam-stop").disabled = false;
    $("cap-dir").textContent = "saved in " + st.save_dir;
  } catch (e) { alert(e.message); }
});
$("cam-stop").addEventListener("click", async () => {
  await post("/api/camera/stop");
  $("stream").removeAttribute("src");
  $("cam-stop").disabled = true;
  $("cam-status").textContent = "off";
});
$("capture").addEventListener("click", async () => {
  try {
    const r = await post("/api/camera/capture", { require_detection: true });
    $("live-info").textContent = r.ok ? `captured ${r.name} (${r.n_corners} corners)` : `not captured: ${r.note}`;
    if (r.ok) $("cap-count").textContent = r.n;
  } catch (e) { $("live-info").textContent = e.message; }
});
$("auto").addEventListener("change", () => post("/api/camera/auto", { enabled: $("auto").checked }).catch((e) => alert(e.message)));
$("guide-select").addEventListener("change", async () => {
  const v = $("guide-select").value;
  try {
    const r = await post("/api/camera/guide", { index: v === "" ? null : +v });
    $("guide-text").textContent = r.guide ? "Target: " + r.guide : "No guide shown.";
  } catch (e) { $("guide-text").textContent = e.message; }
});
let lastCapCount = -1;
async function camPoll() {
  const st = await (await fetch("/api/camera/state")).json();
  if (!st.running) { $("cam-status").textContent = "off"; return; }
  $("cam-status").textContent = `${st.fps} fps${st.frame_size ? ", " + st.frame_size.join("×") : ""}${st.error ? ", " + st.error : ""}`;
  $("cap-count").textContent = st.n_captured;
  if (st.n_captured !== lastCapCount) {
    lastCapCount = st.n_captured;
    $("cap-thumbs").innerHTML = st.captured.map((c, i) => `<img src="/api/camera/thumb/${i}" title="${c.name}">`).join("");
    if (st.captured.length) $("file-count").textContent = `${st.captured.length} captured`;
  }
  if (st.guide) {
    const a = st.align_rms === null ? "board not detected" : (st.aligned ? "aligned" : `${st.align_rms.toFixed(0)} px from the target`);
    $("guide-text").textContent = `Target: ${st.guide} — ${a}`;
  }
}
function fillGuideOptions(recs) {
  const sel = $("guide-select");
  sel.innerHTML = `<option value="">— none —</option>` + recs.map((r, i) => `<option value="${i}">${i + 1}. ${r.text} (EME ratio ${f(r.eme_ratio, 3)})</option>`).join("");
  if (recs.length && mode === "live") { sel.value = "0"; sel.dispatchEvent(new Event("change")); }
}

// ---------------------------------------------------------------- images
async function scan() {
  const r = await fetch("/api/list_images", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pattern: $("pattern").value }) });
  const j = await r.json();
  files = j.files;
  $("file-count").textContent = files.length ? `${files.length} image(s)` : "no images found";
}
$("scan").addEventListener("click", scan);
$("pattern").addEventListener("change", scan);
$("upload").addEventListener("change", async (ev) => {
  const fd = new FormData();
  for (const f of ev.target.files) fd.append("files", f);
  $("file-count").textContent = "uploading…";
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  const j = await r.json();
  files = j.files;
  $("pattern").value = j.folder;
  $("file-count").textContent = `${files.length} uploaded image(s)`;
});

// ---------------------------------------------------------------- run
$("run").addEventListener("click", async () => {
  if (mode === "folder" && !files.length) await scan();
  const cfg = {
    mode, files: mode === "folder" ? files : [], pattern: $("pattern").value, nx: +$("nx").value, ny: +$("ny").value, square_mm: +$("square").value,
    family: $("family").value, circle: $("family").value === "KB" ? $("circle").value.trim() : "",
    model_selection: $("model_selection").value, corner_cov: $("corner_cov").value, use_board: $("use_board").checked,
    recommend: 5,
  };
  const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cfg) });
  const j = await r.json();
  if (!r.ok) { alert(j.error || "Could not start."); return; }
  $("run").disabled = true;
  summary = null;
  $("summary").classList.add("hidden");
  $("summary-empty").classList.remove("hidden");
  setChip("running", "Running");
  pollTimer = setInterval(poll, 600);
  document.querySelector(".tabs button[data-tab=summary]").click();
  poll();
});

function setChip(cls, text) { const c = $("status-chip"); c.className = "chip " + cls; c.textContent = text; }

async function poll() {
  const st = await (await fetch("/api/status")).json();
  $("bar").style.width = Math.round(100 * st.progress) + "%";
  $("message").textContent = st.message + (st.elapsed ? `  (${st.elapsed.toFixed(0)} s)` : "");
  const log = $("log");
  log.textContent = (st.log || []).join("\n");
  log.scrollTop = log.scrollHeight;
  if (st.status === "done") {
    clearInterval(pollTimer);
    $("run").disabled = false;
    setChip("done", "Done");
    await loadResult(st.images || []);
  } else if (st.status === "error") {
    clearInterval(pollTimer);
    $("run").disabled = false;
    setChip("error", "Failed");
    $("message").textContent = st.error || "Failed";
  }
}

// ---------------------------------------------------------------- results
const f = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (+v).toFixed(d);
const g = (v, d = 4) => (v === null || v === undefined) ? "–" : (+v).toPrecision(d);

async function loadResult(images) {
  summary = await (await fetch("/api/result")).json();
  $("summary-empty").classList.add("hidden");
  $("summary").classList.remove("hidden");
  const s = summary;
  $("metrics").innerHTML = [
    ["Model", s.model, `${s.n_images} images, ${s.image_size[0]}×${s.image_size[1]} px`],
    ["Reprojection RMS", f(s.reproj_rms_px) + " px", "SB corners, detected once"],
    ["Expected mapping error", f(s.eme_px) + " px", `max ${f(s.max_ere_px)} px (1σ over the image)`],
    ["Corner scale", f(s.s_c, 3), "σ_c: common scale of the corner covariance, from the residuals"],
    ["Bend prior width", f(s.s_b_mm, 3) + " mm", s.bend.length ? `bowl sag ${f(s.bowl_sag_mm, 3)} mm` : "bend model off"],
  ].map(([k, v, sub]) => `<div class="metric"><div class="k">${k}</div><div class="v${String(v).length > 12 ? " long" : ""}">${v}</div><div class="s">${sub}</div></div>`).join("");

  $("params").innerHTML = `<tr><th>Parameter</th><th>Value</th><th>Std (1σ)</th></tr>` +
    s.params.map((p) => `<tr><td>${p.name}</td><td>${g(p.value, 7)}</td><td>${g(p.sd, 3)}</td></tr>`).join("");

  $("bend-block").classList.toggle("hidden", !s.bend.length);
  $("bend").innerHTML = `<tr><th>Mode</th><th>Coefficient [RMS mm]</th><th>Std</th><th>VIF</th></tr>` +
    s.bend.map((b) => `<tr><td>${b.name}</td><td>${b.value >= 0 ? "+" : ""}${f(b.value)}</td><td>${f(b.sd)}</td><td>${f(b.vif, 1)}</td></tr>`).join("");
  $("warnings").innerHTML = s.warnings.map((w) => `<div class="warn">${w}</div>`).join("");
  $("hierarchy").textContent = JSON.stringify(s.hierarchy, null, 1);
  $("perimage").innerHTML = `<tr><th>Image</th><th>Corners</th><th>RMS [px]</th><th>Tilt [deg]</th><th>Distance [m]</th></tr>` +
    s.per_image.map((p) => `<tr><td>${p.name}</td><td>${p.n}</td><td>${f(p.rms, 3)}</td><td>${f(p.tilt_deg, 1)}</td><td>${f(p.dist_m, 2)}</td></tr>`).join("");

  // images tab
  const th = $("thumbs");
  th.innerHTML = "";
  s.per_image.forEach((p, i) => {
    const img = document.createElement("img");
    img.src = `/api/thumb/${i}`;
    img.title = p.name;
    img.addEventListener("click", () => showImage(i));
    th.appendChild(img);
    const t = document.createElement("div");
    t.className = "tname";
    t.textContent = p.name;
    th.appendChild(t);
  });
  showImage(0);
  for (const name of ["board", "mapping_unc", "hist", "residuals", "coverage"]) $("fig-" + name).src = `/api/figure/${name}?t=${Date.now()}`;
  fillGuideOptions(s.recommendations || []);
  const ex = s.opencv;
  $("opencv").textContent = `${ex.api}\nK = ${JSON.stringify(ex.K.map((r) => r.map((v) => +v.toFixed(5))))}\nD (${ex.D_names.join(", ")}) = ${JSON.stringify(ex.D.map((v) => +v.toPrecision(8)))}` +
    (ex.note ? `\n${ex.note}` : "");
}

function showImage(i) {
  selected = i;
  document.querySelectorAll("#thumbs img").forEach((im, k) => im.classList.toggle("sel", k === i));
  refreshBig();
  const p = summary.per_image[i];
  $("img-info").textContent = `${p.name}: ${p.n} corners, reprojection RMS ${f(p.rms, 3)} px, tilt ${f(p.tilt_deg, 1)}°, distance ${f(p.dist_m, 2)} m. ` +
    "Red dot: SB corner (detected once). Orange ellipse: corner covariance scaled by σ_c, magnified. Green arrow: reprojection residual, magnified.";
}
function refreshBig() {
  if (!summary) return;
  $("big").src = `/api/image/${selected}?ellipse=${$("ell").value}&resid=${$("res").value}&t=${Date.now()}`;
}
$("ell").addEventListener("input", () => { $("ell-v").textContent = $("ell").value + "×"; });
$("res").addEventListener("input", () => { $("res-v").textContent = $("res").value + "×"; });
$("ell").addEventListener("change", refreshBig);
$("res").addEventListener("change", refreshBig);

// resume if a job is already running/done (page reload)
poll().then(() => { if ($("status-chip").textContent === "Idle") return; });
fetch("/api/status").then((r) => r.json()).then((st) => {
  if (st.status === "running") { $("run").disabled = true; setChip("running", "Running"); pollTimer = setInterval(poll, 600); }
});
