/* ==========================================================================
   Behavioral Biometrics demo - front end (vanilla JS, no build step)

   1. Capture a drag stroke with Pointer Events (mouse, touch and pen).
   2. Normalise coordinates to a 1000 x 420 virtual canvas.
   3. Extract behavioural features (timing, shape, dynamics, touch).
   4. Send features to the Flask API and render the decision + telemetry.

   extractFeatures() is a pure function so it can also be unit-tested in Node.
   ========================================================================== */
(function (root) {
  "use strict";

  /* ------------------------------------------------------------------ *
   * Geometry of the guided task (virtual units)
   * ------------------------------------------------------------------ */
  var W = 1000, H = 420;
  var START = { x: 110, y: 300 };
  var END = { x: 890, y: 120 };
  var ZONE_R = 42;          // drawn radius of start / target
  var START_HIT = 64;       // forgiving radius for pressing down
  var END_HIT = 64;         // forgiving radius for releasing
  var MIN_POINTS = 8;
  var MIN_DURATION_MS = 150;
  var MIN_PATH = 300;
  var RESAMPLE_MS = 16;
  var PAUSE_SPEED = 60;     // u/s below which a frame counts as "paused"
  var PROFILE_LEN = 32;

  // S-shaped guide: cubic Bezier sampled into a polyline
  var GUIDE_CTRL = [START, { x: 350, y: 110 }, { x: 650, y: 330 }, END];
  var GUIDE = (function () {
    var pts = [], n = 200;
    for (var i = 0; i <= n; i++) {
      var t = i / n, u = 1 - t;
      var a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
      pts.push({
        x: a * GUIDE_CTRL[0].x + b * GUIDE_CTRL[1].x + c * GUIDE_CTRL[2].x + d * GUIDE_CTRL[3].x,
        y: a * GUIDE_CTRL[0].y + b * GUIDE_CTRL[1].y + c * GUIDE_CTRL[2].y + d * GUIDE_CTRL[3].y
      });
    }
    return pts;
  })();

  /* ------------------------------------------------------------------ *
   * Math helpers
   * ------------------------------------------------------------------ */
  function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }
  function mean(arr) {
    if (!arr.length) return 0;
    var s = 0; for (var i = 0; i < arr.length; i++) s += arr[i];
    return s / arr.length;
  }
  function std(arr) {
    if (arr.length < 2) return 0;
    var m = mean(arr), s = 0;
    for (var i = 0; i < arr.length; i++) s += (arr[i] - m) * (arr[i] - m);
    return Math.sqrt(s / arr.length);
  }
  function wrapAngle(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a <= -Math.PI) a += 2 * Math.PI;
    return a;
  }
  function distToSegment(p, a, b) {
    var dx = b.x - a.x, dy = b.y - a.y;
    var len2 = dx * dx + dy * dy;
    if (len2 === 0) return dist(p, a);
    var t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
  }
  function distToPolyline(p, poly) {
    var best = Infinity;
    for (var i = 0; i < poly.length - 1; i++) {
      var d = distToSegment(p, poly[i], poly[i + 1]);
      if (d < best) best = d;
    }
    return best;
  }

  /* ------------------------------------------------------------------ *
   * Feature extraction
   * raw: [{x, y, t(ms), p(pressure), r(radius px)}]  (x,y in virtual units)
   * returns {features, profile} or {error}
   * ------------------------------------------------------------------ */
  function extractFeatures(raw) {
    if (!raw || raw.length < MIN_POINTS) {
      return { error: "Too few data points (" + (raw ? raw.length : 0) + " < " + MIN_POINTS +
        "). Drag slowly and continuously from START to TARGET." };
    }

    // sort by time and drop duplicate timestamps
    var sorted = raw.slice().sort(function (a, b) { return a.t - b.t; });
    var pts = [sorted[0]];
    for (var i = 1; i < sorted.length; i++) {
      if (sorted[i].t > pts[pts.length - 1].t) pts.push(sorted[i]);
    }
    if (pts.length < MIN_POINTS) {
      return { error: "Too few distinct data points (" + pts.length + " < " + MIN_POINTS +
        "). Drag slowly and continuously from START to TARGET." };
    }

    var t0 = pts[0].t;
    var duration = pts[pts.length - 1].t - t0;
    if (!(duration >= MIN_DURATION_MS)) {
      return { error: "Stroke too fast (" + Math.round(duration) + " ms). Move at a natural pace along the guide." };
    }

    var pathLen = 0;
    for (i = 1; i < pts.length; i++) pathLen += dist(pts[i - 1], pts[i]);
    if (pathLen < MIN_PATH) {
      return { error: "Stroke too short - looks like an accidental click. Drag the whole way to the TARGET." };
    }
    var straightDist = dist(pts[0], pts[pts.length - 1]);

    // ---- resample to a fixed time step (device independent) ----
    var rs = [], k = 0, tt;
    for (tt = 0; tt < duration; tt += RESAMPLE_MS) {
      while (k < pts.length - 2 && pts[k + 1].t - t0 < tt) k++;
      var a = pts[k], b = pts[k + 1];
      var span = (b.t - a.t) || 1;
      var f = Math.max(0, Math.min(1, (t0 + tt - a.t) / span));
      rs.push({ x: a.x + f * (b.x - a.x), y: a.y + f * (b.y - a.y), T: tt });
    }
    var last = pts[pts.length - 1];
    rs.push({ x: last.x, y: last.y, T: duration });
    if (rs.length < 8) return { error: "Stroke too short in time. Use a slower, steadier drag." };

    // ---- speed (smoothed) and acceleration ----
    var vRaw = [], tMid = [];
    for (i = 0; i < rs.length - 1; i++) {
      var dtSec = (rs[i + 1].T - rs[i].T) / 1000;
      vRaw.push(dtSec > 0 ? dist(rs[i], rs[i + 1]) / dtSec : 0);
      tMid.push((rs[i].T + rs[i + 1].T) / 2);
    }
    var v = vRaw.map(function (_, idx) {
      var lo = Math.max(0, idx - 1), hi = Math.min(vRaw.length - 1, idx + 1), s = 0, c = 0;
      for (var j = lo; j <= hi; j++) { s += vRaw[j]; c++; }
      return s / c;
    });
    var acc = [];
    for (i = 0; i < v.length - 1; i++) {
      var dts = (tMid[i + 1] - tMid[i]) / 1000;
      acc.push(dts > 0 ? (v[i + 1] - v[i]) / dts : 0);
    }

    var maxV = 0, maxIdx = 0;
    for (i = 0; i < v.length; i++) if (v[i] > maxV) { maxV = v[i]; maxIdx = i; }
    var lowCount = 0;
    for (i = 0; i < v.length; i++) if (v[i] < PAUSE_SPEED) lowCount++;

    // ---- direction changes / angle jitter on a distance-subsampled path ----
    var kept = [rs[0]];
    for (i = 1; i < rs.length; i++) {
      if (dist(kept[kept.length - 1], rs[i]) >= 14) kept.push(rs[i]);
    }
    var turns = [];
    for (i = 2; i < kept.length; i++) {
      var h1 = Math.atan2(kept[i - 1].y - kept[i - 2].y, kept[i - 1].x - kept[i - 2].x);
      var h2 = Math.atan2(kept[i].y - kept[i - 1].y, kept[i].x - kept[i - 1].x);
      turns.push(wrapAngle(h2 - h1));
    }
    var flips = 0, lastSign = 0;
    for (i = 0; i < turns.length; i++) {
      if (Math.abs(turns[i]) > 0.08) {
        var sg = turns[i] > 0 ? 1 : -1;
        if (lastSign !== 0 && sg !== lastSign) flips++;
        lastSign = sg;
      }
    }

    // ---- deviation from the guide ----
    var devs = rs.map(function (p) { return distToPolyline(p, GUIDE); });

    // ---- touch properties (safe defaults for a plain mouse) ----
    var pr = pts.map(function (p) { return Number.isFinite(p.p) ? p.p : 0.5; });
    var rr = pts.map(function (p) { return Number.isFinite(p.r) ? p.r : 0.5; });
    var maxOf = function (arr) { var m = -Infinity; for (var q = 0; q < arr.length; q++) if (arr[q] > m) m = arr[q]; return m; };

    var features = {
      n_points: pts.length,
      duration_ms: duration,
      path_length: pathLen,
      straight_dist: straightDist,
      straightness: Math.min(1, straightDist / pathLen),
      guide_deviation: mean(devs),
      mean_velocity: mean(v),
      max_velocity: maxV,
      velocity_std: std(v),
      mean_acceleration: mean(acc.map(Math.abs)),
      acceleration_std: std(acc),
      pause_ratio: lowCount / v.length,
      peak_time_ratio: Math.max(0, Math.min(1, tMid[maxIdx] / duration)),
      angle_jitter: std(turns),
      direction_changes: pathLen > 0 ? (flips / pathLen) * 1000 : 0,
      pressure_mean: mean(pr),
      pressure_max: maxOf(pr),
      radius_mean: mean(rr),
      radius_max: maxOf(rr)
    };

    for (var key in features) {
      if (!Number.isFinite(features[key])) {
        return { error: "Could not compute '" + key + "' for this stroke. Please try again." };
      }
    }

    // ---- speed profile over normalised time (display only) ----
    var profile = [];
    for (i = 0; i < PROFILE_LEN; i++) {
      var target = (i / (PROFILE_LEN - 1)) * duration, val;
      if (target <= tMid[0]) val = v[0];
      else if (target >= tMid[tMid.length - 1]) val = v[v.length - 1];
      else {
        var j2 = 0;
        while (j2 < tMid.length - 2 && tMid[j2 + 1] < target) j2++;
        var fr = (target - tMid[j2]) / ((tMid[j2 + 1] - tMid[j2]) || 1);
        val = v[j2] + fr * (v[j2 + 1] - v[j2]);
      }
      profile.push(Math.max(0, val));
    }

    return { features: features, profile: profile };
  }

  var API = {
    extractFeatures: extractFeatures, GUIDE: GUIDE, START: START, END: END,
    W: W, H: H, START_HIT: START_HIT, END_HIT: END_HIT
  };

  if (typeof module !== "undefined" && module.exports) { module.exports = API; }
  if (typeof document === "undefined") return;
  root.BB = API;

  /* ====================================================================
   * Browser UI
   * ==================================================================== */
  var $ = function (id) { return document.getElementById(id); };

  var pad = $("pad"), ctx = pad.getContext("2d");
  var profileCanvas = $("profileCanvas"), pctx = profileCanvas.getContext("2d");

  var state = {
    mode: "enroll",
    status: null,
    drawing: false,
    pts: [],
    stroke: [],            // virtual-space polyline for display
    strokeColor: "#ffbf47",
    ghosts: [],            // enrolled strokes shown faintly (this session only)
    busy: false,
    lastVerify: null,
    lastProfile: null,
    toastTimer: null
  };

  var FEATURE_CARDS = [
    { key: "mean_velocity", label: "Avg speed", unit: "u/s", digits: 0 },
    { key: "max_velocity", label: "Max speed", unit: "u/s", digits: 0 },
    { key: "straightness", label: "Straightness", unit: "", digits: 3 },
    { key: "duration_ms", label: "Duration", unit: "ms", digits: 0 },
    { key: "angle_jitter", label: "Jitter", unit: "rad", digits: 3 }
  ];

  /* ---------------- canvas sizing & rendering ---------------- */
  function setupCanvas(canvas, c, cssW, cssH) {
    var dpr = Math.max(1, window.devicePixelRatio || 1);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function resizePad() {
    var r = pad.getBoundingClientRect();
    if (!r.width) return;
    var dpr = Math.max(1, window.devicePixelRatio || 1);
    pad.width = Math.round(r.width * dpr);
    pad.height = Math.round(r.height * dpr);
    ctx.setTransform(pad.width / W, 0, 0, pad.height / H, 0, 0);
    renderPad();
  }

  function pathFrom(list) {
    ctx.beginPath();
    for (var i = 0; i < list.length; i++) {
      if (i === 0) ctx.moveTo(list[i].x, list[i].y); else ctx.lineTo(list[i].x, list[i].y);
    }
  }

  function renderPad() {
    ctx.clearRect(0, 0, W, H);

    // faint grid
    ctx.strokeStyle = "rgba(120,140,190,0.08)";
    ctx.lineWidth = 1;
    for (var gx = 0; gx <= W; gx += 50) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
    for (var gy = 0; gy <= H; gy += 50) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

    // guide
    ctx.save();
    ctx.setLineDash([10, 12]);
    ctx.strokeStyle = "rgba(180,200,255,0.30)";
    ctx.lineWidth = 3;
    pathFrom(GUIDE); ctx.stroke();
    ctx.restore();

    // ghost strokes of enrolled samples
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    for (var g = 0; g < state.ghosts.length; g++) {
      ctx.strokeStyle = "rgba(77,163,255,0.16)";
      ctx.lineWidth = 4;
      pathFrom(state.ghosts[g]); ctx.stroke();
    }

    // start & target zones
    drawZone(START, "#2ecc8f", "START");
    drawZone(END, "#4da3ff", "TARGET");

    // current stroke
    if (state.stroke.length > 1) {
      ctx.save();
      ctx.shadowColor = state.strokeColor;
      ctx.shadowBlur = 14;
      ctx.strokeStyle = state.strokeColor;
      ctx.lineWidth = 6;
      pathFrom(state.stroke); ctx.stroke();
      ctx.restore();
    }
    if (state.drawing && state.stroke.length) {
      var p = state.stroke[state.stroke.length - 1];
      ctx.fillStyle = "#fff";
      ctx.beginPath(); ctx.arc(p.x, p.y, 8, 0, Math.PI * 2); ctx.fill();
    }
  }

  function drawZone(c, color, label) {
    ctx.save();
    ctx.fillStyle = color + "26";
    ctx.beginPath(); ctx.arc(c.x, c.y, ZONE_R + 14, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = color; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(c.x, c.y, ZONE_R, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(c.x, c.y, 11, 0, Math.PI * 2); ctx.fill();
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, c.x, c.y + ZONE_R + 36);
    ctx.restore();
  }

  /* ---------------- toast ---------------- */
  function toast(msg, kind, ms) {
    var el = $("padToast");
    el.textContent = msg;
    el.className = "pad-toast show " + (kind || "info");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(function () { el.className = "pad-toast " + (kind || "info"); }, ms || 2600);
  }

  /* ---------------- API ---------------- */
  function setServer(ok) {
    $("serverDot").className = "dot " + (ok ? "dot-on" : "dot-off");
    $("serverText").textContent = ok ? "server online" : "server unreachable";
  }

  function api(path, method, body) {
    var opts = { method: method || "GET", headers: {} };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    return fetch(path, opts).then(function (res) {
      setServer(true);
      return res.json().catch(function () { return null; }).then(function (data) {
        if (!res.ok || !data || data.ok === false) {
          var err = new Error((data && data.error) || ("Request failed (" + res.status + ")"));
          err.code = data && data.code;
          throw err;
        }
        return data;
      });
    }, function () {
      setServer(false);
      throw new Error("Cannot reach the server. Is app.py still running?");
    });
  }

  /* ---------------- stroke capture ---------------- */
  function toVirtual(e) {
    var r = pad.getBoundingClientRect();
    return { x: (e.clientX - r.left) * (W / r.width), y: (e.clientY - r.top) * (H / r.height) };
  }

  function pushSample(e) {
    var p = toVirtual(e);
    state.pts.push({
      x: p.x, y: p.y, t: e.timeStamp,
      p: typeof e.pressure === "number" ? e.pressure : 0.5,
      r: Math.max(e.width || 1, e.height || 1) / 2
    });
    state.stroke.push({ x: p.x, y: p.y });
  }

  function onDown(e) {
    if (!e.isPrimary) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (state.busy) return;
    var p = toVirtual(e);
    if (dist(p, START) > START_HIT) {
      toast("Start by pressing on the green START dot.", "err");
      return;
    }
    e.preventDefault();
    try { pad.setPointerCapture(e.pointerId); } catch (_) { /* not critical */ }
    state.drawing = true;
    state.pts = [];
    state.stroke = [];
    state.strokeColor = "#ffbf47";
    pushSample(e);
    renderPad();
  }

  function onMove(e) {
    if (!state.drawing || !e.isPrimary) return;
    e.preventDefault();
    var list = (typeof e.getCoalescedEvents === "function") ? e.getCoalescedEvents() : null;
    if (list && list.length) {
      for (var i = 0; i < list.length; i++) pushSample(list[i]);
    } else {
      pushSample(e);
    }
    renderPad();
  }

  function onUp(e) {
    if (!state.drawing || !e.isPrimary) return;
    e.preventDefault();
    state.drawing = false;
    pushSample(e);
    try { pad.releasePointerCapture(e.pointerId); } catch (_) { /* not critical */ }

    var end = state.pts[state.pts.length - 1];
    if (dist(end, END) > END_HIT) {
      state.strokeColor = "#ff5d6c";
      renderPad();
      toast("Release inside the blue TARGET ring. Try again.", "err");
      setBanner("error", "STROKE NOT COUNTED", "The stroke did not finish in the target zone.", null, null);
      return;
    }
    processStroke(state.pts.slice(), state.stroke.slice());
  }

  function onCancel(e) {
    if (!state.drawing) return;
    state.drawing = false;
    state.stroke = [];
    renderPad();
    toast("Stroke interrupted. Try again.", "err");
  }

  /* ---------------- submit stroke ---------------- */
  function processStroke(points, display) {
    var out = extractFeatures(points);
    if (out.error) {
      state.strokeColor = "#ff5d6c";
      renderPad();
      toast(out.error, "err", 3600);
      setBanner("error", "STROKE NOT COUNTED", out.error, null, null);
      return;
    }
    if (state.mode === "enroll") doEnroll(out, display);
    else doVerify(out, display);
  }

  function doEnroll(out, display) {
    state.busy = true;
    api("/api/enroll", "POST", { features: out.features, profile: out.profile })
      .then(function (data) {
        state.status = data;
        state.ghosts.push(display);
        state.strokeColor = "#4da3ff";
        state.lastVerify = null;
        renderPad();
        setBanner("enrolled", "SAMPLE " + data.enrolled_count + " ENROLLED", data.message, null, null);
        $("explain").textContent = "";
        var rows = rowsFromBaseline(out.features, data.baseline);
        renderTelemetry(rows, out.profile, data);
        renderStatus();
        toast(data.message, "ok");
      })
      .catch(function (err) {
        state.strokeColor = "#ff5d6c";
        renderPad();
        toast(err.message, "err", 3600);
        setBanner("error", "STROKE NOT COUNTED", err.message, null, null);
      })
      .then(function () { state.busy = false; });
  }

  function doVerify(out, display) {
    if (!state.status || !state.status.ready) {
      var need = state.status ? state.status.min_samples : 3;
      var msg = "Enroll at least " + need + " samples first (5 recommended).";
      state.strokeColor = "#ffbf47";
      renderPad();
      toast(msg, "err", 3600);
      setBanner("error", "NOT ENROLLED YET", msg, null, null);
      return;
    }
    state.busy = true;
    var thr = Number($("threshold").value);
    api("/api/verify", "POST", { features: out.features, profile: out.profile, threshold: thr })
      .then(function (data) {
        state.lastVerify = data;
        state.strokeColor = data.accepted ? "#2ecc8f" : "#ff5d6c";
        renderPad();
        renderDecision(data, thr);
        $("explain").textContent = data.explanation;
        renderTelemetry(data.features, out.profile, data);
        if (state.status) {
          state.status.history = data.history;
          state.status.profile_mean = data.profile_mean;
          state.status.profile_std = data.profile_std;
        }
        renderHistory(data.history);
      })
      .catch(function (err) {
        state.strokeColor = "#ff5d6c";
        renderPad();
        toast(err.message, "err", 3600);
        setBanner("error", "COULD NOT VERIFY", err.message, null, null);
      })
      .then(function () { state.busy = false; });
  }

  /* ---------------- banner ---------------- */
  function setBanner(kind, title, sub, score, thr) {
    var b = $("banner");
    b.className = "banner banner-" + kind;
    $("bannerTitle").textContent = title;
    $("bannerSub").textContent = sub || "";
    $("scoreNum").textContent = (score === null || score === undefined) ? "–" : score.toFixed(1);
    $("meterFill").style.width = (score === null || score === undefined) ? "0%" : Math.max(0, Math.min(100, score)) + "%";
    updateThresholdMarker(thr === null || thr === undefined ? Number($("threshold").value) : thr);
  }

  function renderDecision(data, thr) {
    var accepted = data.score >= thr;
    var title = accepted ? "ACCEPTED (Genuine User)" : "REJECTED (Impostor / Anomaly Detected)";
    var sub = "Match score " + data.score.toFixed(1) + "% " + (accepted ? "≥" : "<") +
      " threshold " + thr + "%  ·  distance " + data.distance.toFixed(2) + " σ";
    setBanner(accepted ? "accept" : "reject", title, sub, data.score, thr);
  }

  function updateThresholdMarker(thr) {
    $("meterThr").style.left = "calc(" + thr + "% - 1px)";
    $("bannerThr").textContent = thr;
  }

  /* ---------------- telemetry ---------------- */
  function fmt(v, digits) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "–";
    return v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }

  function verdictFor(z) {
    var a = Math.abs(z);
    return a <= 1.5 ? "match" : (a <= 2.5 ? "borderline" : "differs");
  }

  function rowsFromBaseline(features, baseline) {
    var specs = (state.status && state.status.feature_specs) || [];
    var rows = [];
    specs.forEach(function (s) {
      var b = baseline && baseline[s.key];
      var value = features[s.key];
      if (value === undefined) return;
      if (!b || !b.active) {
        rows.push({ key: s.key, label: s.label, unit: s.unit, digits: s.digits, group: s.group,
          active: false, value: value, mean: b ? b.mean : null, std: b ? b.std : null, z: 0, verdict: "n/a" });
        return;
      }
      var z = (value - b.mean) / b.std;
      rows.push({ key: s.key, label: s.label, unit: s.unit, digits: s.digits, group: s.group,
        active: true, value: value, mean: b.mean, std: b.std, z: z, verdict: verdictFor(z) });
    });
    return rows;
  }

  function renderTelemetry(rows, profile, data) {
    // key cards
    var byKey = {};
    rows.forEach(function (r) { byKey[r.key] = r; });
    var html = "";
    FEATURE_CARDS.forEach(function (c) {
      var r = byKey[c.key];
      if (!r) return;
      var cls = !r.active ? "" : (r.verdict === "match" ? "ok" : (r.verdict === "borderline" ? "warn" : "bad"));
      var delta = "";
      if (r.active && r.mean) {
        var pct = ((r.value - r.mean) / Math.abs(r.mean)) * 100;
        delta = (pct >= 0 ? "+" : "") + pct.toFixed(0) + "% vs baseline · " + (r.z >= 0 ? "+" : "") + r.z.toFixed(1) + "σ";
      }
      html += '<div class="key-card ' + cls + '">' +
        '<div class="k-label">' + c.label + '</div>' +
        '<div class="k-val">' + fmt(r.value, c.digits) + '<small>' + c.unit + '</small></div>' +
        '<div class="k-base">baseline ' + fmt(r.mean, c.digits) + ' ± ' + fmt(r.std, c.digits) + '</div>' +
        '<div class="k-delta">' + delta + '</div></div>';
    });
    $("keyCards").innerHTML = html;

    // detail table
    var body = "";
    rows.forEach(function (r) {
      var zc = Math.max(-4, Math.min(4, r.z));
      var width = Math.abs(zc) / 4 * 50;
      var left = zc >= 0 ? 50 : 50 - width;
      var cls = r.verdict === "match" ? "ok" : (r.verdict === "borderline" ? "warn" : "bad");
      var bar = r.active
        ? '<div class="zbar" title="z = ' + r.z.toFixed(2) + '"><i class="' + cls + '" style="left:' + left + '%;width:' + width + '%"></i></div>'
        : '<span class="muted">not provided by device</span>';
      body += '<tr class="' + (r.active ? "" : "is-na") + '">' +
        '<td>' + r.label + (r.unit ? ' <span class="muted">(' + r.unit + ')</span>' : '') + '</td>' +
        '<td class="num">' + fmt(r.value, r.digits) + '</td>' +
        '<td class="num">' + fmt(r.mean, r.digits) + '</td>' +
        '<td class="num">' + fmt(r.std, r.digits) + '</td>' +
        '<td>' + bar + (r.active ? ' <span class="muted small">' + (r.z >= 0 ? "+" : "") + r.z.toFixed(1) + 'σ</span>' : '') + '</td>' +
        '<td><span class="pill ' + (r.active ? r.verdict : "na") + '">' + (r.active ? r.verdict : "n/a") + '</span></td></tr>';
    });
    $("featTable").querySelector("tbody").innerHTML = body ||
      '<tr><td colspan="6" class="muted center">No attempt yet.</td></tr>';

    state.lastProfile = profile || null;
    drawProfile(profile, data && data.profile_mean, data && data.profile_std);
  }

  function drawProfile(cur, mean, sd) {
    var r = profileCanvas.getBoundingClientRect();
    if (!r.width) return;
    setupCanvas(profileCanvas, pctx, r.width, r.height);
    var w = r.width, h = r.height, padL = 46, padR = 12, padT = 12, padB = 26;
    var pw = w - padL - padR, ph = h - padT - padB;
    pctx.clearRect(0, 0, w, h);

    var maxV = 100;
    [cur, mean].forEach(function (a) { if (a) a.forEach(function (v) { if (v > maxV) maxV = v; }); });
    if (mean && sd) mean.forEach(function (v, i) { if (v + sd[i] > maxV) maxV = v + sd[i]; });
    maxV *= 1.1;

    var X = function (i) { return padL + (i / (PROFILE_LEN - 1)) * pw; };
    var Y = function (v) { return padT + ph - (v / maxV) * ph; };

    // axes + grid
    pctx.strokeStyle = "rgba(120,140,190,0.2)";
    pctx.fillStyle = "#94a3c4";
    pctx.font = "11px system-ui, sans-serif";
    pctx.textAlign = "right";
    for (var g = 0; g <= 4; g++) {
      var gv = (maxV / 4) * g, gy = Y(gv);
      pctx.beginPath(); pctx.moveTo(padL, gy); pctx.lineTo(w - padR, gy); pctx.stroke();
      pctx.fillText(Math.round(gv), padL - 6, gy + 4);
    }
    pctx.textAlign = "center";
    pctx.fillText("start", padL, h - 8);
    pctx.fillText("time →", padL + pw / 2, h - 8);
    pctx.fillText("end", w - padR, h - 8);

    if (!cur && !mean) {
      pctx.fillText("Perform a stroke to see its speed profile", padL + pw / 2, padT + ph / 2);
      return;
    }

    if (mean) {
      var i;
      if (sd) {
        pctx.fillStyle = "rgba(77,163,255,0.28)";
        pctx.beginPath();
        for (i = 0; i < mean.length; i++) pctx[i ? "lineTo" : "moveTo"](X(i), Y(mean[i] + sd[i]));
        for (i = mean.length - 1; i >= 0; i--) pctx.lineTo(X(i), Y(Math.max(0, mean[i] - sd[i])));
        pctx.closePath(); pctx.fill();
      }
      pctx.strokeStyle = "#4da3ff"; pctx.lineWidth = 2;
      pctx.beginPath();
      mean.forEach(function (v, j) { pctx[j ? "lineTo" : "moveTo"](X(j), Y(v)); });
      pctx.stroke();
    }
    if (cur) {
      pctx.strokeStyle = "#ffbf47"; pctx.lineWidth = 3; pctx.lineJoin = "round";
      pctx.beginPath();
      cur.forEach(function (v, j) { pctx[j ? "lineTo" : "moveTo"](X(j), Y(v)); });
      pctx.stroke();
    }
  }

  /* ---------------- status / history / counters ---------------- */
  function renderHistory(list) {
    var body = "";
    (list || []).forEach(function (h) {
      var time = new Date(h.timestamp).toLocaleTimeString();
      var score = (h.score === null || h.score === undefined) ? "–" : h.score.toFixed(1) + "%";
      var thr = (h.threshold === null || h.threshold === undefined) ? "–" : h.threshold + "%";
      var label = h.decision === "ENROLLED" ? "ENROLLED" : (h.decision === "ACCEPT" ? "ACCEPT" : "REJECT");
      body += "<tr><td>" + time + "</td><td>" + h.mode + (h.note ? ' <span class="muted">(' + h.note + ")</span>" : "") +
        '</td><td class="num">' + score + '</td><td class="num">' + thr +
        '</td><td><span class="pill ' + h.decision + '">' + label + "</span></td></tr>";
    });
    $("histTable").querySelector("tbody").innerHTML = body ||
      '<tr><td colspan="5" class="muted center">Nothing yet.</td></tr>';
  }

  function renderStatus() {
    var s = state.status;
    if (!s) return;
    $("countNow").textContent = s.enrolled_count;
    $("countTarget").textContent = s.target_samples;

    var dots = "", total = Math.max(s.target_samples, s.enrolled_count);
    for (var i = 0; i < total; i++) dots += '<i class="' + (i < s.enrolled_count ? "on" : "") + '"></i>';
    $("dots").innerHTML = dots;

    var hint = $("readyHint");
    hint.className = "hint";
    if (s.enrolled_count === 0) {
      hint.textContent = "No enrollment yet. Perform the stroke " + s.target_samples + " times (minimum " + s.min_samples + ").";
    } else if (s.enrolled_count < s.min_samples) {
      hint.textContent = (s.min_samples - s.enrolled_count) + " more sample(s) needed before verification unlocks.";
    } else if (s.enrolled_count < s.target_samples) {
      hint.textContent = "Verification unlocked. " + (s.target_samples - s.enrolled_count) + " more sample(s) recommended for a stronger baseline.";
    } else {
      hint.className = "hint good";
      hint.textContent = "Enrollment complete ✓  Switch to “2 · Verify” to test the genuine user and an impostor. (More samples can still be added.)";
    }

    var sug = $("suggestedVal");
    var btn = $("btnUseSuggested");
    if (s.loo_scores && s.loo_scores.length) {
      sug.textContent = s.suggested_threshold + "%";
      btn.disabled = false;
    } else {
      sug.textContent = "–";
      btn.disabled = true;
    }
    renderHistory(s.history);
  }

  /* ---------------- mode switching ---------------- */
  function setMode(mode) {
    state.mode = mode;
    var e = $("modeEnroll"), v = $("modeVerify");
    e.classList.toggle("active", mode === "enroll");
    v.classList.toggle("active", mode === "verify");
    v.classList.toggle("verify", mode === "verify");
    e.setAttribute("aria-selected", mode === "enroll");
    v.setAttribute("aria-selected", mode === "verify");
    $("instruction").innerHTML = mode === "enroll"
      ? 'Enrolling the <strong>genuine user</strong>: press the <strong class="c-start">green START</strong> dot, drag along the faint guide, release inside the <strong class="c-end">blue TARGET</strong> ring. Repeat naturally.'
      : 'Verification: any person now performs the <em>same</em> drag. The system decides if the movement style matches the enrolled user.';
    state.stroke = [];
    renderPad();
  }

  /* ---------------- init ---------------- */
  function loadStatus() {
    return api("/api/status").then(function (data) {
      state.status = data;
      if (!state.thresholdInit) {
        $("threshold").value = data.default_threshold;
        $("thresholdVal").textContent = data.default_threshold;
        updateThresholdMarker(data.default_threshold);
        state.thresholdInit = true;
      }
      renderStatus();
    }).catch(function (err) {
      toast(err.message, "err", 4000);
    });
  }

  function onThreshold() {
    var thr = Number($("threshold").value);
    $("thresholdVal").textContent = thr;
    updateThresholdMarker(thr);
    if (state.lastVerify) {
      renderDecision(state.lastVerify, thr);
      $("explain").textContent = "Re-evaluated at a " + thr + "% threshold (score unchanged: " +
        state.lastVerify.score.toFixed(1) + "%).";
    }
  }

  function setThreshold(v) {
    $("threshold").value = v;
    onThreshold();
  }

  function doReset() {
    api("/api/reset", "POST", {}).then(function (data) {
      state.status = data;
      state.ghosts = [];
      state.stroke = [];
      state.lastVerify = null;
      renderPad();
      setBanner("idle", "AWAITING ATTEMPT", "Enrollment cleared. Enroll the genuine user again.", null, null);
      $("explain").textContent = "";
      $("keyCards").innerHTML = "";
      $("featTable").querySelector("tbody").innerHTML = '<tr><td colspan="6" class="muted center">No attempt yet.</td></tr>';
      drawProfile(null, null, null);
      renderStatus();
      setMode("enroll");
      toast("Enrollment cleared.", "info");
    }).catch(function (err) { toast(err.message, "err", 4000); });
  }

  function init() {
    pad.addEventListener("pointerdown", onDown);
    pad.addEventListener("pointermove", onMove);
    pad.addEventListener("pointerup", onUp);
    pad.addEventListener("pointercancel", onCancel);
    pad.addEventListener("contextmenu", function (e) { e.preventDefault(); });

    $("modeEnroll").addEventListener("click", function () { setMode("enroll"); });
    $("modeVerify").addEventListener("click", function () { setMode("verify"); });
    $("btnReset").addEventListener("click", doReset);
    $("threshold").addEventListener("input", onThreshold);
    $("btnDefaultThr").addEventListener("click", function () {
      setThreshold(state.status ? state.status.default_threshold : 60);
    });
    $("btnUseSuggested").addEventListener("click", function () {
      if (state.status && state.status.loo_scores && state.status.loo_scores.length) {
        setThreshold(state.status.suggested_threshold);
      }
    });

    var redraw = function () { resizePad(); drawProfile(state.lastProfile, state.status && state.status.profile_mean, state.status && state.status.profile_std); };
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(redraw).observe(pad);
      new ResizeObserver(function () {
        drawProfile(state.lastProfile, state.status && state.status.profile_mean, state.status && state.status.profile_std);
      }).observe(profileCanvas);
    } else {
      window.addEventListener("resize", redraw);
    }

    setMode("enroll");
    resizePad();
    drawProfile(null, null, null);
    setBanner("idle", "AWAITING ATTEMPT", "Enroll the genuine user, then verify.", null, 60);
    loadStatus().then(function () {
      var s = state.status;
      if (s && s.profile_mean) state.lastProfile = null;
      drawProfile(null, s && s.profile_mean, s && s.profile_std);
      setBanner("idle", "AWAITING ATTEMPT",
        s && s.enrolled_count ? "Enrollment restored from server (" + s.enrolled_count + " samples)." : "Enroll the genuine user, then verify.",
        null, null);
    });
  }

  init();
})(typeof window !== "undefined" ? window : globalThis);
