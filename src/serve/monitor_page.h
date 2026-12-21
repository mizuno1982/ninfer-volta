#pragma once

// The built-in web monitor served at /monitor. One static document, inline CSS and JS, no
// external assets: every figure it shows is parsed client-side from GET /metrics on the same
// server, which is the page's only data source. The visual language (dark/light tokens, metric
// cards with sparklines, state badges, the KV gauge, draggable cards) follows the llm-monitor
// dashboard this fork's operator runs, with the chat, backend selection and log scraping left
// out: the engine serves its own metrics, so the page reads nothing else.

#include <string_view>

namespace ninfer::serve {

inline constexpr std::string_view kMonitorPageHtml = R"NINFER_MON(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ninfer · Monitor</title>
<style>
:root {
  --bg: #0f1115; --bg2: #161a21; --card: #1a1f28; --card2: #212734;
  --text: #e6e9ef; --muted: #8b94a3; --line: #2a3140;
  --accent: #4f8cff; --accent2: #6bd4a0; --warn: #e0b34a; --err: #e06c60;
  --queued: #6ba8e0;
  --mono: ui-monospace, "SF Mono", "Cascadia Code", Consolas, "Liberation Mono", monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --card-shadow: 0 1px 2px rgba(0, 0, 0, .3), 0 6px 20px rgba(0, 0, 0, .28);
}
[data-theme="light"] {
  --bg: #f2f4f8; --bg2: #e8ebf1; --card: #ffffff; --card2: #f4f6fa;
  --text: #1c2230; --muted: #5c6675; --line: #d6dbe4;
  --accent: #2f6fd8; --accent2: #1d9e6f; --warn: #b08420; --err: #c04a3e;
  --card-shadow: 0 1px 2px rgba(20, 30, 50, .06), 0 6px 20px rgba(20, 30, 50, .10);
}
* { box-sizing: border-box; }
/* The page shows and hides elements with the hidden attribute. The user agent's `[hidden]`
   rule is weaker than the display rules this sheet sets on the same elements, so the hidden
   ones would stay on screen; this rule keeps the attribute authoritative. */
[hidden] { display: none !important; }
html, body { height: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.55 var(--sans);
  -webkit-font-smoothing: antialiased;
  display: flex; flex-direction: column;
}
.muted { color: var(--muted); } .small { font-size: 12px; }
.hdr { display: flex; align-items: center; gap: 10px; padding: 10px 16px; border-bottom: 1px solid var(--line); background: var(--bg2); }
.hdr__brand { font-weight: 700; letter-spacing: .3px; margin-right: 8px; }
.hdr__spacer { flex: 1; }
.btn { border: 1px solid var(--line); background: var(--card2); color: var(--text); border-radius: 8px; padding: 7px 14px; font: inherit; cursor: pointer; }
.btn--secondary { background: var(--card2); }
.btn--sm { padding: 5px 12px; font-size: 12.5px; font-weight: 600; border-radius: 999px; }
.pill { display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px; background: var(--card2); border: 1px solid var(--line); font-size: 12.5px; }
.pill__dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.pill[data-state="idle"] .pill__dot { background: var(--accent2); }
.pill[data-state="generating"] .pill__dot { background: var(--accent); }
.pill[data-state="queued"] .pill__dot { background: var(--queued); }
.pill[data-state="error"] .pill__dot { background: var(--err); }
.monitor { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; box-shadow: var(--card-shadow); }
.card__head { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
.card__title { font-weight: 700; }
.badges { display: flex; gap: 6px; margin-left: auto; }
.badge { padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: var(--card2); color: var(--muted); opacity: .45; }
.badge.is-on { opacity: 1; }
.badge[data-s="idle"].is-on { background: color-mix(in srgb, var(--accent2) 22%, var(--card2)); color: var(--accent2); }
.badge[data-s="generating"].is-on { background: color-mix(in srgb, var(--accent) 22%, var(--card2)); color: var(--accent); }
.badge[data-s="queued"].is-on { background: color-mix(in srgb, var(--queued) 22%, var(--card2)); color: var(--queued); }
.badge[data-s="error"].is-on { background: color-mix(in srgb, var(--err) 22%, var(--card2)); color: var(--err); }
.state-card__row { display: flex; gap: 12px; margin-bottom: 10px; min-height: 20px; }
.progress { height: 8px; border-radius: 4px; background: var(--card2); overflow: hidden; }
.progress[data-tone="warn"] .progress__bar { background: var(--warn); }
.progress__bar { height: 100%; border-radius: 4px; background: var(--accent); transition: width .4s; }
.metrics-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 8px; }
.metrics-toolbar__hint { color: var(--muted); font-size: 12px; }
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.metric { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; box-shadow: var(--card-shadow); cursor: grab; }
.metric:active { cursor: grabbing; }
.metric--dragging { opacity: 0.45; border-style: dashed; border-color: var(--accent); }
.metric__label { display: flex; align-items: center; gap: 6px; color: var(--muted); font-size: 13px; font-weight: 500; }
.metric__label > span:first-child { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.metric__data { display: contents; }
.metric__value { font-family: var(--sans); font-size: 32px; font-weight: 900; line-height: 1; letter-spacing: -0.3px; font-variant-numeric: tabular-nums; }
.metric__value small { font-size: 12px; font-weight: 500; color: var(--muted); margin-left: 4px; }
.metric__sub { color: var(--muted); font-size: 12px; min-height: 1em; }
.metric canvas { display: block; width: 100%; height: 46px; margin-top: 0; }
.dual { display: flex; justify-content: space-between; gap: 24px; }
.dual__col { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.dual__col:last-child { text-align: right; }
.dual__caption { color: var(--muted); font-size: 12px; min-height: 1em; }
.monitor-row { display: grid; grid-template-columns: minmax(260px, 1fr) minmax(0, 2.4fr); gap: 14px; align-items: stretch; }
.ctx-gauge { position: relative; width: 150px; height: 150px; margin: 6px auto 10px; }
.gauge { width: 150px; height: 150px; }
.gauge__track { stroke: var(--card2); }
.gauge__fill { stroke: var(--accent); transition: stroke-dasharray .4s; }
.ctx-gauge__label { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; }
.ctx-gauge__pct { font-size: 28px; font-weight: 900; font-family: var(--sans); font-variant-numeric: tabular-nums; }
.facts { display: grid; grid-template-columns: minmax(140px, max-content) 1fr; gap: 10px 24px; margin: 8px 0 0; }
.facts dt { color: var(--muted); }
.facts dd { margin: 0; font-variant-numeric: tabular-nums; }
.source-note { color: var(--muted); font-size: 12px; text-align: center; }
.key-overlay { position: fixed; inset: 0; background: rgba(0, 0, 0, .55); display: flex; align-items: center; justify-content: center; z-index: 10; }
.key-card { width: min(420px, calc(100vw - 32px)); text-align: center; }
.key-card__icon { font-size: 26px; line-height: 1; }
.key-card__title { font-weight: 700; font-size: 17px; margin: 8px 0 6px; }
.key-card input { width: 100%; margin: 10px 0; background: var(--card2); color: var(--text); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font: inherit; }
.key-field { position: relative; }
.key-field input { padding-right: 40px; }
.key-field__eye {
  position: absolute; right: 4px; top: 50%; transform: translateY(-50%);
  display: flex; align-items: center; justify-content: center;
  width: 32px; height: 32px; padding: 0; cursor: pointer;
  background: none; border: 0; border-radius: 8px; color: var(--muted);
}
.key-field__eye:hover { color: var(--text); background: var(--card); }
.key-field__eye svg { width: 18px; height: 18px; }
/* The crossed eye marks the masked state; the plain eye marks the key as readable. */
.key-field__eye .slash { opacity: 1; transition: opacity .15s; }
.key-field__eye[data-state="shown"] .slash { opacity: 0; }
.key-card__row { display: flex; gap: 8px; justify-content: center; }
.key-card__msg { min-height: 1.2em; margin: 8px 0 0; }
@media (max-width: 1000px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 760px) { .monitor-row { grid-template-columns: 1fr; } }
@media (max-width: 560px) { .metrics { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header class="hdr">
  <span class="hdr__brand">Ninfer · Monitor</span>
  <span class="hdr__spacer"></span>
  <span class="pill" id="state-pill" data-state="idle"><span class="pill__dot"></span><span id="state-text">connecting</span></span>
  <button type="button" class="btn btn--secondary btn--sm" id="key-btn" hidden>API key</button>
  <button type="button" class="btn btn--secondary btn--sm" id="theme-btn" title="Toggle theme">Theme</button>
</header>
<main class="monitor">
  <div class="card state-card">
    <div class="card__head">
      <span class="card__title">Model state</span>
      <span class="badges" id="state-badges">
        <span class="badge" data-s="idle">Idle</span>
        <span class="badge" data-s="generating">Generating</span>
        <span class="badge" data-s="queued">Queued</span>
        <span class="badge" data-s="error">Error</span>
      </span>
    </div>
    <div class="state-card__row"><span id="state-label">Connecting to /metrics…</span><span class="muted" id="state-detail"></span></div>
    <div class="progress" id="state-progress"><div class="progress__bar" id="state-bar" style="width:0%"></div></div>
  </div>

  <div class="metrics-toolbar">
    <span class="metrics-toolbar__hint">Drag cards to rearrange (remembered in this browser)</span>
    <button type="button" class="btn btn--secondary btn--sm" id="metric-reset" hidden>Reset order</button>
  </div>
  <div class="metrics" id="metrics"></div>

  <div class="monitor-row">
    <div class="card ctx-card">
      <span class="card__title">KV cache</span>
      <div class="ctx-gauge">
        <svg class="gauge" viewBox="0 0 120 120">
          <circle class="gauge__track" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="314.2 314.2" transform="rotate(-90 60 60)"/>
          <circle class="gauge__fill" id="kv-fill" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="0 314.2" transform="rotate(-90 60 60)"/>
        </svg>
        <div class="ctx-gauge__label"><span class="ctx-gauge__pct" id="kv-pct">–</span><span class="muted small" id="kv-sub"></span></div>
      </div>
    </div>
    <div class="card">
      <div class="card__head"><span class="card__title">Engine facts</span><span class="muted small" id="facts-sum"></span></div>
      <dl class="facts" id="facts"></dl>
    </div>
  </div>

  <p class="source-note" id="source-note">data source: GET /metrics · polling every 2 s</p>
</main>

<div class="key-overlay" id="key-overlay" hidden>
  <div class="card key-card">
    <div class="key-card__icon">🔒</div>
    <div class="key-card__title">API key</div>
    <p class="muted small">This server protects <code>GET /metrics</code> with an API key. Enter it to open the
      monitor: the key is kept in this browser's local storage and sent as an
      <code>Authorization: Bearer</code> token.</p>
    <div class="key-field">
      <input type="password" id="key-input" placeholder="API key" autocomplete="off">
      <button type="button" class="key-field__eye" id="key-eye" data-state="hidden"
              title="Show the API key" aria-label="Show the API key" aria-pressed="false">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z"></path>
          <circle cx="12" cy="12" r="2.7"></circle>
          <line class="slash" x1="4" y1="20" x2="20" y2="4"></line>
        </svg>
      </button>
    </div>
    <div class="key-card__row">
      <button type="button" class="btn btn--secondary btn--sm" id="key-clear">Remove saved key</button>
      <button type="button" class="btn btn--sm" id="key-save" style="background:var(--accent);border-color:var(--accent);color:#fff">Unlock</button>
    </div>
    <p class="muted small key-card__msg" id="key-msg"></p>
  </div>
</div>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const POLL_MS = 2000;
const SERIES_CAP = 60;
const ORDER_KEY = "ninfer-monitor-card-order";
const THEME_KEY = "ninfer-monitor-theme";
const KEY_STORAGE = "ninfer-monitor-api-key";

/* ---------------- formatting ---------------- */
function fmtNum(v, digits) {
  if (v == null || !isFinite(v)) return "–";
  return Number(v).toLocaleString(undefined, {
    minimumFractionDigits: 0, maximumFractionDigits: digits == null ? 1 : digits });
}
function fmtBytesGiB(b) { return b == null ? "–" : (b / 1073741824).toFixed(2); }
function fmtDuration(s) {
  if (s == null) return "–";
  s = Math.floor(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + "h " : "") + (m || h ? m + "m " : "") + sec + "s";
}
function cssColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#4f8cff";
}

/* ---------------- sparkline (canvas, from the reference dashboard) ---------------- */
function sparkline(canvas, data, color, overlay) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  if (!w || !h) return;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  if (!overlay) ctx.clearRect(0, 0, w, h);
  const pts = data.filter((v) => v != null);
  if (!pts.length) return;
  const top = Math.max(...pts, 1);
  const pad = 2 * dpr;
  const x = (i) => pad + (i / (data.length - 1)) * (w - 2 * pad);
  const y = (v) => h - pad - (v / top) * (h - 2 * pad);
  ctx.beginPath();
  if (pts.length === 1) {
    ctx.moveTo(pad, y(pts[0])); ctx.lineTo(w - pad, y(pts[0]));
    ctx.strokeStyle = color; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
    ctx.lineTo(w - pad, h - pad); ctx.lineTo(pad, h - pad); ctx.closePath();
    ctx.globalAlpha = 0.15; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1;
    return;
  }
  let started = false;
  data.forEach((v, i) => {
    if (v == null) return;
    if (!started) { ctx.moveTo(x(i), y(v)); started = true; }
    else ctx.lineTo(x(i), y(v));
  });
  ctx.strokeStyle = color; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
  ctx.lineTo(x(data.length - 1), h - pad); ctx.lineTo(x(0), h - pad); ctx.closePath();
  ctx.globalAlpha = 0.15; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1;
}

/* ---------------- Prometheus text parsing ---------------- */
// values: Map "name" | "name{label=value,...}" -> number
function parseMetrics(text) {
  const values = new Map();
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const m = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^}]*)\})?\s+([-+0-9.eE]+)/);
    if (!m) continue;
    const name = m[1];
    let key = name;
    if (m[3]) {
      const parts = [];
      for (const pair of m[3].split(",")) {
        const kv = pair.match(/^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"([^"]*)"\s*$/);
        if (kv) parts.push(kv[1] + '="' + kv[2] + '"');
      }
      if (parts.length) key = name + "{" + parts.join(",") + "}";
    }
    const v = parseFloat(m[4]);
    if (isFinite(v)) values.set(key, v);
  }
  return values;
}

/* ---------------- state ---------------- */
let apiKey = localStorage.getItem(KEY_STORAGE) || "";
let prev = null;                 // { t: ms, values: Map }
let lastCacheHit = null;         // ratios of the last completed request
let lastMtp = null;
const hist = new Map();          // series id -> number[]
let cardOrder = [];
try { cardOrder = JSON.parse(localStorage.getItem(ORDER_KEY) || "[]"); } catch (e) { cardOrder = []; }
let dragLabel = null;
let lastError = null;

function pushHist(id, v) {
  let a = hist.get(id);
  if (!a) { a = []; hist.set(id, a); }
  a.push(v);
  if (a.length > SERIES_CAP) a.shift();
}
function seriesOf(id) { return hist.get(id) || []; }

// Counter growth between polls; null before the first sample or after a counter reset.
function growth(key, values) {
  if (!prev) return null;
  const now = values.get(key);
  const was = prev.values.get(key);
  if (now == null || was == null) return null;
  const d = now - was;
  return d < 0 ? null : d;
}
function gauge(values, name) {
  for (const [k, v] of values) {
    if (k === name || k.startsWith(name + "{")) return v;
  }
  return null;
}
function gaugeByDevice(values, name) {
  const out = [];
  for (const [k, v] of values) {
    if (!k.startsWith(name + "{")) continue;
    const m = k.match(/device="([^"]+)"/);
    if (m) out.push({ device: m[1], value: v });
  }
  out.sort((a, b) => Number(a.device) - Number(b.device));
  return out;
}

/* ---------------- derived view data ---------------- */
// The NInfer frame of the llm-monitor dashboard, reading nothing but this server's /metrics:
//   - Speed = Δtokens_predicted_total / Δtokens_predicted_seconds_total and
//             Δprompt_tokens_total / Δprompt_seconds_total, the engine's own execution-time
//             counters. A wall-clock difference dilutes a short burst over the poll window
//             (0.3 s of decode in a 2 s window reads as a sixth of the real rate), while the
//             engine's compute seconds restore the rate the request actually ran at.
//   - Cache hit = Δprefix_cache_hit_tokens / (Δprompt_tokens + Δprefix_cache_hit); the prompt
//     counter excludes the reused prefix, so the two add up to the tokens of the request.
//   - Draft accept = Δdraft_accepted_tokens / Δdraft_tokens.
// The two ratios move only when a request completed (Δrequests_total > 0), so they keep the
// meaning "of the work that finished".
function derive(values) {
  const d = {};
  const dt = prev ? (Date.now() - prev.t) / 1000 : 0;
  const window_ok = !!prev && dt > 0.2 && dt <= 10;
  const dPrompt = growth("llamacpp:prompt_tokens_total", values);
  const dPromptSec = growth("llamacpp:prompt_seconds_total", values);
  const dGen = growth("llamacpp:tokens_predicted_total", values);
  const dGenSec = growth("llamacpp:tokens_predicted_seconds_total", values);
  const dReqs = growth("ninfer:requests_total", values);
  const dCache = growth("ninfer:prefix_cache_hit_tokens_total", values);
  const dDraft = growth("ninfer:draft_tokens_total", values);
  const dAcc = growth("ninfer:draft_accepted_tokens_total", values);
  // A window longer than ten seconds is a gap (a reload, a suspended browser): the counters
  // still hold, but averaging them across the gap would paint a rate that never happened.
  d.decodeNow = null;
  d.prefillNow = null;
  if (window_ok) {
    d.decodeNow = dGenSec > 0 ? dGen / dGenSec : 0;
    d.prefillNow = dPromptSec > 0 ? dPrompt / dPromptSec : 0;
  } else if (prev && dt > 10) {
    d.decodeNow = 0;
    d.prefillNow = 0;
  }
  d.decodeAvg = gauge(values, "llamacpp:predicted_tokens_seconds");
  d.prefillAvg = gauge(values, "llamacpp:prompt_tokens_seconds");
  d.kvRatio = gauge(values, "llamacpp:kv_cache_usage_ratio");
  d.kvTokens = gauge(values, "llamacpp:kv_cache_tokens");
  d.processing = gauge(values, "llamacpp:requests_processing");
  d.deferred = gauge(values, "llamacpp:requests_deferred");
  d.parked = gauge(values, "ninfer:parked_requests");
  // A parked request waits for a context slot, a deferred one for admission: both are waiting.
  d.waiting = (d.deferred || 0) + (d.parked || 0);
  d.busySlots = gauge(values, "llamacpp:n_busy_slots_per_decode");
  d.admitted = gauge(values, "ninfer:requests_admitted");
  d.reqTotal = gauge(values, "ninfer:requests_total");
  d.reqFailed = gauge(values, "ninfer:requests_failed_total");
  d.reqRejected = gauge(values, "ninfer:requests_rejected_total");
  d.reqCancelled = gauge(values, "ninfer:waiting_cancelled_requests_total");
  d.reqExpired = gauge(values, "ninfer:waiting_expired_requests_total");
  d.reqRate = null;
  if (prev && dt > 0 && dReqs != null) d.reqRate = dReqs / dt;
  d.uptime = gauge(values, "ninfer:uptime_seconds");
  const prompt = gauge(values, "llamacpp:prompt_tokens_total");
  d.promptCum = prompt;
  // ninfer:reused_prompt_tokens_total repeats ninfer:prefix_cache_hit_tokens_total, so the page
  // reads the hit counter once and never shows the same number twice.
  d.cacheHitTokens = gauge(values, "ninfer:prefix_cache_hit_tokens_total");
  // A ratio describes work that finished, so it moves only when a request completed; between
  // requests the page keeps the last measured ratio instead of blanking the card.
  d.cacheHit = lastCacheHit;
  if (window_ok && dReqs > 0 && (dPrompt + dCache) > 0) {
    lastCacheHit = (100 * dCache) / (dPrompt + dCache);
    d.cacheHit = lastCacheHit;
  }
  const draft = gauge(values, "ninfer:draft_tokens_total");
  const draftAcc = gauge(values, "ninfer:draft_accepted_tokens_total");
  d.hasDraft = draft != null && draft > 0;
  d.mtp = d.hasDraft ? lastMtp : null;
  if (window_ok && dReqs > 0 && dDraft > 0) {
    lastMtp = (100 * dAcc) / dDraft;
    d.mtp = lastMtp;
  }
  d.draftAcc = draftAcc; d.draft = draft;
  d.devices = gaugeByDevice(values, "ninfer:gpu_utilization_percent").map((x) => x.device);
  d.gpu = {};
  for (const fam of ["utilization_percent", "memory_utilization_percent", "memory_used_bytes",
                     "memory_total_bytes", "temperature_celsius", "power_watts",
                     "power_limit_watts", "sm_clock_mhz", "memory_clock_mhz"]) {
    d.gpu[fam] = {};
    for (const x of gaugeByDevice(values, "ninfer:gpu_" + fam)) d.gpu[fam][x.device] = x.value;
  }
  d.hostMemTotal = gauge(values, "ninfer:host_memory_total_bytes");
  d.hostMemUsed = gauge(values, "ninfer:host_memory_used_bytes");
  d.cpu = gauge(values, "ninfer:cpu_utilization_percent");
  return d;
}

/* ---------------- cards ---------------- */
function buildCards(d) {
  const cards = [];
  cards.push({ label: "Speed", unit: "t/s", color: "--accent", color2: "--warn",
    dual: [
      { v: fmtNum(d.decodeNow, 1), caption: "Decode now", unit: "t/s" },
      { v: fmtNum(d.prefillNow, 0), caption: "Prefill now", unit: "t/s" },
    ],
    series: seriesOf("speed-decode"), series2: seriesOf("speed-prefill") });
  if (d.hasDraft) {
    cards.push({ label: "Draft/MTP accept", unit: "%", color: "--accent2",
      value: fmtNum(d.mtp, 1),
      sub: fmtNum(d.draftAcc, 0) + " / " + fmtNum(d.draft, 0) + " tokens",
      series: seriesOf("mtp") });
  }
  cards.push({ label: "Cache hit", unit: "%", color: "--accent2",
    value: fmtNum(d.cacheHit, 1),
    sub: d.cacheHitTokens != null ? fmtNum(d.cacheHitTokens, 0) + " hit · " + fmtNum(d.promptCum, 0) + " fresh" : "",
    series: seriesOf("cache-hit") });
  const devs = d.devices.slice(0, 2);
  if (devs.length) {
    cards.push({ label: "GPU load", unit: "%", color: "--accent2", color2: "--warn",
      dual: devs.map((x) => ({ v: fmtNum(d.gpu.utilization_percent[x], 0), caption: "GPU " + x, unit: "%" })),
      series: seriesOf("gpu-util-" + devs[0]), series2: devs[1] ? seriesOf("gpu-util-" + devs[1]) : null });
    cards.push({ label: "VRAM", unit: "GB", color: "--accent", color2: "--warn",
      dual: devs.map((x) => ({ v: fmtBytesGiB(d.gpu.memory_used_bytes[x]),
        caption: "GPU " + x + " · /" + fmtBytesGiB(d.gpu.memory_total_bytes[x]), unit: "GB" })),
      series: seriesOf("vram-" + devs[0]), series2: devs[1] ? seriesOf("vram-" + devs[1]) : null });
    cards.push({ label: "GPU temp", unit: "°C", color: "--warn", color2: "--accent",
      dual: devs.map((x) => ({ v: fmtNum(d.gpu.temperature_celsius[x], 0),
        caption: "GPU " + x + " · " + fmtNum(d.gpu.power_watts[x], 0) + "W", unit: "°C" })),
      series: seriesOf("temp-" + devs[0]), series2: devs[1] ? seriesOf("temp-" + devs[1]) : null });
  }
  cards.push({ label: "System RAM", unit: "GB", color: "--accent",
    value: d.hostMemUsed != null && d.hostMemTotal != null
      ? fmtBytesGiB(d.hostMemUsed) + " / " + fmtBytesGiB(d.hostMemTotal) : "–",
    sub: d.hostMemUsed != null && d.hostMemTotal != null
      ? fmtNum((d.hostMemUsed / d.hostMemTotal) * 100, 0) + "% used" : "",
    series: seriesOf("host-ram") });
  cards.push({ label: "CPU", unit: "%", color: "--accent2",
    value: fmtNum(d.cpu, 0),
    sub: "whole machine",
    series: seriesOf("cpu") });
  cards.push({ label: "Requests", unit: "", color: "--queued",
    value: fmtNum(d.reqTotal, 0),
    sub: fmtNum(d.reqFailed, 0) + " failed · " + fmtNum(d.reqRejected, 0) + " rejected",
    series: seriesOf("req-rate") });
  if (cardOrder.length) {
    cards.sort((a, b) => {
      const ia = cardOrder.indexOf(a.label), ib = cardOrder.indexOf(b.label);
      return (ia < 0 ? cards.length : ia) - (ib < 0 ? cards.length : ib);
    });
  }
  return cards;
}

function renderCards(cards) {
  const grid = $("metrics");
  if (!grid._cards) grid._cards = new Map();
  const seen = new Set();
  for (const c of cards) {
    seen.add(c.label);
    let el = grid._cards.get(c.label);
    if (!el) {
      el = document.createElement("div");
      el.className = "metric";
      el.draggable = true;
      el.innerHTML = '<div class="metric__label"><span></span></div>' +
        '<div class="metric__data"></div><canvas></canvas>';
      el.querySelector(".metric__label > span").textContent = c.label;
      el.addEventListener("dragstart", () => { dragLabel = c.label; el.classList.add("metric--dragging"); });
      el.addEventListener("dragend", () => { dragLabel = null; el.classList.remove("metric--dragging"); });
      el.addEventListener("dragover", (ev) => ev.preventDefault());
      el.addEventListener("drop", (ev) => {
        ev.preventDefault();
        if (!dragLabel || dragLabel === c.label) return;
        const labels = [...grid.children].map((ch) => ch.dataset.label);
        labels.splice(labels.indexOf(c.label), 1);
        labels.splice(labels.indexOf(dragLabel), 0, dragLabel);
        cardOrder = labels;
        localStorage.setItem(ORDER_KEY, JSON.stringify(cardOrder));
        $("metric-reset").hidden = false;
        renderOnce();
      });
      grid._cards.set(c.label, el);
    }
    el.dataset.label = c.label;
    const dataEl = el.querySelector(".metric__data");
    let dataHtml;
    if (c.dual) {
      dataHtml = '<div class="dual">' + c.dual.map((x) =>
        '<div class="dual__col"><span class="metric__value">' + x.v +
        (x.unit ? "<small>" + x.unit + "</small>" : "") +
        '</span><span class="dual__caption">' + x.caption + "</span></div>").join("") + "</div>";
    } else {
      dataHtml = '<div class="metric__value">' + (c.value == null ? "–" : c.value) +
        (c.unit ? "<small>" + c.unit + "</small>" : "") + "</div>" +
        '<span class="metric__sub">' + (c.sub || "") + "</span>";
    }
    if (dataEl.dataset.h !== dataHtml) { dataEl.innerHTML = dataHtml; dataEl.dataset.h = dataHtml; }
    const cv = el.querySelector("canvas");
    sparkline(cv, c.series || [], cssColor(c.color || "--accent"));
    if (c.series2) sparkline(cv, c.series2, cssColor(c.color2 || "--warn"), true);
  }
  for (const [label, el] of grid._cards) {
    if (!seen.has(label)) { el.remove(); grid._cards.delete(label); }
  }
  const desired = cards.map((c) => c.label).join(",");
  const current = [...grid.children].map((ch) => ch.dataset.label).filter(Boolean).join(",");
  if (desired !== current) {
    for (const c of cards) {
      const el = grid._cards.get(c.label);
      if (el) grid.appendChild(el);
    }
  }
}

/* ---------------- facts ---------------- */
function renderFacts(d) {
  const rows = [];
  rows.push(["Uptime", fmtDuration(d.uptime)]);
  rows.push(["Requests", fmtNum(d.reqTotal, 0) + " done · " + fmtNum(d.reqFailed, 0) +
    " failed · " + fmtNum(d.reqRejected, 0) + " rejected"]);
  if (d.reqCancelled != null || d.reqExpired != null) {
    rows.push(["Waiting lost", fmtNum(d.reqCancelled, 0) + " cancelled · " + fmtNum(d.reqExpired, 0) + " expired"]);
  }
  rows.push(["Admitted now", fmtNum(d.admitted, 0)]);
  rows.push(["Running / waiting", fmtNum(d.processing, 0) + " / " + fmtNum(d.waiting, 0) +
    " (" + fmtNum(d.deferred, 0) + " deferred · " + fmtNum(d.parked, 0) + " parked)"]);
  rows.push(["KV cache", fmtNum(d.kvTokens, 0) + " tokens · " + fmtNum(d.kvRatio != null ? d.kvRatio * 100 : null, 0) + "%"]);
  rows.push(["Busy slots / decode", fmtNum(d.busySlots, 2)]);
  rows.push(["Throughput avg", fmtNum(d.prefillAvg, 0) + " t/s prefill · " + fmtNum(d.decodeAvg, 1) + " t/s decode"]);
  if (d.cacheHitTokens != null) rows.push(["Prefix cache", fmtNum(d.cacheHitTokens, 0) + " hit tokens"]);
  if (d.hasDraft) rows.push(["Draft", fmtNum(d.draft, 0) + " drafted · " + fmtNum(d.draftAcc, 0) + " accepted"]);
  for (const x of d.devices) {
    rows.push(["GPU " + x, fmtNum(d.gpu.utilization_percent[x], 0) + "% · " +
      fmtBytesGiB(d.gpu.memory_used_bytes[x]) + "/" + fmtBytesGiB(d.gpu.memory_total_bytes[x]) + " GB · " +
      fmtNum(d.gpu.temperature_celsius[x], 0) + "°C · " + fmtNum(d.gpu.power_watts[x], 0) + "W · " +
      fmtNum(d.gpu.sm_clock_mhz[x], 0) + " MHz"]);
  }
  if (d.hostMemUsed != null || d.cpu != null) {
    rows.push(["Host", (d.hostMemUsed != null && d.hostMemTotal != null
      ? fmtBytesGiB(d.hostMemUsed) + "/" + fmtBytesGiB(d.hostMemTotal) + " GB RAM" : "RAM –") +
      " · " + fmtNum(d.cpu, 0) + "% CPU"]);
  }
  $("facts").innerHTML = rows.map(([k, v]) => "<dt>" + k + "</dt><dd>" + v + "</dd>").join("");
  $("facts-sum").textContent = "updated " + new Date().toLocaleTimeString();
}

/* ---------------- state rendering ---------------- */
function setState(state, label, detail) {
  $("state-pill").dataset.state = state;
  $("state-text").textContent = state;
  $("state-label").textContent = label;
  $("state-detail").textContent = detail || "";
  for (const b of $("state-badges").children) {
    b.classList.toggle("is-on", b.dataset.s === state);
  }
}

let lastData = null;
function renderOnce() {
  if (!lastData) return;
  renderCards(buildCards(lastData));
  renderFacts(lastData);
}

/* ---------------- the API key gate ---------------- */
// The eye button at the right of the field shows the key in clear text and hides it again; the
// gate always opens with the field masked, so a key is never left on screen by accident.
function setKeyVisible(visible) {
  const input = $("key-input");
  const eye = $("key-eye");
  input.type = visible ? "text" : "password";
  eye.dataset.state = visible ? "shown" : "hidden";
  eye.title = visible ? "Hide the API key" : "Show the API key";
  eye.setAttribute("aria-label", eye.title);
  eye.setAttribute("aria-pressed", visible ? "true" : "false");
}
function showGate(msg) {
  $("key-overlay").hidden = false;
  $("key-msg").textContent = msg || "";
  setKeyVisible(false);
  $("key-input").focus();
}
function hideGate() {
  $("key-overlay").hidden = true;
  $("key-msg").textContent = "";
}
async function poll() {
  let res;
  try {
    const headers = {};
    if (apiKey) headers["Authorization"] = "Bearer " + apiKey;
    res = await fetch("/metrics", { headers, cache: "no-store" });
  } catch (e) {
    setState("error", "Metrics unavailable", String(e && e.message ? e.message : e));
    return;
  }
  if (res.status === 401 || res.status === 403) {
    $("key-btn").hidden = false;
    showGate(apiKey ? "the server rejected this key" : "enter the API key of this server");
    setState("error", "API key required", "the server protects /metrics; enter the key below");
    return;
  }
  hideGate();
  if (res.status === 503) {
    setState("idle", "Model loading", "the engine is still warming up; the page retries automatically");
    return;
  }
  if (!res.ok) {
    setState("error", "Metrics unavailable", "GET /metrics returned " + res.status);
    return;
  }
  const text = await res.text();
  const values = parseMetrics(text);
  const d = derive(values);
  // history buffers
  pushHist("speed-decode", d.decodeNow);
  pushHist("speed-prefill", d.prefillNow);
  pushHist("cache-hit", d.cacheHit);
  if (d.hasDraft) pushHist("mtp", d.mtp);
  pushHist("req-rate", d.reqRate);
  pushHist("host-ram", d.hostMemUsed != null ? d.hostMemUsed / 1073741824 : null);
  pushHist("cpu", d.cpu);
  for (const x of d.devices) {
    pushHist("gpu-util-" + x, d.gpu.utilization_percent[x]);
    pushHist("vram-" + x, d.gpu.memory_used_bytes[x] != null ? d.gpu.memory_used_bytes[x] / 1073741824 : null);
    pushHist("temp-" + x, d.gpu.temperature_celsius[x]);
  }
  prev = { t: Date.now(), values };
  lastData = d;
  $("key-btn").hidden = !apiKey;

  // state
  const kvPct = d.kvRatio != null ? d.kvRatio * 100 : 0;
  $("kv-fill").setAttribute("stroke-dasharray", ((d.kvRatio || 0) * 314.2).toFixed(1) + " 314.2");
  $("kv-pct").textContent = d.kvRatio != null ? Math.round(kvPct) + "%" : "–";
  $("kv-sub").textContent = d.kvTokens != null ? fmtNum(d.kvTokens, 0) + " tokens" : "";
  $("state-bar").style.width = Math.min(100, kvPct) + "%";
  $("state-progress").dataset.tone = kvPct > 85 ? "warn" : "";
  if (d.processing != null && d.processing > 0) {
    setState("generating", "Generating",
      "decode " + fmtNum(d.decodeNow, 1) + " t/s · " + fmtNum(d.processing, 0) +
      " running · " + fmtNum(d.waiting, 0) + " queued");
  } else if (d.waiting > 0) {
    setState("queued", "Queued", fmtNum(d.waiting, 0) + " waiting for admission");
  } else {
    setState("idle", "Waiting for a request",
      "avg decode " + fmtNum(d.decodeAvg, 1) + " t/s · avg prefill " + fmtNum(d.prefillAvg, 0) + " t/s");
  }
  $("source-note").textContent = "data source: GET /metrics · polling every 2 s · last update " +
    new Date().toLocaleTimeString();
  renderOnce();
}

/* ---------------- chrome ---------------- */
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem(THEME_KEY, t);
}
$("theme-btn").addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  if (lastData) renderOnce(); // sparkline colors follow the theme
});
applyTheme(localStorage.getItem(THEME_KEY) || "dark");

$("key-btn").addEventListener("click", () => showGate(""));
$("key-eye").addEventListener("click", () => {
  setKeyVisible($("key-input").type === "password");
  $("key-input").focus();
});
$("key-save").addEventListener("click", () => {
  apiKey = $("key-input").value.trim();
  if (apiKey) localStorage.setItem(KEY_STORAGE, apiKey);
  else localStorage.removeItem(KEY_STORAGE);
  $("key-msg").textContent = "";
  poll();
});
$("key-clear").addEventListener("click", () => {
  apiKey = "";
  localStorage.removeItem(KEY_STORAGE);
  $("key-input").value = "";
  $("key-btn").hidden = true;
  hideGate();
  poll();
});
$("key-input").addEventListener("keydown", (ev) => { if (ev.key === "Enter") $("key-save").click(); });
$("metric-reset").addEventListener("click", () => {
  cardOrder = [];
  localStorage.removeItem(ORDER_KEY);
  $("metric-reset").hidden = true;
  renderOnce();
});
window.addEventListener("resize", () => { if (lastData) renderOnce(); });

if (apiKey) $("key-btn").hidden = false;
// The gate is the first screen: a server with an API key asks for it before it shows anything.
if (!apiKey) showGate("enter the API key of this server");
poll();
setInterval(poll, POLL_MS);
</script>
</body>
</html>
)NINFER_MON";

} // namespace ninfer::serve
