"""Interactive Autonomous Web Testing Agent — CLI & Live Web Control Center.

Usage:
  python app.py                                # Launch Live Web UI on http://127.0.0.1:8765
  python app.py --url https://example.com      # Cold-start: Planner sets goals & runs
  python app.py --url https://... --goal "..." # Plain-English goal with zero config
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
import uuid
import webbrowser

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _is_headless_environment() -> bool:
    """Return True when running in a headless container/server without a GUI display."""
    if os.environ.get("FORCE_HEADLESS", "").strip().lower() in ("1", "true", "yes"):
        return True
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return True
    return False

from agents import run_autonomous_qa
from agents.reporter import (
    ReporterAgent,
    _merge_step_records,
    render_html_report,
    render_markdown_report,
    render_playwright_test,
)


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Autonomous Web Testing Agent</title>
<style>
  :root {
    --bg: #0f1419; --panel: #171f27; --border: #27323f; --text: #e6edf3;
    --muted: #8b949e; --accent: #3b82f6; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 14px 22px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: var(--panel); }
  header h1 { margin: 0; font-size: 17px; font-weight: 650; }
  header span { font-size: 12px; color: var(--muted); }
  main { max-width: 1500px; margin: 0 auto; padding: 16px; display: grid; grid-template-columns: 330px 1fr; gap: 16px; }
  .dash-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1120px) { main, .dash-grid { grid-template-columns: 1fr; } }
  .browser-box { background: #0b1015; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .url-bar { padding: 7px 10px; border-bottom: 1px solid var(--border); font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; background: #10171f; }
  .url-bar span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .viewport { width: 100%; aspect-ratio: 16 / 9; display: flex; align-items: center; justify-content: center; background: #070a0e; color: var(--muted); font-size: 13px; text-align: center; padding: 12px; }
  .viewport img { width: 100%; height: 100%; object-fit: contain; display: none; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .card h2 { margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 4px; }
  input, textarea, select { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: #0b1015; color: var(--text); font: inherit; font-size: 13px; }
  textarea { min-height: 68px; resize: vertical; }
  .row { display: flex; gap: 10px; }
  .row > div { flex: 1; }
  .check { display: flex; align-items: center; gap: 8px; margin-top: 12px; font-size: 13px; color: var(--text); }
  .check input { width: auto; }
  button { cursor: pointer; border: 0; border-radius: 6px; padding: 9px 14px; font-weight: 600; font-size: 13px; }
  .btn-primary { background: var(--accent); color: #fff; width: 100%; margin-top: 14px; }
  .btn-primary:disabled { opacity: .5; cursor: not-allowed; }
  .btn-danger { background: var(--bad); color: #fff; margin-top: 8px; width: 100%; }
  .stages { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }
  .stage { padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1015; font-size: 12px; }
  .stage.active { border-color: var(--accent); background: rgba(59,130,246,.12); }
  .stage.done { border-color: var(--ok); }
  .stage b { display: block; font-size: 12px; }
  .stage small { color: var(--muted); font-size: 11px; }
  .pill { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; margin: 2px; border: 1px solid var(--border); background: #0b1015; }
  .pill.chosen { border-color: var(--ok); background: rgba(34,197,94,.16); color: #86efac; font-weight: 600; }
  .pill.ext { border-color: var(--warn); color: #fcd34d; }
  .pill.dest { border-color: var(--bad); color: #fca5a5; }
  .pill.dis { opacity: .45; text-decoration: line-through; }
  .feed { max-height: 360px; overflow-y: auto; font-size: 13px; display: flex; flex-direction: column; gap: 8px; }
  .evt { padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: #0b1015; }
  .evt .tag { font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--accent); margin-right: 6px; }
  .evt.reflection .tag { color: var(--warn); }
  .evt.verdict-PASS { border-color: var(--ok); }
  .evt.verdict-FAIL { border-color: var(--bad); }
  .evt.verdict-BLOCKED, .evt.verdict-UNVERIFIABLE { border-color: var(--warn); }
  .confirm-box { display: none; padding: 12px; border-radius: 8px; border: 1px solid var(--bad); background: rgba(239,68,68,.12); margin-bottom: 12px; }
  .confirm-box .actions { display: flex; gap: 8px; margin-top: 8px; }
  .btn-ok { background: var(--ok); color: #08120c; }
  .btn-no { background: #303a46; color: var(--text); }
  .report-bar { display: none; margin-top: 10px; padding: 10px; border-radius: 8px; border: 1px solid var(--ok); background: rgba(34,197,94,.08); gap: 8px; flex-wrap: wrap; align-items: center; }
  .report-btn { display: inline-block; padding: 6px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; text-decoration: none; color: #fff; background: var(--accent); }
  .report-btn.sec { background: #303a46; color: var(--text); }
  .saved-runs { margin-top: 10px; font-size: 12px; color: var(--muted); max-height: 130px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .saved-item { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: #0b1015; }
</style>
</head>
<body>
<header>
  <h1>Autonomous Web Testing Agent</h1>
  <span>4-Agent Pipeline: Planner &rarr; Navigator &rarr; Auditor &rarr; Reporter</span>
</header>
<main>
  <section class="card">
    <h2>Launch Run</h2>
    <label for="url">Target URL</label>
    <input id="url" placeholder="https://www.saucedemo.com/" value="https://www.saucedemo.com/">
    <label for="goal">Plain-English Goal (optional — leave blank for self-set goals)</label>
    <textarea id="goal" placeholder="e.g. Log in, add an item to cart, and verify it appears in the cart. Leave empty to let Planner explore and propose goals."></textarea>
    <div class="row">
      <div>
        <label for="username">Username (optional)</label>
        <input id="username" placeholder="blank unless login required">
      </div>
      <div>
        <label for="password">Password (optional)</label>
        <input id="password" type="password" placeholder="blank unless required">
      </div>
    </div>
    <div class="row">
      <div>
        <label for="safety">Safety Mode</label>
        <select id="safety">
          <option value="interactive" selected>Interactive (ask on destructive)</option>
          <option value="auto">Auto Testing (allow benign forms)</option>
          <option value="confirm">Strict Confirm (ask on all submits)</option>
          <option value="readonly">Read-Only Navigation</option>
        </select>
      </div>
      <div>
        <label for="steps">Max Steps</label>
        <input id="steps" type="number" value="20" min="1" max="50">
      </div>
    </div>
    <div class="row">
      <div>
        <label for="provider">LLM Provider</label>
        <select id="provider">
          <option value="auto" selected>Auto (Ollama first)</option>
          <option value="ollama">Ollama (local)</option>
          <option value="openai">OpenAI</option>
          <option value="anthropic">Anthropic</option>
          <option value="gemini">Gemini</option>
          <option value="groq">Groq</option>
        </select>
      </div>
      <div>
        <label for="model">Model (optional)</label>
        <input id="model" placeholder="default">
      </div>
    </div>
    <label class="check"><input id="headed" type="checkbox" checked> Show live Chromium browser window</label>
    <button id="startBtn" class="btn-primary" onclick="startRun()">Start Autonomous Test</button>
    <button id="stopBtn" class="btn-danger" style="display:none" onclick="stopRun()">Stop Run</button>
  </section>

  <section style="display:flex; flex-direction:column; gap:14px;">
    <div class="card">
      <div class="stages">
        <div class="stage" id="st-planner"><b>01 Planner</b><small>Goals &amp; Memory</small></div>
        <div class="stage" id="st-navigator"><b>02 Navigator</b><small>Analyze &amp; Act</small></div>
        <div class="stage" id="st-auditor"><b>03 Auditor</b><small>Verify Truth</small></div>
        <div class="stage" id="st-reporter"><b>04 Reporter</b><small>Learn &amp; Summarize</small></div>
      </div>

      <div id="confirmBox" class="confirm-box">
        <div><b>Safety Confirmation Required:</b> <span id="confirmText"></span></div>
        <div class="actions">
          <button class="btn-ok" onclick="sendConfirm(true)">Approve Once</button>
          <button class="btn-no" onclick="sendConfirm(false)">Deny &amp; Stop</button>
        </div>
      </div>

      <h2 id="buttonsHeader">Clickable Controls Analyzed On Current Page</h2>
      <div id="buttons" style="min-height:44px; color:var(--muted); font-size:13px;">Start a run to see every clickable button/control analyzed live.</div>
    </div>

    <div class="dash-grid">
      <div class="card">
        <h2>Live Website View</h2>
        <div class="browser-box">
          <div class="url-bar">
            <span id="liveUrl">Waiting to open website...</span>
            <span id="liveCaption" style="color:var(--accent); font-weight:600;">Idle</span>
          </div>
          <div class="viewport">
            <span id="livePlaceholder">Click <b>Start Autonomous Test</b> to see the live webpage open here with cursor hover &amp; green target highlights in real time.<br><small>(Tip: run <code>launch_agent.bat</code> from your desktop to also pop out the standalone Chromium window.)</small></span>
            <img id="liveScreen" alt="Live Browser View">
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Live Agent Reasoning &amp; Verification</h2>
        <div id="feed" class="feed"></div>
        <div id="reportBar" class="report-bar">
          <b style="font-size:12px;color:#86efac;">Full Report Ready:</b>
          <a id="repHtml" class="report-btn" target="_blank" href="#">View Full Report</a>
          <a id="repMd" class="report-btn sec" href="#">Download .md</a>
          <a id="repJson" class="report-btn sec" href="#">Download .json</a>
          <a id="repPy" class="report-btn sec" href="#">Export Playwright .py</a>
        </div>
        <div style="margin-top:12px;">
          <h2 style="margin-bottom:6px;">Saved Reports</h2>
          <div id="savedRuns" class="saved-runs">Loading saved reports...</div>
        </div>
      </div>
    </div>
  </section>
</main>
<script>
let currentRunId = null;
let lastIndex = 0;
let lastFrameSeq = 0;
let pollTimer = null;

function esc(s) {
  return String(s || '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

function setStage(active) {
  const order = ['planner', 'navigator', 'auditor', 'reporter'];
  const idx = order.indexOf(active);
  order.forEach((name, i) => {
    const el = document.getElementById('st-' + name);
    el.classList.remove('active', 'done');
    if (i < idx) el.classList.add('done');
    else if (i === idx) el.classList.add('active');
  });
}

function renderButtons(elements, chosen) {
  const box = document.getElementById('buttons');
  if (!elements || !elements.length) {
    box.innerHTML = '<span style="color:var(--muted)">No controls extracted yet.</span>';
    return;
  }
  box.innerHTML = elements.map(el => {
    const cls = ['pill'];
    if (el.label === chosen) cls.push('chosen');
    if (el.external) cls.push('ext');
    if (el.destructive_hint) cls.push('dest');
    if (el.disabled) cls.push('dis');
    const tag = el.external ? ' [external]' : (el.destructive_hint ? ' [destructive]' : '');
    return `<span class="${cls.join(' ')}" title="${esc(el.role)}">${esc(el.label)}${tag}</span>`;
  }).join('');
}

function appendFeed(html, cls='') {
  const feed = document.getElementById('feed');
  const div = document.createElement('div');
  div.className = 'evt ' + cls;
  div.innerHTML = html;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

let lastElements = [];

async function startRun() {
  document.getElementById('feed').innerHTML = '';
  document.getElementById('buttons').innerHTML = 'Exploring...';
  document.getElementById('reportBar').style.display = 'none';
  document.getElementById('liveScreen').style.display = 'none';
  document.getElementById('liveScreen').removeAttribute('src');
  document.getElementById('livePlaceholder').style.display = 'block';
  document.getElementById('liveUrl').textContent = document.getElementById('url').value.trim();
  document.getElementById('liveCaption').textContent = 'Launching browser...';
  lastIndex = 0;
  lastFrameSeq = 0;
  lastElements = [];
  const body = {
    url: document.getElementById('url').value.trim(),
    goal: document.getElementById('goal').value.trim(),
    username: document.getElementById('username').value.trim(),
    password: document.getElementById('password').value,
    safety_mode: document.getElementById('safety').value,
    max_steps: Number(document.getElementById('steps').value || 15),
    headless: !document.getElementById('headed').checked,
    provider: document.getElementById('provider').value,
    model: document.getElementById('model').value.trim(),
  };
  document.getElementById('startBtn').disabled = true;
  document.getElementById('stopBtn').style.display = 'block';
  const res = await fetch('/api/start', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  const data = await res.json();
  currentRunId = data.run_id;
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(pollStatus, 400);
}

async function stopRun() {
  if (!currentRunId) return;
  await fetch('/api/stop', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({run_id: currentRunId})
  });
}

async function sendConfirm(approved) {
  if (!currentRunId) return;
  document.getElementById('confirmBox').style.display = 'none';
  await fetch('/api/confirm', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({run_id: currentRunId, approved})
  });
}

async function pollStatus() {
  if (!currentRunId) return;
  const res = await fetch(`/api/status?run_id=${encodeURIComponent(currentRunId)}&since=${lastIndex}`);
  const data = await res.json();
  lastIndex = data.next_index || lastIndex;
  if (data.frame_seq && data.frame_seq > lastFrameSeq && data.frame && data.frame.image) {
    lastFrameSeq = data.frame_seq;
    const img = document.getElementById('liveScreen');
    img.src = data.frame.image;
    img.style.display = 'block';
    document.getElementById('livePlaceholder').style.display = 'none';
    if (data.frame.url) document.getElementById('liveUrl').textContent = data.frame.url;
    if (data.frame.caption) document.getElementById('liveCaption').textContent = data.frame.caption;
  }
  for (const evt of (data.events || [])) {
    if (evt.type === 'stage') {
      setStage(evt.agent);
      appendFeed(`<span class="tag">${esc(evt.agent)}</span>${esc(evt.message)}`);
    } else if (evt.type === 'plan_ready') {
      const p = evt.plan || {};
      appendFeed(`<span class="tag">planner</span><b>Goal:</b> ${esc(p.goal)}<br><b>Subgoals:</b> ${esc((p.subgoals||[]).join(' -> '))}<br><small>Loaded ${evt.memory_records || 0} past site memory record(s). ${esc(p.rationale)}</small>`);
    } else if (evt.type === 'elements_analyzed') {
      lastElements = evt.elements || [];
      document.getElementById('buttonsHeader').textContent =
        `Step ${evt.step}: ${evt.count} Clickable Controls Analyzed (${evt.url})`;
      renderButtons(lastElements, null);
    } else if (evt.type === 'ai_decision') {
      renderButtons(lastElements, evt.chosen);
      const inp = evt.input_supplied ? ` | input=${esc(evt.input_supplied)}` : '';
      const modeLabel = evt.used_fallback ? 'Fallback Choice:' : 'Smart Choice:';
      appendFeed(`<span class="tag">navigator</span><b>${modeLabel}</b> ${esc(evt.chosen)}${inp}<br><small>Why: ${esc(evt.reasoning)}</small>`);
    } else if (evt.type === 'status') {
      appendFeed(`<span class="tag">${esc(evt.agent || 'info')}</span>${esc(evt.message)}`);
    } else if (evt.type === 'barrier' || evt.type === 'safety_stop') {
      const msg = evt.reason || ('Halted cleanly at ' + (evt.action || evt.url || 'boundary'));
      appendFeed(`<span class="tag" style="color:var(--warn)">stopped</span>${esc(msg)}`, 'verdict-BLOCKED');
    } else if (evt.type === 'reflection') {
      appendFeed(`<span class="tag">reflect</span>${esc(evt.note)}`, 'reflection');
    } else if (evt.type === 'audit_complete') {
      const a = evt.audit || {};
      appendFeed(`<span class="tag">auditor</span><b>Verdict: ${esc(a.verdict)}</b> (confidence ${a.confidence})<br>${esc(a.explanation)}<br><small>Evidence: ${esc((a.evidence||[]).join('; '))}</small>`, 'verdict-' + a.verdict);
    } else if (evt.type === 'run_complete') {
      setStage('reporter');
      const order = ['planner', 'navigator', 'auditor', 'reporter'];
      order.forEach(n => { const el = document.getElementById('st-' + n); el.classList.remove('active'); el.classList.add('done'); });
    } else if (evt.type === 'error') {
      appendFeed(`<span class="tag" style="color:var(--bad)">error</span>${esc(evt.message)}`, 'verdict-FAIL');
    }
  }
  if (data.pending_confirm) {
    document.getElementById('confirmText').textContent =
      `${data.pending_confirm.operation} on "${data.pending_confirm.action}" (${data.pending_confirm.reasoning})`;
    document.getElementById('confirmBox').style.display = 'block';
  }
  if (data.done) {
    clearInterval(pollTimer);
    document.getElementById('startBtn').disabled = false;
    document.getElementById('stopBtn').style.display = 'none';
    if (data.summary) {
      showReportBar(currentRunId);
      loadSavedRuns();
    }
  }
}

function showReportBar(runId) {
  const bar = document.getElementById('reportBar');
  document.getElementById('repHtml').href = `/api/report?run_id=${encodeURIComponent(runId)}&format=html`;
  document.getElementById('repMd').href = `/api/report?run_id=${encodeURIComponent(runId)}&format=md&download=1`;
  document.getElementById('repJson').href = `/api/report?run_id=${encodeURIComponent(runId)}&format=json&download=1`;
  document.getElementById('repPy').href = `/api/report?run_id=${encodeURIComponent(runId)}&format=py&download=1`;
  bar.style.display = 'flex';
}

async function loadSavedRuns() {
  try {
    const res = await fetch('/api/runs');
    const data = await res.json();
    const box = document.getElementById('savedRuns');
    const runs = data.runs || [];
    if (!runs.length) {
      box.textContent = 'No completed reports yet.';
      return;
    }
    box.innerHTML = runs.slice(0, 8).map(r => (
      `<div class="saved-item"><span><b>${esc(r.verdict || 'RUN')}</b> ${esc(r.url)}</span>` +
      `<span><a class="report-btn sec" style="padding:3px 7px;" target="_blank" href="/api/report?run_id=${encodeURIComponent(r.run_id)}&format=html">HTML</a> ` +
      `<a class="report-btn sec" style="padding:3px 7px;" href="/api/report?run_id=${encodeURIComponent(r.run_id)}&format=md&download=1">MD</a></span></div>`
    )).join('');
  } catch (e) {}
}

window.addEventListener('DOMContentLoaded', loadSavedRuns);
</script>
</body>
</html>
"""


class _RunStore:
    def __init__(self, report_dir="reports"):
        self._lock = threading.Lock()
        self.runs = {}
        self.report_dir = report_dir

    def create(self, params):
        run_id = uuid.uuid4().hex[:12]
        state = {
            "id": run_id,
            "events": [],
            "latest_frame": None,
            "frame_seq": 0,
            "done": False,
            "cancelled": False,
            "pending_confirm": None,
            "confirm_event": None,
            "confirm_answer": False,
            "summary": None,
        }
        with self._lock:
            self.runs[run_id] = state
        thread = threading.Thread(
            target=self._worker, args=(run_id, params), daemon=True
        )
        thread.start()
        return run_id

    def _emit(self, run_id, evt):
        with self._lock:
            st = self.runs.get(run_id)
            if st is not None:
                if isinstance(evt, dict) and evt.get("type") == "browser_frame":
                    st["latest_frame"] = evt
                    st["frame_seq"] += 1
                else:
                    st["events"].append(evt)

    def _worker(self, run_id, params):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _confirm_cb(info):
            ev = threading.Event()
            with self._lock:
                st = self.runs[run_id]
                st["pending_confirm"] = info
                st["confirm_event"] = ev
                st["confirm_answer"] = False
            while not ev.is_set():
                await asyncio.sleep(0.15)
                if self.runs[run_id]["cancelled"]:
                    return False
            with self._lock:
                st = self.runs[run_id]
                ans = bool(st["confirm_answer"])
                st["pending_confirm"] = None
                st["confirm_event"] = None
                return ans

        llm_cfg = {}
        if params.get("provider") and params["provider"] != "auto":
            llm_cfg["provider"] = params["provider"]
        if params.get("model"):
            llm_cfg["model"] = params["model"]

        creds = {}
        if params.get("username") and params.get("password"):
            creds = {"username": params["username"], "password": params["password"]}

        try:
            summary = loop.run_until_complete(
                run_autonomous_qa(
                    url=params["url"],
                    goal=params.get("goal", ""),
                    max_steps=int(params.get("max_steps") or 15),
                    headless=True if _is_headless_environment() else bool(params.get("headless", False)),
                    safety_mode=params.get("safety_mode") or "interactive",
                    credentials=creds or None,
                    llm_config=llm_cfg or None,
                    on_event=lambda e: self._emit(run_id, e),
                    on_confirm=_confirm_cb,
                    cancel_check=lambda: self.runs[run_id]["cancelled"],
                    stream_frames=True,
                )
            )
            with self._lock:
                st = self.runs[run_id]
                st["summary"] = summary
                events_snapshot = list(st["events"])
            try:
                ReporterAgent().save_run_reports(
                    summary,
                    events=events_snapshot,
                    report_dir=self.report_dir,
                    run_id=run_id,
                )
            except Exception:
                pass
        except Exception as exc:
            self._emit(run_id, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            with self._lock:
                self.runs[run_id]["done"] = True
            loop.close()

    def status(self, run_id, since=0):
        with self._lock:
            st = self.runs.get(run_id)
            if not st:
                return None
            events = st["events"][since:]
            return {
                "events": events,
                "next_index": since + len(events),
                "frame": st["latest_frame"],
                "frame_seq": st["frame_seq"],
                "done": st["done"],
                "pending_confirm": st["pending_confirm"],
                "summary": st["summary"],
            }

    def answer_confirm(self, run_id, approved):
        with self._lock:
            st = self.runs.get(run_id)
            if not st or not st["confirm_event"]:
                return False
            st["confirm_answer"] = bool(approved)
            st["confirm_event"].set()
            return True

    def list_runs(self):
        items = []
        seen = set()
        with self._lock:
            for rid, st in reversed(list(self.runs.items())):
                sm = st.get("summary") or {}
                if sm:
                    seen.add(rid)
                    items.append({
                        "run_id": rid,
                        "url": sm.get("url", ""),
                        "verdict": sm.get("verdict", ""),
                        "generated_at": sm.get("generated_at", ""),
                    })
        if os.path.isdir(self.report_dir):
            files = sorted(
                (f for f in os.listdir(self.report_dir) if f.endswith("_report.json")),
                key=lambda f: os.path.getmtime(os.path.join(self.report_dir, f)),
                reverse=True,
            )
            for fn in files[:15]:
                rid = fn[: -len("_report.json")]
                if rid in seen:
                    continue
                try:
                    with open(os.path.join(self.report_dir, fn), "r", encoding="utf-8") as fh:
                        sm = json.load(fh)
                    items.append({
                        "run_id": rid,
                        "url": sm.get("url", ""),
                        "verdict": sm.get("verdict", ""),
                        "generated_at": sm.get("generated_at", ""),
                    })
                except Exception:
                    pass
        return items

    def get_report(self, run_id, fmt="html"):
        import re as _re
        clean_id = _re.sub(r"[^A-Za-z0-9_-]", "", str(run_id or ""))
        if not clean_id:
            return None
        fmt = fmt if fmt in ("html", "md", "json", "py") else "html"
        with self._lock:
            st = self.runs.get(clean_id)
            if st and st.get("summary"):
                summary = st["summary"]
                events = list(st["events"])
                if fmt == "html":
                    return render_html_report(summary, events, run_id=clean_id)
                if fmt == "md":
                    return render_markdown_report(summary, events, run_id=clean_id)
                if fmt == "py":
                    return render_playwright_test(summary, events, run_id=clean_id)
                return json.dumps({
                    **summary,
                    "run_id": clean_id,
                    "detailed_steps": _merge_step_records(summary, events),
                }, indent=2, default=str)
        fname = f"{clean_id}_playwright_test.py" if fmt == "py" else f"{clean_id}_report.{fmt}"
        path = os.path.join(self.report_dir, fname)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read()
        return None

    def stop(self, run_id):
        with self._lock:
            st = self.runs.get(run_id)
            if st:
                st["cancelled"] = True
                if st["confirm_event"]:
                    st["confirm_answer"] = False
                    st["confirm_event"].set()


def make_ui_server(host="127.0.0.1", port=8765, store=None):
    store = store or _RunStore()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, status=200, content_type="application/json", disposition=None):
            raw = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if disposition:
                self.send_header("Content-Disposition", disposition)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self):
            expected_pass = (os.environ.get("UI_ACCESS_PASSWORD") or "").strip()
            if not expected_pass:
                return True
            expected_user = (os.environ.get("UI_ACCESS_USER") or "admin").strip()
            hdr = (self.headers.get("Authorization") or "").strip()
            if hdr.lower().startswith("basic "):
                try:
                    decoded = base64.b64decode(hdr[6:].strip()).decode("utf-8")
                    user, _, pwd = decoded.partition(":")
                    if hmac.compare_digest(user, expected_user) and hmac.compare_digest(pwd, expected_pass):
                        return True
                except Exception:
                    pass
            body = b"Authentication required"
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Autonomous Web Testing Agent"')
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False

        def do_GET(self):
            from urllib.parse import parse_qs, urlparse
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send(json.dumps({"ok": True}))
                return
            if not self._check_auth():
                return
            if parsed.path in ("/", "/index.html"):
                html = _INDEX_HTML
                if _is_headless_environment():
                    html = html.replace(
                        '<label class="check"><input id="headed" type="checkbox" checked> Show live Chromium browser window</label>',
                        '<label class="check" title="No GUI window on cloud server; live screenshots stream below"><input id="headed" type="checkbox" checked disabled> Live view streaming (headless Chromium on cloud server)</label>',
                    )
                    html = html.replace(
                        '<br><small>(Tip: run <code>launch_agent.bat</code> from your desktop to also pop out the standalone Chromium window.)</small>',
                        '',
                    )
                self._send(html, content_type="text/html; charset=utf-8")
                return
            if parsed.path == "/api/runs":
                self._send(json.dumps({"runs": store.list_runs()}, default=str))
                return
            if parsed.path == "/api/report":
                qs = parse_qs(parsed.query)
                run_id = (qs.get("run_id") or [""])[0]
                fmt = ((qs.get("format") or ["html"])[0] or "html").lower()
                download = (qs.get("download") or ["0"])[0] in ("1", "true", "yes")
                content = store.get_report(run_id, fmt=fmt)
                if content is None:
                    self._send(json.dumps({"error": "report not found"}), status=404)
                    return
                ctype = {
                    "html": "text/html; charset=utf-8",
                    "md": "text/markdown; charset=utf-8",
                    "json": "application/json; charset=utf-8",
                    "py": "text/x-python; charset=utf-8",
                }.get(fmt, "text/plain; charset=utf-8")
                dl_name = f"test_{run_id}.py" if fmt == "py" else f"qa-report-{run_id}.{fmt}"
                disp = f'attachment; filename="{dl_name}"' if download else None
                self._send(content, content_type=ctype, disposition=disp)
                return
            if parsed.path == "/api/status":
                qs = parse_qs(parsed.query)
                run_id = (qs.get("run_id") or [""])[0]
                since = int((qs.get("since") or ["0"])[0] or 0)
                st = store.status(run_id, since=since)
                if st is None:
                    self._send(json.dumps({"error": "unknown run_id"}), status=404)
                else:
                    self._send(json.dumps(st, default=str))
                return
            self._send(json.dumps({"error": "not found"}), status=404)

        def do_POST(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/start":
                if not (body.get("url") or "").strip():
                    self._send(json.dumps({"error": "url is required"}), status=400)
                    return
                run_id = store.create(body)
                self._send(json.dumps({"run_id": run_id}))
                return
            if self.path == "/api/confirm":
                ok = store.answer_confirm(body.get("run_id", ""), body.get("approved", False))
                self._send(json.dumps({"ok": ok}))
                return
            if self.path == "/api/stop":
                store.stop(body.get("run_id", ""))
                self._send(json.dumps({"ok": True}))
                return
            self._send(json.dumps({"error": "not found"}), status=404)

    return ThreadingHTTPServer((host, port), _Handler)


def _cli_print_event(evt):
    t = evt.get("type")
    if t == "stage":
        print(f"\n[{evt.get('agent', '').upper()}] {evt.get('message')}", flush=True)
    elif t == "plan_ready":
        p = evt.get("plan") or {}
        print(f"[PLANNER] Goal     : {p.get('goal')}", flush=True)
        print(f"[PLANNER] Subgoals : {p.get('subgoals')}", flush=True)
        print(f"[PLANNER] Rationale: {p.get('rationale')} (memory={evt.get('memory_records', 0)})", flush=True)
    elif t == "elements_analyzed":
        labels = [e["label"] for e in (evt.get("elements") or [])]
        print(f"[NAVIGATOR] Step {evt.get('step')} analyzed {len(labels)} clickable controls: {labels}", flush=True)
    elif t == "ai_decision":
        inp = f" input={evt['input_supplied']!r}" if evt.get("input_supplied") else ""
        print(f"[NAVIGATOR] Smart choice -> {evt.get('chosen')!r}{inp} | {evt.get('reasoning')}", flush=True)
    elif t == "reflection":
        print(f"[REFLECT] {evt.get('note')}", flush=True)
    elif t == "audit_complete":
        a = evt.get("audit") or {}
        print(f"\n[AUDITOR] Verdict={a.get('verdict')} (confidence={a.get('confidence')})", flush=True)
        print(f"[AUDITOR] {a.get('explanation')}", flush=True)
        if a.get("evidence"):
            print(f"[AUDITOR] Evidence: {a['evidence']}", flush=True)
        if a.get("issues_found"):
            print(f"[AUDITOR] Issues  : {a['issues_found']}", flush=True)


async def _cli_confirm(info):
    if not sys.stdin.isatty():
        print(f"[SAFETY] Confirmation required for {info['operation']} on {info['action']!r} (non-interactive; stopping).", flush=True)
        return False
    ans = input(f"\n[SAFETY] Allow {info['operation']} on {info['action']!r} ({info['url']})? [y/N]: ")
    return ans.strip().lower() in ("y", "yes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="Target URL for CLI run")
    parser.add_argument("--goal", default="", help="Optional plain-English goal (Planner proposes if omitted)")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--safety", default="interactive",
                        choices=("interactive", "auto", "confirm", "readonly"))
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--username", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--ui", action="store_true", help="Force Live Web UI")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                        help="Bind host for Live Web UI (default: 127.0.0.1, or HOST env)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")),
                        help="Bind port for Live Web UI (default: 8765, or PORT env)")
    parser.add_argument("--report-dir", default="reports", help="Directory to save JSON/MD/HTML run reports")
    args = parser.parse_args(argv)

    if args.url and not args.ui:
        llm_cfg = {}
        if args.provider:
            llm_cfg["provider"] = args.provider
        if args.model:
            llm_cfg["model"] = args.model
        creds = {"username": args.username, "password": args.password} if (args.username and args.password) else None
        cli_events = []

        def _cli_collect(evt):
            if not (isinstance(evt, dict) and evt.get("type") == "browser_frame"):
                cli_events.append(evt)
            _cli_print_event(evt)

        summary = asyncio.run(
            run_autonomous_qa(
                url=args.url,
                goal=args.goal,
                max_steps=args.max_steps,
                headless=args.headless,
                safety_mode=args.safety,
                credentials=creds,
                llm_config=llm_cfg or None,
                on_event=_cli_collect,
                on_confirm=_cli_confirm,
            )
        )
        saved = ReporterAgent().save_run_reports(
            summary, events=cli_events, report_dir=args.report_dir
        )
        print(f"\n[RESULT] {summary['verdict']} | actions={summary['actions_executed']} | final_url={summary['final_url']}")
        print(f"[REPORT] HTML={saved['html']} | MD={saved['md']} | JSON={saved['json']}", flush=True)
        return 0 if summary["verdict"] in ("PASS", "BLOCKED") else 1

    srv = make_ui_server(host=args.host, port=args.port, store=_RunStore(report_dir=args.report_dir))
    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{display_host}:{srv.server_address[1]}/"
    print(f"[UI] Autonomous Web Testing Agent listening on http://{args.host}:{srv.server_address[1]}/", flush=True)
    if args.host in ("127.0.0.1", "localhost") and not _is_headless_environment():
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[UI] Stopped.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
