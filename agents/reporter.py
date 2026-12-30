"""Agent 04 — Reporter, Full Audit Trail Export & Persistent Cross-Run Memory.

Records verified run outcomes and failure points back into `SiteMemory`
(`recon_memory/`, git-ignored, secret-refusing) so subsequent runs on the
same site start smarter, and produces structured JSON, Markdown, and HTML
reports capturing every decision, control inventory, and execution output.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
import os
import re
from urllib.parse import urlparse

import automation_engine as ae

from reconnaissance import (
    CONFIDENCE_CONFIRMED,
    CONFIDENCE_LIKELY,
    MEM_FAILURE_POINT,
    MEM_OUTCOME,
)


def _safe_run_id(run_id):
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", str(run_id or ""))
    return cleaned or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")


def _merge_step_records(summary, events=None):
    """Merge Navigator events and final trajectory into per-step audit entries."""
    steps_by_num = {}
    for idx, t in enumerate(summary.get("steps") or [], start=1):
        snum = int(t.get("step") or idx)
        entry = steps_by_num.setdefault(snum, {"step": snum})
        entry.update({
            "action": t.get("action", ""),
            "operation": t.get("operation", ""),
            "input_redacted": t.get("input_redacted", ""),
            "executed": bool(t.get("executed")),
            "reasoning": t.get("reasoning", ""),
            "outcome": t.get("outcome", ""),
            "error": t.get("error", ""),
            "reflection": t.get("reflection", ""),
            "url_after": t.get("url_after", ""),
            "state_changed": bool(t.get("state_changed")),
        })

    for evt in (events or []):
        if not isinstance(evt, dict):
            continue
        etype = evt.get("type")
        snum = evt.get("step")
        if snum is None:
            continue
        entry = steps_by_num.setdefault(int(snum), {"step": int(snum)})
        if etype == "elements_analyzed":
            entry["url"] = evt.get("url", entry.get("url", ""))
            entry["title"] = evt.get("title", entry.get("title", ""))
            entry["controls_count"] = evt.get("count", len(evt.get("elements") or []))
            entry["controls_analyzed"] = [
                el.get("label") for el in (evt.get("elements") or [])
                if isinstance(el, dict) and el.get("label")
            ]
        elif etype == "ai_decision":
            entry["chosen"] = evt.get("chosen", entry.get("action", ""))
            entry["used_fallback"] = bool(evt.get("used_fallback"))
            entry["ranked_top"] = evt.get("ranked_top") or []
            if evt.get("input_supplied"):
                entry["input_redacted"] = evt["input_supplied"]
            if evt.get("reasoning"):
                entry["reasoning"] = evt["reasoning"]
        elif etype == "action_executed":
            entry["action"] = evt.get("action", entry.get("action", ""))
            entry["operation"] = evt.get("operation", entry.get("operation", ""))
            entry["executed"] = True
            entry["outcome"] = evt.get("outcome", entry.get("outcome", ""))
            entry["url_after"] = evt.get("url_after", entry.get("url_after", ""))
        elif etype == "reflection":
            notes = entry.setdefault("reflection_notes", [])
            if evt.get("note") and evt["note"] not in notes:
                notes.append(evt["note"])
        elif etype in ("barrier", "safety_stop"):
            entry["stop_notice"] = evt.get("reason") or (
                f"Halted cleanly at {evt.get('action') or evt.get('url') or 'boundary'}"
            )

    return [steps_by_num[k] for k in sorted(steps_by_num)]


def render_markdown_report(summary, events=None, *, run_id=""):
    """Render a full, human-readable Markdown report of decisions and outputs."""
    merged_steps = _merge_step_records(summary, events)
    plan = summary.get("plan") or {}
    snap = summary.get("snapshot_summary") or {}

    lines = [
        f"# Autonomous Web Testing Report{f' ({run_id})' if run_id else ''}",
        "",
        "## Run Summary & Final Output",
        f"- **Generated At (UTC):** {summary.get('generated_at', '')}",
        f"- **Target URL:** {summary.get('url', '')}",
        f"- **Final URL:** {summary.get('final_url', '')}",
        f"- **Final Page Title:** {summary.get('final_title', '')}",
        f"- **Verdict:** **{summary.get('verdict', 'UNVERIFIABLE')}** (confidence `{summary.get('confidence', 0.0)}`)",
        f"- **Stopped Reason:** `{summary.get('stopped_reason', '') or 'completed'}`",
        f"- **Actions Executed:** {summary.get('actions_executed', 0)} / {summary.get('total_steps', 0)} step(s)",
        f"- **Audit Explanation:** {summary.get('explanation', '')}",
        "",
        "## 01 Planner — Goal & Site Reconnaissance",
        f"- **Objective:** {summary.get('goal', '')}",
        f"- **Subgoals:** {' -> '.join(summary.get('subgoals') or []) or 'None'}",
    ]
    if plan.get("rationale"):
        lines.append(f"- **Rationale:** {plan['rationale']}")
    if snap.get("discovered_controls"):
        lines.append(
            f"- **Initial Controls Discovered ({len(snap['discovered_controls'])}):** "
            + ", ".join(f"`{c}`" for c in snap["discovered_controls"][:30])
        )

    lines.extend(["", "## 02 Navigator — All Decisions & Step-by-Step Outputs"])
    if not merged_steps:
        lines.append("_No navigator steps were recorded._")
    else:
        lines.extend([
            "| Step | Page URL | Chosen Control | Mode | Operation / Input | Outcome / State |",
            "|---|---|---|---|---|---|",
        ])
        for st in merged_steps:
            chosen = st.get("chosen") or st.get("action") or "-"
            mode = "Fallback" if st.get("used_fallback") else "AI Decision"
            op_inp = st.get("operation") or "-"
            if st.get("input_redacted"):
                op_inp += f" (`{st['input_redacted']}`)"
            if st.get("stop_notice"):
                out_str = f"STOPPED: {st['stop_notice']}"
            elif st.get("executed"):
                out_str = st.get("outcome") or "Executed"
                if st.get("url_after"):
                    out_str += f" -> `{st['url_after']}`"
            else:
                out_str = f"Skipped/Failed: {st.get('error') or 'no execution'}"
            url_cell = st.get("url") or "-"
            lines.append(
                f"| {st['step']} | {url_cell} | `{chosen}` | {mode} | {op_inp} | {out_str} |"
            )

        lines.append("")
        lines.append("### Detailed Decision Reasoning & Controls Analyzed")
        for st in merged_steps:
            chosen = st.get("chosen") or st.get("action") or "-"
            lines.append(f"#### Step {st['step']}: `{chosen}`")
            if st.get("url"):
                lines.append(f"- **Page:** {st['url']}")
            if st.get("controls_analyzed"):
                lines.append(
                    f"- **Controls Analyzed ({len(st['controls_analyzed'])}):** "
                    + ", ".join(f"`{c}`" for c in st["controls_analyzed"])
                )
            if st.get("ranked_top"):
                lines.append(
                    "- **Top Ranked Candidates:** "
                    + ", ".join(f"`{c}`" for c in st["ranked_top"])
                )
            if st.get("reasoning"):
                lines.append(f"- **Reasoning:** {st['reasoning']}")
            if st.get("input_redacted"):
                lines.append(f"- **Input Supplied:** `{st['input_redacted']}`")
            if st.get("outcome"):
                lines.append(f"- **Execution Output:** {st['outcome']}")
            if st.get("error"):
                lines.append(f"- **Error:** {st['error']}")
            for note in st.get("reflection_notes") or ([] if not st.get("reflection") else [st["reflection"]]):
                lines.append(f"- **Self-Reflection:** {note}")
            if st.get("stop_notice"):
                lines.append(f"- **Stop Notice:** {st['stop_notice']}")
            lines.append("")

    lines.extend(["## 03 Auditor — Verification & Evidence"])
    evidence = summary.get("evidence") or []
    issues = summary.get("issues_found") or []
    lines.append(f"- **Verdict:** **{summary.get('verdict', 'UNVERIFIABLE')}** (`confidence={summary.get('confidence', 0.0)}`)")
    lines.append("- **Evidence:**")
    if evidence:
        for ev in evidence:
            lines.append(f"  - {ev}")
    else:
        lines.append("  - _None recorded._")
    lines.append("- **Issues Found:**")
    if issues:
        for iss in issues:
            lines.append(f"  - {iss}")
    else:
        lines.append("  - _None._")

    lines.extend(["", "## 04 Final Page State Snapshot"])
    final_controls = summary.get("final_elements") or []
    if final_controls:
        lines.append(
            f"- **Final Visible Controls ({len(final_controls)}):** "
            + ", ".join(f"`{c}`" for c in final_controls[:40])
        )
    if summary.get("final_text"):
        lines.extend([
            "- **Final Visible Page Text Excerpt:**",
            "```text",
            str(summary["final_text"])[:1500],
            "```",
        ])

    return "\n".join(lines).rstrip() + "\n"


def render_html_report(summary, events=None, *, run_id=""):
    """Render a standalone, printable dark-theme HTML report."""
    def e(val):
        return html.escape("" if val is None else str(val))
    merged_steps = _merge_step_records(summary, events)
    verdict = str(summary.get("verdict") or "UNVERIFIABLE")
    badge_color = {
        "PASS": "#22c55e",
        "FAIL": "#ef4444",
        "BLOCKED": "#f59e0b",
    }.get(verdict, "#f59e0b")

    rows_html = []
    for st in merged_steps:
        chosen = st.get("chosen") or st.get("action") or "-"
        mode = "Fallback" if st.get("used_fallback") else "AI Decision"
        controls = ", ".join(st.get("controls_analyzed") or []) or "-"
        outcome = (
            f"STOPPED: {st['stop_notice']}" if st.get("stop_notice")
            else (st.get("outcome") or st.get("error") or "-")
        )
        notes = list(st.get("reflection_notes") or [])
        if st.get("reflection") and st["reflection"] not in notes:
            notes.append(st["reflection"])
        inp_html = f" | input={e(st['input_redacted'])}" if st.get("input_redacted") else ""
        notes_html = (
            f"<br><small style='color:#f59e0b'>Reflect: {e(' | '.join(notes))}</small>"
            if notes else ""
        )
        after_html = f"<br><small>-&gt; {e(st.get('url_after') or '')}</small>" if st.get("url_after") else ""
        rows_html.append(
            "<tr>"
            f"<td><b>{st['step']}</b></td>"
            f"<td><code>{e(st.get('url') or '-')}</code></td>"
            f"<td><b>{e(chosen)}</b><br><small>{e(mode)} | {e(st.get('operation') or '-')}{inp_html}</small></td>"
            f"<td>{e(st.get('reasoning') or '-')}{notes_html}</td>"
            f"<td><small>{e(controls)}</small></td>"
            f"<td>{e(outcome)}{after_html}</td>"
            "</tr>"
        )

    evidence_li = "".join(f"<li>{e(ev)}</li>" for ev in (summary.get("evidence") or [])) or "<li>None recorded.</li>"
    issues_li = "".join(f"<li>{e(iss)}</li>" for iss in (summary.get("issues_found") or [])) or "<li>None.</li>"
    subgoals_li = "".join(f"<li>{e(s)}</li>" for s in (summary.get("subgoals") or [])) or "<li>None.</li>"
    final_ctrls = ", ".join(summary.get("final_elements") or []) or "None"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Autonomous QA Report{e(' - ' + run_id) if run_id else ''}</title>
<style>
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #0f1419; color: #e6edf3; padding: 24px; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  .card {{ background: #171f27; border: 1px solid #27323f; border-radius: 10px; padding: 18px; margin-bottom: 16px; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  h2 {{ margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: .05em; color: #8b949e; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; color: #08120c; background: {badge_color}; }}
  .meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; font-size: 13px; margin-top: 12px; }}
  .meta div {{ background: #0b1015; border: 1px solid #27323f; border-radius: 6px; padding: 8px 10px; }}
  .meta b {{ display: block; color: #8b949e; font-size: 11px; text-transform: uppercase; margin-bottom: 3px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #27323f; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #0b1015; color: #8b949e; font-size: 11px; text-transform: uppercase; }}
  pre {{ background: #0b1015; border: 1px solid #27323f; border-radius: 6px; padding: 12px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; }}
  code {{ color: #93c5fd; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
      <div>
        <h1>Autonomous Web Testing Report</h1>
        <small style="color:#8b949e;">Run ID: {e(run_id or 'cli')} | Generated: {e(summary.get('generated_at') or '')}</small>
      </div>
      <span class="badge">{e(verdict)} (confidence {e(summary.get('confidence', 0.0))})</span>
    </div>
    <div class="meta">
      <div><b>Target URL</b>{e(summary.get('url') or '')}</div>
      <div><b>Final URL</b>{e(summary.get('final_url') or '')}</div>
      <div><b>Actions Executed</b>{e(summary.get('actions_executed', 0))} / {e(summary.get('total_steps', 0))} step(s)</div>
      <div><b>Stopped Reason</b>{e(summary.get('stopped_reason') or 'completed')}</div>
    </div>
    <p style="margin:12px 0 0;font-size:13px;"><b>Explanation:</b> {e(summary.get('explanation') or '')}</p>
  </div>

  <div class="card">
    <h2>01 Planner — Goal &amp; Subgoals</h2>
    <p style="margin:0 0 8px;font-size:13px;"><b>Goal:</b> {e(summary.get('goal') or '')}</p>
    <ol style="margin:0;padding-left:20px;font-size:13px;">{subgoals_li}</ol>
  </div>

  <div class="card">
    <h2>02 Navigator — All Decisions, Controls &amp; Outputs</h2>
    <table>
      <thead>
        <tr><th>Step</th><th>Page</th><th>Chosen Control</th><th>AI Reasoning &amp; Reflections</th><th>Controls Analyzed</th><th>Output / Transition</th></tr>
      </thead>
      <tbody>{''.join(rows_html) or '<tr><td colspan="6">No steps recorded.</td></tr>'}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>03 Auditor — Evidence &amp; Issues</h2>
    <p style="margin:0 0 6px;font-size:13px;"><b>Supporting Evidence:</b></p>
    <ul style="margin:0 0 10px;padding-left:20px;font-size:13px;">{evidence_li}</ul>
    <p style="margin:0 0 6px;font-size:13px;"><b>Issues Found:</b></p>
    <ul style="margin:0;padding-left:20px;font-size:13px;">{issues_li}</ul>
  </div>

  <div class="card">
    <h2>04 Final Page Output Snapshot</h2>
    <p style="margin:0 0 8px;font-size:13px;"><b>Final Title:</b> {e(summary.get('final_title') or '')}<br><b>Final Visible Controls:</b> {e(final_ctrls)}</p>
    <pre>{e(str(summary.get('final_text') or '')[:2000])}</pre>
  </div>
</div>
</body>
</html>
"""


def _extract_goal_target_phrases(goal):
    """Extract requested item/entity phrases from plain-English goal text for assertions."""
    text = str(goal or "").strip()
    if not text:
        return []
    phrases = []
    # 1. Explicit quoted strings in goal
    for q in re.findall(r'["\']([^"\']{3,60})["\']', text):
        val = q.strip()
        if val and val not in phrases:
            phrases.append(val)
    # 2. Proper-noun/title-case spans (e.g. "Sauce Labs Bolt T-Shirt", "Bolt T-Shirt")
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9-]*(?:\s+(?:[A-Z][A-Za-z0-9-]*|T-Shirt|t-shirt)){1,5})\b", text):
        cand = m.group(1).strip()
        if cand and cand.lower() not in ("open menu", "add to cart") and cand not in phrases:
            phrases.append(cand)
    return phrases[:3]


def _derive_goal_assertions(summary):
    """Build deterministic Playwright assertions from the original goal & final state."""
    goal = str(summary.get("goal") or "")
    verdict = str(summary.get("verdict") or "UNVERIFIABLE").upper()
    final_url = str(summary.get("final_url") or "")
    final_text = str(summary.get("final_text") or "")
    low_goal = goal.lower()
    assertions = []

    if verdict != "PASS":
        assertions.append(
            f'    raise AssertionError("Draft test requires review: run verdict was {verdict}")'
        )
        return assertions

    # Assert final destination URL path if we navigated to a specific workflow route
    parsed = urlparse(final_url)
    path = parsed.path or ""
    if path and path != "/":
        assertions.append(
            f'    expect(page).to_have_url(re.compile(r"{re.escape(path)}"))'
        )

    # Assert requested entities/items derived directly from the original goal text
    for phrase in _extract_goal_target_phrases(goal):
        if phrase.lower() in final_text.lower() or phrase.lower() in goal.lower():
            assertions.append(
                f'    expect(page.locator("body")).to_contain_text(re.compile(r"{re.escape(phrase)}", re.IGNORECASE))'
            )

    # Milestone assertions based on goal intent (cart / checkout / confirmation)
    if any(k in low_goal for k in ("checkout", "place order", "order")):
        if "checkout" in path.lower():
            assertions.append(
                '    expect(page.locator("body")).to_contain_text(re.compile(r"checkout", re.IGNORECASE))'
            )
    elif "cart" in low_goal or "bag" in low_goal:
        if "cart" in path.lower() or "cart" in final_text.lower():
            assertions.append(
                '    expect(page.locator("body")).to_contain_text(re.compile(r"cart|item", re.IGNORECASE))'
            )

    if not assertions:
        title = str(summary.get("final_title") or "").strip()
        if title:
            assertions.append(f"    expect(page).to_have_title({title!r})")
        else:
            assertions.append(f'    expect(page).to_have_url(re.compile(r".+"))')
    return assertions


def render_playwright_test(summary, events=None, *, run_id=""):
    """Generate a deterministic, runnable Playwright test script with explicit goal-derived assertions."""
    rid = _safe_run_id(run_id)
    fn_suffix = re.sub(r"[^A-Za-z0-9_]", "_", rid)
    merged_steps = _merge_step_records(summary, events)
    url = str(summary.get("url") or "https://example.com/")
    goal = str(summary.get("goal") or "")
    verdict = str(summary.get("verdict") or "UNVERIFIABLE").upper()

    lines = [
        '"""Deterministic Playwright test generated from Autonomous QA run.',
        f"Run ID : {rid}",
        f"Goal   : {goal}",
        f"Verdict: {verdict}",
        '"""',
        "",
        "import os",
        "import re",
        "from playwright.sync_api import Page, expect",
        "",
        "",
        f"def test_autonomous_qa_{fn_suffix}(page: Page):",
        f'    """Verify goal: {goal}"""',
        f"    page.goto({url!r}, wait_until=\"domcontentloaded\")",
    ]

    pw_idx = 0
    for st in merged_steps:
        if not st.get("executed"):
            continue
        action = str(st.get("action") or st.get("chosen") or "").strip()
        if not action:
            continue
        op = str(st.get("operation") or "click").lower()
        raw_inp = st.get("input_redacted")
        base_label = re.sub(r"\s+#\d+$", "", action)
        nth_match = re.search(r"\s+#(\d+)$", action)
        nth_idx = int(nth_match.group(1)) - 1 if nth_match else 0

        lines.append(f"    # Step {st['step']}: {op} -> {action}")
        if nth_match:
            target_expr = (
                f'page.locator("button, a, [role=button], input, select, textarea")'
                f'.filter(has_text=re.compile(r"^{re.escape(base_label)}$")).nth({nth_idx})'
            )
        else:
            target_expr = (
                f'page.get_by_label({base_label!r}).or_('
                f'page.get_by_placeholder({base_label!r})).or_('
                f'page.get_by_role("button", name={base_label!r})).or_('
                f'page.get_by_role("link", name={base_label!r})).or_('
                f'page.get_by_text({base_label!r})).first'
            )

        if op == ae.OP_FILL:
            if raw_inp == "[redacted]":
                pw_idx += 1
                env_name = "TEST_PASSWORD" if pw_idx == 1 else f"TEST_SECRET_{pw_idx}"
                lines.append(f'    {target_expr}.fill(os.environ.get({env_name!r}, ""))')
            else:
                lines.append(f"    {target_expr}.fill({str(raw_inp or '')!r})")
        elif op == ae.OP_SELECT:
            lines.append(f"    {target_expr}.select_option({str(raw_inp or '')!r})")
        elif op == ae.OP_TOGGLE:
            lines.append(f"    {target_expr}.check()")
        else:
            lines.append(f"    {target_expr}.click()")

    lines.append("")
    lines.append("    # Explicit assertions derived from the original goal (fail when state is absent)")
    lines.extend(_derive_goal_assertions(summary))
    lines.append("")
    return "\n".join(lines)


class ReporterAgent:
    """Persists site learning into SiteMemory and builds structured reports."""

    def persist_learning(self, site_memory, *, goal, audit_result, nav_result):
        """Store non-sensitive outcome & failure facts for future runs."""
        if site_memory is None or not getattr(site_memory, "enabled", False):
            return None

        verdict = audit_result.get("verdict", "UNVERIFIABLE")
        executed_actions = [
            t.get("action")
            for t in (nav_result.get("trajectory") or [])
            if t.get("executed")
        ]
        summary_key = f"goal:{abs(hash(goal)) % 1000000}"
        site_memory.remember(
            summary_key,
            {
                "goal": goal[:180],
                "verdict": verdict,
                "actions": executed_actions[:12],
                "final_url": nav_result.get("final_url", ""),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            kind=MEM_OUTCOME,
            confidence=(CONFIDENCE_CONFIRMED if verdict == "PASS" else CONFIDENCE_LIKELY),
            source_url=nav_result.get("final_url", ""),
        )

        for step in nav_result.get("trajectory") or []:
            if not step.get("executed") and step.get("error"):
                act = str(step.get("action") or "unknown")
                site_memory.remember(
                    f"fail:{act[:40]}",
                    {"action": act, "error": str(step.get("error"))[:180]},
                    kind=MEM_FAILURE_POINT,
                    confidence=CONFIDENCE_LIKELY,
                    source_url=nav_result.get("final_url", ""),
                )

        return site_memory.save()

    def build_summary(self, *, url, plan, nav_result, audit_result,
                      memory_path=None, snapshot=None):
        trajectory = nav_result.get("trajectory") or []
        executed = [t for t in trajectory if t.get("executed")]
        snap_summary = {}
        if isinstance(snapshot, dict):
            snap_summary = {
                "pages": [
                    {"url": p.get("url", ""), "title": p.get("title", "")}
                    for p in (snapshot.get("pages") or [])[:10]
                    if isinstance(p, dict)
                ],
                "discovered_controls": list(snapshot.get("discovered_controls") or [])[:50],
            }
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "url": url,
            "goal": plan.get("goal", ""),
            "subgoals": plan.get("subgoals") or [],
            "plan": {
                "goal": plan.get("goal", ""),
                "subgoals": plan.get("subgoals") or [],
                "alternative_goals": plan.get("alternative_goals") or [],
                "rationale": plan.get("rationale", ""),
                "source": plan.get("source", ""),
            },
            "verdict": audit_result.get("verdict", "UNVERIFIABLE"),
            "confidence": audit_result.get("confidence", 0.0),
            "explanation": audit_result.get("explanation", ""),
            "evidence": audit_result.get("evidence") or [],
            "issues_found": audit_result.get("issues_found") or [],
            "actions_executed": len(executed),
            "total_steps": len(trajectory),
            "steps": list(trajectory),
            "reflections": nav_result.get("reflections") or [],
            "final_url": nav_result.get("final_url", url),
            "final_title": nav_result.get("final_title", ""),
            "final_text": nav_result.get("final_text", ""),
            "final_elements": nav_result.get("final_elements") or [],
            "stopped_reason": nav_result.get("stopped_reason", ""),
            "llm_stats": nav_result.get("llm_stats") or {},
            "snapshot_summary": snap_summary,
            "memory_saved_to": memory_path,
        }

    def save_run_reports(self, summary, *, events=None, report_dir="reports", run_id=None):
        """Persist JSON, Markdown, and HTML reports for a completed run."""
        rid = _safe_run_id(run_id)
        os.makedirs(report_dir, exist_ok=True)
        payload = {
            **summary,
            "run_id": rid,
            "detailed_steps": _merge_step_records(summary, events),
        }
        json_path = os.path.join(report_dir, f"{rid}_report.json")
        md_path = os.path.join(report_dir, f"{rid}_report.md")
        html_path = os.path.join(report_dir, f"{rid}_report.html")
        py_path = os.path.join(report_dir, f"{rid}_playwright_test.py")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(render_markdown_report(summary, events, run_id=rid))
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(render_html_report(summary, events, run_id=rid))
        with open(py_path, "w", encoding="utf-8") as fh:
            fh.write(render_playwright_test(summary, events, run_id=rid))
        return {
            "run_id": rid,
            "json": json_path,
            "md": md_path,
            "html": html_path,
            "playwright": py_path,
        }
