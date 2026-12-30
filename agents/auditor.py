"""Agent 03 — Independent Auditor.

Performs a second, independent LLM reasoning pass over the final DOM, URL,
and executed action trajectory to verify whether the goal was genuinely met.
"""

from __future__ import annotations

import json
import re

import automation_engine as ae


VALID_VERDICTS = ("PASS", "FAIL", "UNVERIFIABLE", "BLOCKED")


from agents.navigator import _parse_cart_workflow


def _extract_json_object(text):
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    raw = match.group(0)
    for candidate in (raw, ae._repair_json_text(raw)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _find_deterministic_goal_gaps(goal, executed, final_url, final_text):
    """Return concrete, undeniably missing milestones when a goal fails deterministic checks."""
    gaps = []
    req_adds, wants_remove, req_removes, wants_place_order = _parse_cart_workflow(goal)
    actions = [str(t.get("action") or "").lower() for t in (executed or ())]
    low_url = str(final_url or "").lower()
    low_text = str(final_text or "").lower()

    if req_adds >= 2:
        add_cnt = sum(
            1 for a in actions
            if re.match(r"^(add to cart|add to bag|add to basket)\b", a)
        )
        if add_cnt < req_adds:
            gaps.append(f"Goal requested adding {req_adds} items, but only {add_cnt} add action(s) executed.")

    if wants_remove:
        rem_cnt = sum(1 for a in actions if re.match(r"^(remove|delete)\b", a))
        if rem_cnt < req_removes:
            gaps.append("Goal required removing an item from the cart, but no remove action was executed.")

    if wants_place_order:
        finished = any(
            k in a for a in actions for k in ("finish", "place order", "complete")
        ) or ("complete" in low_url) or any(
            phrase in low_text for phrase in ("thank you for your order", "order has been dispatched", "order confirmed", "order placed")
        )
        if not finished:
            gaps.append("Goal requested placing the order, but order confirmation / Finish step was not completed.")

    # Check explicit quoted phrases or multi-word entity names (excluding leading action verbs)
    named_targets = []
    for q in re.findall(r'["\']([^"\']{3,60})["\']', str(goal or "")):
        named_targets.append(q.strip())
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9-]*(?:\s+(?:[A-Z][A-Za-z0-9-]*|T-Shirt|t-shirt)){1,5})\b", str(goal or "")):
        cand = m.group(1).strip()
        words = cand.split()
        while words and words[0].lower() in (
            "open", "click", "add", "remove", "verify", "go", "log",
            "sign", "place", "enter", "fill", "select", "check", "test",
        ):
            words.pop(0)
        cand_clean = " ".join(words)
        if len(words) >= 2 and cand_clean.lower() not in ("open menu", "add to cart", "first name", "last name", "postal code"):
            named_targets.append(cand_clean)
    if named_targets:
        combined_actions = " ".join(actions)
        for target in named_targets[:2]:
            tokens = [t for t in re.findall(r"[a-z0-9]{3,}", target.lower()) if t not in ("sauce", "labs")]
            if tokens and not all(t in combined_actions or t in low_text for t in tokens):
                gaps.append(f"Requested target '{target}' from the goal was not confirmed in executed actions or final page.")
    return gaps


class AuditorAgent:
    """Independently evaluates whether observed evidence satisfies the goal."""

    def __init__(self, *, llm_config=None):
        self.llm_config = llm_config

    def audit(self, *, goal, trajectory, final_url, final_title,
              final_text, final_elements, stopped_reason="",
              explicit_evidence_result=None):
        """Return structured audit verdict over observed trajectory and final page."""
        executed = [t for t in (trajectory or []) if t.get("executed")]
        traj_summary = [
            {
                "step": t.get("step"),
                "action": t.get("action"),
                "operation": t.get("operation"),
                "input": t.get("input_redacted", ""),
                "url_after": t.get("url_after", ""),
                "state_changed": bool(t.get("state_changed")),
                "error": t.get("error", ""),
            }
            for t in (trajectory or [])
        ]

        # Hard mechanical guard: if explicit config evidence failed or contradicted,
        # or if halted by safety/access-control, preserve that truth.
        if stopped_reason == "STOPPED_NEEDS_CREDENTIALS":
            return {
                "verdict": "BLOCKED",
                "confidence": 1.0,
                "evidence": [f"Halted cleanly at boundary: {stopped_reason}"],
                "issues_found": [
                    "Login form requires valid credentials (username/password) that were not supplied or accepted."
                ],
                "explanation": (
                    "Execution stopped cleanly instead of looping on the login screen; "
                    "supply valid credentials (or include them in the run form) to proceed."
                ),
            }

        if stopped_reason in (
            "STOPPED_AWAITING_CONFIRMATION",
            "BLOCKED_BY_ACCESS_CONTROL",
            "BLOCKED_EXTERNAL_REDIRECT",
            "BLOCKED_BY_PROTECTED_OVERLAY",
            "BLOCKED_BY_UNSUPPORTED_BOUNDARY",
            "BLOCKED_BY_LLM_ERROR",
        ):
            return {
                "verdict": "BLOCKED",
                "confidence": 1.0,
                "evidence": [f"Halted at boundary: {stopped_reason}"],
                "issues_found": [f"Run stopped cleanly before completion ({stopped_reason})."],
                "explanation": f"Execution stopped at {stopped_reason}; nothing unsafe committed.",
            }

        if explicit_evidence_result and explicit_evidence_result.get("contradicted"):
            return {
                "verdict": "FAIL",
                "confidence": 1.0,
                "evidence": [],
                "issues_found": list(explicit_evidence_result.get("contradicted") or []),
                "explanation": "Configured evidence rules reported a contradiction.",
            }

        prompt = (
            "You are Agent 03 (Independent QA Auditor). Your job is to verify HONESTLY "
            "whether the autonomous agent actually achieved the goal.\n"
            "Do NOT trust unverified banners or footer text unless the action trajectory "
            "shows real actions that produced the result.\n\n"
            f"OBJECTIVE: {goal}\n\n"
            f"EXECUTED TRAJECTORY ({len(executed)} executed action(s)):\n"
            f"{json.dumps(traj_summary[-25:], indent=2)}\n\n"
            f"FINAL PAGE URL: {final_url}\n"
            f"FINAL PAGE TITLE: {final_title}\n"
            f"FINAL VISIBLE CONTROLS: {list(final_elements or [])[:30]}\n"
            f"FINAL PAGE TEXT SNIPPET:\n{(final_text or '')[:1200]}\n\n"
            f"STOP REASON: {stopped_reason or 'completed'}\n\n"
            "Decide one verdict:\n"
            "- PASS: The trajectory and final page clearly show the goal was completed "
            "(if the goal requires interacting/searching/navigating, at least one action must show state_changed=true; "
            "note that if the goal only asks to open cart and checkout without placing an order, arriving on the checkout page with the requested item added counts as PASS).\n"
            "- FAIL: The goal was not achieved, an error appeared, or actions contradicted the goal.\n"
            "- UNVERIFIABLE: Not enough observable evidence to confirm success or failure.\n"
            "- BLOCKED: Stopped by login/CAPTCHA/missing confirmation.\n\n"
            "Respond with ONLY a raw JSON object:\n"
            '{"verdict": "PASS|FAIL|UNVERIFIABLE|BLOCKED", '
            '"confidence": 0.85, '
            '"evidence": ["<observed proof 1>"], '
            '"issues_found": ["<any bug, broken flow, or warning>"], '
            '"explanation": "<one concise paragraph>"}'
        )

        try:
            raw = ae._invoke_llm_chat(prompt, llm_config=self.llm_config)
            parsed = _extract_json_object(raw)
        except Exception as exc:
            parsed = None
            err = f"{type(exc).__name__}: {exc}"
        else:
            err = ""

        if parsed:
            verdict = str(parsed.get("verdict") or "UNVERIFIABLE").strip().upper()
            if verdict not in VALID_VERDICTS:
                verdict = "UNVERIFIABLE"
            try:
                conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
            except (TypeError, ValueError):
                conf = 0.5
            issues = [str(i) for i in (parsed.get("issues_found") or []) if str(i).strip()]
            explanation = str(parsed.get("explanation") or "").strip()
            evidence = [str(e) for e in (parsed.get("evidence") or []) if str(e).strip()]

            if verdict == "PASS":
                gaps = _find_deterministic_goal_gaps(goal, executed, final_url, final_text)
                if gaps:
                    verdict = "FAIL"
                    conf = 0.9
                    issues = issues + [g for g in gaps if g not in issues]
                    explanation = gaps[0] + (f" ({explanation})" if explanation else "")

            return {
                "verdict": verdict,
                "confidence": round(conf, 2),
                "evidence": evidence,
                "issues_found": issues,
                "explanation": explanation,
            }

        # Fallback if auditor model call failed
        if explicit_evidence_result and explicit_evidence_result.get("passed"):
            return {
                "verdict": "PASS",
                "confidence": 0.8,
                "evidence": list(explicit_evidence_result.get("matched") or []),
                "issues_found": [],
                "explanation": "Configured evidence rules passed.",
            }
        return {
            "verdict": "UNVERIFIABLE",
            "confidence": 0.0,
            "evidence": [],
            "issues_found": [f"Auditor could not parse verdict ({err})."] if err else [],
            "explanation": "Auditor fallback: insufficient parsed confirmation.",
        }
