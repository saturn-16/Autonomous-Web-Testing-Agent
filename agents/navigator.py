"""Agent 02 — Navigator with Button Analysis, Reflection, and Safety Controls.

At each step on a live Playwright Chromium page:
  1. Extracts EVERY clickable button, link, input, and select control.
  2. Emits the full button inventory with mechanical + semantic safety labels.
  3. Asks the LLM navigator to rank choices and supply inputs based on live DOM
     context and any self-reflection notes from prior failed/no-op steps.
  4. Validates grounding & safety (pausing for explicit user confirmation on
     destructive/irreversible actions unless explicitly approved).
  5. Executes the chosen action and reflects when an action fails or stalls.
"""

from __future__ import annotations

import json
import re

from playwright.async_api import async_playwright

import automation_engine as ae


DEFAULT_SELECTORS = (
    "button, a, [role='button'], [role='link'], input, select, textarea, [onclick]"
)


def _is_destructive_control(label, record, ai_safety_tag):
    """Identify genuinely destructive / financial-commit controls."""
    if ai_safety_tag == ae.SAFETY_DESTRUCTIVE:
        return True
    probe = " ".join(
        str((record or {}).get(k) or "")
        for k in ("name", "aria_label", "id", "value")
    ) + " " + str(label or "")
    low = probe.lower()
    destructive_terms = (
        "delete", "remove account", "wipe", "destroy", "cancel subscription",
        "close account", "place order", "complete order", "pay now", "purchase",
        "checkout", "buy now", "sign out", "log out", "logout",
    )
    return any(term in low for term in destructive_terms)


class NavigatorAgent:
    """Drives the live browser, analyzes every clickable button, and reflects."""

    def __init__(self, *, llm_config=None):
        self.llm_config = llm_config

    def reflect_on_failure(self, *, goal, url, action, reason, available_elements):
        """Stage 02 reflection: explain why a step failed and what to try next."""
        prompt = (
            "You are reflecting on a failed or unproductive web-testing action.\n"
            f"GOAL: {goal}\n"
            f"CURRENT URL: {url}\n"
            f"ACTION THAT FAILED/STALLED: {action!r}\n"
            f"WHY IT FAILED: {reason}\n"
            f"AVAILABLE CONTROLS NOW: {list(available_elements or [])[:25]}\n\n"
            "Write ONE concise sentence explaining why that happened and which control "
            "or input approach should be tried next instead."
        )
        try:
            text = ae._invoke_llm_chat(prompt, llm_config=self.llm_config)
            return " ".join(text.split())[:400]
        except Exception:
            return f"Previous attempt {action!r} did not advance ({reason}); choose a different grounded control."

    def _should_stop_check(self, *, goal, url, title, page_text, trajectory, subgoals):
        """Ask the Navigator whether the goal appears complete so the Auditor can check."""
        executed = [t for t in trajectory if t.get("executed")]
        if not executed:
            return False, ""
        prompt = (
            "Quick completion check — did the last action(s) reach the goal?\n"
            f"GOAL: {goal}\n"
            f"SUBGOALS: {subgoals}\n"
            f"RECENT EXECUTED STEPS: {json.dumps(executed[-6:], default=str)}\n"
            f"CURRENT URL: {url}\n"
            f"PAGE TITLE: {title}\n"
            f"PAGE TEXT PREVIEW: {(page_text or '')[:700]}\n\n"
            'Respond with ONLY JSON: {"goal_reached": true|false, "reason": "<short sentence>"}'
        )
        try:
            raw = ae._invoke_llm_chat(prompt, llm_config=self.llm_config)
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                return bool(data.get("goal_reached")), str(data.get("reason") or "")
        except Exception:
            pass
        return False, ""

    async def run(self, *, url, goal, subgoals=None, max_steps=15,
                  headless=False, safety_mode="interactive",
                  credentials=None, on_event=None, on_confirm=None,
                  memory_hints=None, cancel_check=None):
        """Run the perceive -> analyze buttons -> decide -> act -> reflect loop."""
        subgoals = list(subgoals or [goal])
        emit = on_event or (lambda evt: None)
        trajectory = []
        edge_weights = {}
        reflections = []
        recent_actions = []
        prev_obs = None
        prev_node = None
        prev_action = None
        stopped_reason = ""
        final_url = url
        final_title = ""
        final_text = ""
        final_elements = []

        # Safety policy:
        # - "confirm": strictly blocks every OP_SUBMIT / consequential control
        # - "interactive": asks user confirmation on destructive/commit controls
        # - "auto": allows benign testing actions, still protects sensitive/external
        policy_mode = "confirm" if safety_mode == "confirm" else "allow"
        safety_policy = ae.SafetyPolicy(mode=policy_mode)

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=headless,
                args=["--disable-blink-features=AutomationControlled"],
            )
            context = await browser.new_context(viewport={"width": 1280, "height": 720})
            page = await context.new_page()
            page.on("dialog", lambda d: ae.asyncio.ensure_future(d.dismiss()))

            try:
                emit({"type": "status", "agent": "navigator",
                      "message": f"Opening {url} in Chromium (headless={headless})..."})
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await ae.safe_wait_for_load(page)

                creds = credentials if isinstance(credentials, dict) else {}
                if creds.get("username") and creds.get("password"):
                    try:
                        pw_field = page.locator("input[type='password']").first
                        if await pw_field.count() > 0 and await pw_field.is_visible(timeout=1000):
                            user_field = page.locator(
                                "input[type='text'], input[type='email'], input:not([type])"
                            ).first
                            if await user_field.count() > 0:
                                await user_field.fill(str(creds["username"]))
                                await pw_field.fill(str(creds["password"]))
                                submit = page.locator(
                                    "button[type='submit'], input[type='submit']"
                                ).first
                                if await submit.count() > 0:
                                    await submit.click()
                                else:
                                    await pw_field.press("Enter")
                                await ae.safe_wait_for_load(page)
                                emit({"type": "status", "agent": "navigator",
                                      "message": "Authenticated with configured credentials."})
                    except Exception:
                        pass

                for step in range(1, max_steps + 1):
                    if cancel_check and cancel_check():
                        stopped_reason = "CANCELLED_BY_USER"
                        break

                    await ae.safe_wait_for_load(page)
                    current_url = page.url
                    try:
                        title = await page.title()
                    except Exception:
                        title = ""
                    ui_text, truncated = await page.evaluate(
                        """(limit) => {
                            const el = document.body;
                            if (!el) return ['', false];
                            const t = el.innerText || '';
                            if (t.length <= limit) return [t, false];
                            return [t.slice(0, limit), true];
                        }""",
                        ae.OBSERVATION_MAX_TEXT_CHARS,
                    )

                    discovery = await ae.extract_page_elements(
                        page, DEFAULT_SELECTORS, ae.ENABLE_MECHANICAL_EXTERNAL_DETECTION
                    )
                    options = discovery["options"]
                    records = discovery["records"]
                    hints = discovery["hints"]
                    disabled = discovery["disabled"]
                    agent_id_map = dict(discovery.get("option_to_agent_id") or {})
                    mech_tags = discovery["mechanical_safety_tags"]

                    obs = ae.PageObservation(
                        url=current_url, title=title, discovery=discovery,
                        page_text=ui_text or "",
                    )
                    if truncated:
                        obs.page_text_truncated = True
                    obs_diff = obs.diff_from(prev_obs)

                    final_url = current_url
                    final_title = title
                    final_text = ui_text or ""
                    final_elements = list(options)

                    # Check for CAPTCHA / access control barrier
                    barrier = ae.detect_access_control_barrier(obs)
                    if barrier:
                        stopped_reason = "BLOCKED_BY_ACCESS_CONTROL"
                        emit({"type": "barrier", "agent": "navigator", "step": step,
                              "reason": barrier, "url": current_url})
                        break

                    node_hash = ae.compute_node_hash(current_url, options)

                    # Detect if previous action changed nothing
                    if prev_node is not None and prev_action is not None:
                        if node_hash == prev_node and not obs_diff.get("url_changed"):
                            old_cost = edge_weights.get((prev_node, prev_action), 1)
                            edge_weights[(prev_node, prev_action)] = old_cost + ae.FUTILE_ACTION_PENALTY
                            note = self.reflect_on_failure(
                                goal=goal, url=current_url, action=prev_action,
                                reason="Page state and URL did not change after interacting.",
                                available_elements=options,
                            )
                            reflections.append(note)
                            emit({"type": "reflection", "agent": "navigator",
                                  "step": step, "action": prev_action, "note": note})
                        elif trajectory:
                            trajectory[-1]["state_changed"] = True
                            trajectory[-1]["url_after"] = current_url

                    prev_obs = obs
                    prev_node = node_hash

                    # Emit full inventory of EVERY clickable button/control analyzed
                    button_inventory = []
                    for opt in options:
                        rec = obs.record_for(opt) or {}
                        m_tag = mech_tags.get(opt, 0)
                        button_inventory.append({
                            "label": opt,
                            "role": rec.get("role") or rec.get("tag") or "control",
                            "type": rec.get("type") or "",
                            "disabled": opt in disabled,
                            "external": m_tag == ae.SAFETY_EXTERNAL_SITE,
                            "destructive_hint": _is_destructive_control(opt, rec, m_tag),
                        })

                    emit({
                        "type": "elements_analyzed",
                        "agent": "navigator",
                        "step": step,
                        "url": current_url,
                        "title": title,
                        "count": len(button_inventory),
                        "elements": button_inventory,
                    })

                    safe_options = [o for o in options if o not in disabled]
                    if not safe_options:
                        stopped_reason = "NO_ACTIONABLE_CONTROLS"
                        break

                    # Check completion only if the most recent executed step actually changed state
                    last_exec = next((t for t in reversed(trajectory) if t.get("executed")), None)
                    if step > 1 and last_exec and last_exec.get("state_changed"):
                        done, done_reason = self._should_stop_check(
                            goal=goal, url=current_url, title=title,
                            page_text=ui_text, trajectory=trajectory, subgoals=subgoals,
                        )
                        if done:
                            stopped_reason = "NAVIGATOR_GOAL_REACHED"
                            emit({"type": "status", "agent": "navigator",
                                  "step": step, "message": f"Goal reached: {done_reason}"})
                            break

                    # Build prompt context including reflections and memory hints
                    goal_with_context = goal
                    if reflections:
                        goal_with_context += (
                            "\nSELF-REFLECTION FROM PREVIOUS ATTEMPTS: "
                            + " | ".join(reflections[-2:])
                        )
                    if memory_hints and memory_hints.get("outcomes"):
                        goal_with_context += (
                            "\nPAST SITE MEMORY: "
                            + json.dumps(memory_hints["outcomes"][:2], default=str)
                        )

                    decision = ae.ask_ai_navigator(
                        safe_options,
                        goal_with_context,
                        recent_actions,
                        page_url=current_url,
                        page_title=title,
                        page_text_snippet=(ui_text or "")[:420],
                        step_index=step,
                        max_steps=max_steps,
                        mechanical_safety_tags=mech_tags,
                        disabled_elements=disabled,
                        observation=obs,
                        observation_diff=obs_diff,
                        llm_config=self.llm_config,
                    )

                    # Apply AI ranking + safety penalties + history costs
                    ai_tags = (decision or {}).get("safety_tags") or {}
                    ai_inputs = (decision or {}).get("action_inputs") or {}
                    ranked = []
                    if decision:
                        if decision.get("best_choice") in safe_options:
                            ranked.append(decision["best_choice"])
                        for b in decision.get("ranked_backup") or []:
                            if b in safe_options and b not in ranked:
                                ranked.append(b)
                    for opt in safe_options:
                        if opt not in ranked:
                            ranked.append(opt)

                    def _score(opt):
                        base = ranked.index(opt) + 1 if opt in ranked else 10
                        m_tag = mech_tags.get(opt, 0)
                        a_tag = ai_tags.get(opt, 0) if isinstance(ai_tags, dict) else 0
                        if m_tag == ae.SAFETY_EXTERNAL_SITE:
                            base += ae.COST_FOR_SAFETY_EXTERNAL
                        elif a_tag == ae.SAFETY_DESTRUCTIVE and base > 1:
                            base += ae.COST_FOR_SAFETY_DESTRUCTIVE
                        base += edge_weights.get((node_hash, opt), 0)
                        return base

                    candidates = [o for o in safe_options if _score(o) < 999]
                    if not candidates:
                        stopped_reason = "GRAPH_COMPLETELY_EXHAUSTED"
                        break

                    chosen = min(candidates, key=_score)
                    reasoning = (decision or {}).get("reasoning") or "Selected lowest-cost grounded control."

                    emit({
                        "type": "ai_decision",
                        "agent": "navigator",
                        "step": step,
                        "chosen": chosen,
                        "reasoning": reasoning,
                        "ranked_top": candidates[:5],
                        "input_supplied": (
                            "[redacted]" if (obs.record_for(chosen) or {}).get("sensitive")
                            else ai_inputs.get(chosen, "")
                        ),
                    })

                    target_record = obs.record_for(chosen)
                    operation = ae.operation_for_record(target_record)
                    req_input = None
                    if operation in ae._INPUT_OPERATIONS:
                        req_input = ai_inputs.get(chosen)
                        if req_input is None and operation == ae.OP_SELECT:
                            req_input = ae.resolve_goal_stated_option(
                                (target_record or {}).get("options"), [goal] + list(subgoals)
                            )

                    intent = ae.ActionIntent(
                        operation=operation,
                        target_name=chosen,
                        target_agent_id=agent_id_map.get(chosen),
                        observation_id=obs.observation_id,
                        required_input=req_input,
                        provenance="grounded_agent_id",
                        record=target_record or {},
                        source="model",
                    )

                    # Safety check
                    dest_check = _is_destructive_control(
                        chosen, target_record,
                        ai_tags.get(chosen, 0) if isinstance(ai_tags, dict) else mech_tags.get(chosen, 0),
                    )
                    if safety_mode == "readonly" and operation != ae.OP_NAVIGATE:
                        edge_weights[(node_hash, chosen)] = 999
                        continue

                    needs_confirm = (
                        (safety_mode == "confirm" and safety_policy.is_consequential(intent))
                        or (safety_mode == "interactive" and dest_check)
                    )
                    if needs_confirm and not safety_policy.has_grant(operation, chosen):
                        approved = False
                        if on_confirm is not None:
                            approved = await on_confirm({
                                "step": step,
                                "action": chosen,
                                "operation": operation,
                                "url": current_url,
                                "reasoning": reasoning,
                            })
                        if approved:
                            safety_policy.grant(operation, chosen)
                        else:
                            stopped_reason = "STOPPED_AWAITING_CONFIRMATION"
                            emit({"type": "safety_stop", "agent": "navigator",
                                  "step": step, "action": chosen, "url": current_url})
                            break

                    ground_code = ae.validate_action_grounding(
                        intent, obs, policy=ae.SafetyPolicy(mode="allow")
                    )
                    if ground_code != ae.GROUND_OK:
                        reason = ae.grounding_message(ground_code, intent)
                        edge_weights[(node_hash, chosen)] = 999
                        note = self.reflect_on_failure(
                            goal=goal, url=current_url, action=chosen,
                            reason=reason, available_elements=safe_options,
                        )
                        reflections.append(note)
                        trajectory.append({
                            "step": step, "action": chosen, "operation": operation,
                            "executed": False, "error": reason, "reflection": note,
                        })
                        emit({"type": "reflection", "agent": "navigator",
                              "step": step, "action": chosen, "note": note})
                        prev_action = None
                        continue

                    locator, _ = await ae.build_locator_for_edge(
                        page, chosen, hints, agent_ids=agent_id_map
                    )
                    try:
                        outcome = await ae.execute_action(page, locator, intent)
                        edge_weights[(node_hash, chosen)] = edge_weights.get((node_hash, chosen), 1) + 2
                        recent_actions.append(chosen)
                        prev_action = chosen
                        rec = {
                            "step": step,
                            "action": chosen,
                            "operation": operation,
                            "input_redacted": (
                                "[redacted]" if (target_record or {}).get("sensitive")
                                else str(req_input or "")
                            ),
                            "outcome": outcome,
                            "executed": True,
                            "reasoning": reasoning,
                            "url_after": page.url,
                            "state_changed": False,
                        }
                        trajectory.append(rec)
                        emit({"type": "action_executed", "agent": "navigator", **rec})
                    except Exception as exc:
                        edge_weights[(node_hash, chosen)] = 999
                        err_msg = f"{type(exc).__name__}: {exc}"
                        note = self.reflect_on_failure(
                            goal=goal, url=current_url, action=chosen,
                            reason=err_msg, available_elements=safe_options,
                        )
                        reflections.append(note)
                        trajectory.append({
                            "step": step, "action": chosen, "operation": operation,
                            "executed": False, "error": err_msg, "reflection": note,
                        })
                        emit({"type": "reflection", "agent": "navigator",
                              "step": step, "action": chosen, "note": note})
                        prev_action = None

                # Final observation after loop
                await ae.safe_wait_for_load(page)
                final_url = page.url
                try:
                    final_title = await page.title()
                    final_text = await page.evaluate(
                        "() => document.body ? document.body.innerText.slice(0, 2000) : ''"
                    )
                    fin_disc = await ae.extract_page_elements(
                        page, DEFAULT_SELECTORS, ae.ENABLE_MECHANICAL_EXTERNAL_DETECTION
                    )
                    final_elements = fin_disc.get("options") or []
                except Exception:
                    pass
                if not stopped_reason:
                    stopped_reason = "MAX_DEPTH_EXHAUSTED"
            finally:
                await browser.close()

        return {
            "stopped_reason": stopped_reason,
            "trajectory": trajectory,
            "reflections": reflections,
            "final_url": final_url,
            "final_title": final_title,
            "final_text": final_text,
            "final_elements": final_elements,
        }
