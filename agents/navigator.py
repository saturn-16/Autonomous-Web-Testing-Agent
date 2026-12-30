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

import asyncio
import base64
import json
import os
import re
from urllib.parse import urlparse

from playwright.async_api import async_playwright

import automation_engine as ae


DEFAULT_SELECTORS = (
    "button, a, [role='button'], [role='link'], input, select, textarea, [onclick]"
)

_LOGIN_ERROR_RE = re.compile(
    r"(username is required|password is required|invalid credentials|do not match|"
    r"incorrect username|incorrect password|login failed|please log in|"
    r"sign in to continue|authentication required)",
    re.IGNORECASE,
)


def _has_password_form(records):
    """Return True if extracted page records contain an input[type=password] field."""
    for rec in (records or []):
        if isinstance(rec, dict) and str(rec.get("type") or "").lower() == "password":
            return True
    return False


def _extract_login_error_line(text):
    """Return the first line matching a login failure/error banner, if any."""
    for line in str(text or "").splitlines():
        clean = line.strip()
        if clean and _LOGIN_ERROR_RE.search(clean):
            return clean[:180]
    return ""


async def _update_showcase_hud(page, title, detail="", *, headless=True):
    """Render a non-intrusive floating status HUD in headed demo mode.

    Attached to documentElement (outside body) so body.innerText extraction and
    DOM control discovery remain completely unaffected.
    """
    if headless:
        return
    try:
        await page.evaluate(
            """([title, detail]) => {
                let hud = document.getElementById('__autonomous_qa_hud__');
                if (!hud) {
                    hud = document.createElement('div');
                    hud.id = '__autonomous_qa_hud__';
                    hud.setAttribute('aria-hidden', 'true');
                    hud.style.cssText = [
                        'position:fixed',
                        'right:16px',
                        'bottom:16px',
                        'z-index:2147483647',
                        'max-width:380px',
                        'padding:10px 14px',
                        'border-radius:10px',
                        'background:rgba(13,17,23,0.92)',
                        'color:#e6edf3',
                        'border:1px solid #3fb950',
                        'box-shadow:0 8px 24px rgba(0,0,0,0.45)',
                        'font-family:system-ui,-apple-system,Segoe UI,sans-serif',
                        'font-size:12px',
                        'line-height:1.4',
                        'pointer-events:none',
                    ].join(';');
                    document.documentElement.appendChild(hud);
                }
                hud.replaceChildren();
                const strong = document.createElement('div');
                strong.style.cssText = 'font-weight:700;color:#58a6ff;margin-bottom:2px;';
                strong.textContent = title || 'Autonomous QA Agent';
                hud.appendChild(strong);
                if (detail) {
                    const sub = document.createElement('div');
                    sub.style.cssText = 'color:#c9d1d9;word-break:break-word;';
                    sub.textContent = detail;
                    hud.appendChild(sub);
                }
            }""",
            [str(title or ""), str(detail or "")],
        )
    except Exception:
        pass


async def _capture_live_frame(page, emit, url, caption, *, headless=True):
    """Capture a live JPEG viewport snapshot for the Web UI viewer."""
    if headless or emit is None:
        return
    try:
        raw = await page.screenshot(type="jpeg", quality=75)
        b64 = base64.b64encode(raw).decode("ascii")
        emit({
            "type": "browser_frame",
            "agent": "navigator",
            "url": url or getattr(page, "url", "") or "",
            "caption": str(caption or ""),
            "image": f"data:image/jpeg;base64,{b64}",
        })
    except Exception:
        pass


async def _hover_and_highlight_choice(page, locator, chosen, reasoning, *, headless=True, emit=None):
    """Visibly scroll to, outline, render cursor pointer, and hover over the final chosen control."""
    if headless or locator is None:
        return
    try:
        await _update_showcase_hud(
            page,
            f"Hovering Final Choice: {chosen}",
            (reasoning or "")[:140],
            headless=headless,
        )
        await locator.scroll_into_view_if_needed(timeout=2000)
        await locator.evaluate(
            """(el) => {
                el.dataset.qaPrevOutline = el.style.outline || '';
                el.dataset.qaPrevShadow = el.style.boxShadow || '';
                el.dataset.qaPrevTransition = el.style.transition || '';
                el.style.transition = 'outline 0.15s ease, box-shadow 0.15s ease';
                el.style.outline = '3px solid #3fb950';
                el.style.boxShadow = '0 0 0 4px rgba(63, 185, 80, 0.35), 0 0 18px rgba(88, 166, 255, 0.55)';
                const rect = el.getBoundingClientRect();
                let ptr = document.getElementById('__autonomous_qa_cursor__');
                if (!ptr) {
                    ptr = document.createElement('div');
                    ptr.id = '__autonomous_qa_cursor__';
                    ptr.setAttribute('aria-hidden', 'true');
                    ptr.style.cssText = 'position:fixed;z-index:2147483647;pointer-events:none;transition:left 0.15s ease,top 0.15s ease;';
                    ptr.innerHTML = '<svg width="24" height="24" viewBox="0 0 24 24" style="filter:drop-shadow(0 2px 4px rgba(0,0,0,0.65))"><path d="M4 2 L20 12 L13 14 L10 21 Z" fill="#22c55e" stroke="#ffffff" stroke-width="1.8"/></svg>';
                    document.documentElement.appendChild(ptr);
                }
                ptr.style.left = Math.max(4, Math.round(rect.left + rect.width * 0.55)) + 'px';
                ptr.style.top = Math.max(4, Math.round(rect.top + rect.height * 0.55)) + 'px';
            }"""
        )
        await locator.hover(timeout=2500)
        await _capture_live_frame(
            page,
            emit,
            getattr(page, "url", ""),
            f"Hovering over smart choice: {chosen}",
            headless=headless,
        )
        await asyncio.sleep(0.55)
    except Exception:
        pass


async def _clear_highlight_choice(locator, page=None, *, headless=True):
    """Restore element styling and remove the visual hover cursor."""
    if headless or locator is None:
        return
    try:
        await locator.evaluate(
            """(el) => {
                if ('qaPrevOutline' in el.dataset) {
                    el.style.outline = el.dataset.qaPrevOutline;
                    el.style.boxShadow = el.dataset.qaPrevShadow || '';
                    el.style.transition = el.dataset.qaPrevTransition || '';
                    delete el.dataset.qaPrevOutline;
                    delete el.dataset.qaPrevShadow;
                    delete el.dataset.qaPrevTransition;
                }
                const ptr = document.getElementById('__autonomous_qa_cursor__');
                if (ptr) ptr.remove();
            }"""
        )
    except Exception:
        pass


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


def _origin_of(url):
    """Return (scheme, netloc) for http/https URLs, else None."""
    try:
        parsed = urlparse(str(url or ""))
        if parsed.scheme in ("http", "https") and parsed.netloc:
            return (parsed.scheme.lower(), parsed.netloc.lower())
    except Exception:
        pass
    return None


def _is_protected_overlay(obs):
    """Return True if an active modal/overlay looks like confirmation/consent that must not be auto-dismissed."""
    occluded = (obs.discovery or {}).get("occluded") or {}
    if not occluded:
        return False
    protected_re = re.compile(
        r"(confirm|confirmation|consent|terms|privacy|cannot be dismissed|must not|"
        r"protected|delete|irreversible|security check|verify|payment)",
        re.IGNORECASE,
    )
    for blocker_desc in occluded.values():
        if protected_re.search(str(blocker_desc or "")):
            return True
    return False


_WORD_COUNTS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def _parse_cart_workflow(goal):
    """Parse multi-item add count, cart removal intent, and order-completion intent."""
    low = str(goal or "").lower()
    requested_add_count = 1
    m_add = re.search(
        r"\b(?:add|put|select|pick|buy)\s+(one|two|three|four|five|\d+)\b"
        r"|\b(one|two|three|four|five|\d+)\s+(?:items?|products?|shirts?|bags?|things?)\b",
        low,
    )
    if m_add:
        tok = (m_add.group(1) or m_add.group(2) or "").strip()
        if tok.isdigit():
            requested_add_count = max(1, int(tok))
        elif tok in _WORD_COUNTS:
            requested_add_count = _WORD_COUNTS[tok]

    wants_cart_remove = bool(re.search(
        r"\b(?:remove|delete|drop|take\s+out)\b.*\b(?:one|1|two|2|item|items|product|products|cart|bag)\b"
        r"|\b(?:one|1|an)\s+(?:item|product)\s+(?:from|in)\s+(?:the\s+)?cart\b",
        low,
    ))
    requested_remove_count = 0
    if wants_cart_remove:
        requested_remove_count = 1
        m_rem = re.search(r"\b(?:remove|delete|drop)\s+(one|two|three|\d+)\b", low)
        if m_rem:
            rtok = m_rem.group(1).strip()
            if rtok.isdigit():
                requested_remove_count = max(1, int(rtok))
            elif rtok in _WORD_COUNTS:
                requested_remove_count = _WORD_COUNTS[rtok]

    wants_place_order = bool(
        any(k in low for k in ("place order", "place the order", "complete order", "finish order", "finish checkout", "order place"))
        or ("order" in low and any(v in low for v in ("place", "complete", "finish", "submit")))
    )
    return requested_add_count, wants_cart_remove, requested_remove_count, wants_place_order


def _extract_cart_count(options, page_text=""):
    """Extract numeric shopping-cart count from visible cart controls/text if present."""
    for o in (options or ()):
        low = str(o or "").lower()
        if "cart, empty" in low:
            return 0
        m = re.search(r"\bcart[,\s\(]*(\d+)\b", low)
        if m:
            return int(m.group(1))
    m_txt = re.search(r"\bcart,\s*(\d+)\s*item", str(page_text or "").lower())
    if m_txt:
        return int(m_txt.group(1))
    return None


def _default_checkout_input(chosen, target_record):
    """Return safe dummy test input for non-sensitive checkout form fields when omitted."""
    if (target_record or {}).get("sensitive"):
        return None
    low = " ".join(
        str((target_record or {}).get(k) or "")
        for k in ("name", "aria_label", "placeholder", "id")
    ).lower() + " " + str(chosen or "").lower()
    if any(k in low for k in ("password", "passcode", "secret", "token", "pin", "cvv", "card")):
        return None
    if "first" in low:
        return "Jane"
    if "last" in low:
        return "Doe"
    if "zip" in low or "postal" in low or "postcode" in low:
        return "94107"
    if "email" in low:
        return "qa@example.test"
    if "phone" in low:
        return "5550100"
    if "city" in low:
        return "San Francisco"
    if "address" in low or "street" in low:
        return "123 Test St"
    return None


def prune_candidate_options(
    safe_options,
    obs,
    *,
    goal="",
    goal_tokens=None,
    item_tokens=None,
    has_named_item_match=False,
    on_cart_page=False,
    on_checkout_page=False,
    item_added_to_cart=False,
    all_items_added=False,
    wants_multiple_items=False,
    wants_cart_remove=False,
    needs_cart_remove_now=False,
    filled_controls=None,
    ambiguous_labels=None,
    mech_tags=None,
    max_candidates=12,
):
    """Reduce large option inventories down to the highest-signal candidates for small local LLMs."""
    safe_list = list(safe_options or [])
    if len(safe_list) <= max_candidates:
        return safe_list

    goal_tokens = set(goal_tokens or ())
    item_tokens = set(item_tokens or ())
    filled_controls = set(filled_controls or ())
    ambiguous_labels = set(ambiguous_labels or ())
    mech_tags = dict(mech_tags or {})
    low_goal = str(goal or "").lower()

    def _candidate_rank(opt):
        low_opt = opt.lower()
        opt_tokens = set(re.findall(r"[a-z0-9]{3,}", low_opt))
        score = 0.0
        if obs is not None and (
            opt in ambiguous_labels
            or obs.status_of(opt) in (ae.OBS_AMBIGUOUS, ae.OBS_HIDDEN, ae.OBS_OBSCURED)
        ):
            score += 500.0
        if mech_tags.get(opt) == ae.SAFETY_EXTERNAL_SITE:
            score += 400.0
        rec = obs.record_for(opt) if obs is not None else None
        if _is_destructive_control(opt, rec, mech_tags.get(opt, 0)):
            checkout_wanted = any(w in low_goal for w in ("checkout", "order", "buy", "pay", "purchase"))
            dest_wanted = (
                (checkout_wanted and any(w in low_opt for w in ("checkout", "finish", "place order", "complete")))
                or any(k in low_goal and k in low_opt for k in ("remove", "delete", "logout", "sign out"))
            )
            if not dest_wanted:
                score += 350.0
        overlap = len(goal_tokens & opt_tokens)
        score -= min(24.0, overlap * 6.0)
        if has_named_item_match and not (item_tokens & opt_tokens) and re.match(r"^(add to cart|add to bag|add|select|buy)\s+#\d+$", low_opt):
            score += 60.0
        if wants_multiple_items and not all_items_added and not has_named_item_match and re.match(r"^(add to cart|add to bag|add to basket)\b", low_opt):
            score -= 10.0
        if (all_items_added or (item_added_to_cart and not wants_multiple_items)) and re.match(r"^(add to cart|add to bag|add to basket)\b", low_opt):
            score += 120.0
        if needs_cart_remove_now and low_opt.startswith("remove"):
            score -= 25.0
        elif not needs_cart_remove_now and low_opt.startswith("remove"):
            score += 120.0
        if on_cart_page and "checkout" in low_opt:
            score += 100.0 if needs_cart_remove_now else -15.0
        if on_checkout_page and (
            ae.operation_for_record(rec) in ae._INPUT_OPERATIONS
            and opt not in filled_controls
            or low_opt in ("continue", "finish", "place order", "complete")
        ):
            score -= 15.0
        if opt in filled_controls:
            score += 40.0
        if ae.operation_for_record(rec) in ae._INPUT_OPERATIONS and opt not in filled_controls:
            score -= 5.0
        if any(k in low_opt for k in ("cart", "login", "submit", "search", "dismiss")):
            score -= 4.0
        return score

    ranked = sorted(range(len(safe_list)), key=lambda i: (_candidate_rank(safe_list[i]), i))
    keep_indices = sorted(ranked[:max_candidates])
    return [safe_list[i] for i in keep_indices]


def _build_ref_map(options):
    """Map compact stable IDs (@e1, @e2, ...) to option strings."""
    return {f"@e{i}": opt for i, opt in enumerate(options or [], start=1)}


def _build_llm_observation(obs, pruned_options, all_safe_options):
    """Create a shallow observation view capped to pruned candidates without mutating obs."""
    if obs is None or len(pruned_options) >= len(all_safe_options):
        return obs
    keep = set(pruned_options)
    disc = dict(obs.discovery or {})
    disc["options"] = list(pruned_options)
    disc["by_option"] = {k: v for k, v in (disc.get("by_option") or {}).items() if k in keep}
    disc["option_index"] = {k: v for k, v in (disc.get("option_index") or {}).items() if k in keep}
    disc["element_overflow"] = int(disc.get("element_overflow") or 0) + max(0, len(all_safe_options) - len(pruned_options))
    return ae.PageObservation(
        url=obs.url,
        title=obs.title,
        discovery=disc,
        page_text=obs.page_text,
    )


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

    def _should_stop_check(self, *, goal, url, title, page_text, trajectory, subgoals,
                           cart_adds_done=0, max_cart_count_seen=0, cart_removes_done=0):
        """Ask the Navigator whether the goal appears complete so the Auditor can check."""
        executed = [t for t in trajectory if t.get("executed")]
        if not executed:
            return False, ""
        req_adds, wants_remove, req_removes, wants_place_order = _parse_cart_workflow(goal)
        goal_low = str(goal or "").lower()
        actions_low = " ".join(str(t.get("action") or "").lower() for t in executed)
        add_exec_count = sum(
            1 for t in executed
            if re.match(r"^(add to cart|add to bag|add to basket)\b", str(t.get("action") or "").lower())
        )
        if req_adds >= 2 and max(cart_adds_done, max_cart_count_seen, add_exec_count) < req_adds:
            return False, ""
        if wants_remove and max(cart_removes_done, sum(1 for t in executed if str(t.get("action") or "").lower().startswith("remove"))) < req_removes:
            return False, ""
        if ("checkout" in goal_low or wants_place_order):
            if "checkout" not in actions_low and "checkout" not in str(url or "").lower():
                return False, ""
            if wants_place_order and not (
                "finish" in actions_low
                or "place order" in actions_low
                or "complete" in str(url or "").lower()
            ):
                return False, ""
        if wants_place_order and (
            "complete" in str(url or "").lower()
            or "thank you for your order" in str(page_text or "").lower()
        ):
            return True, "Order confirmation reached after completing all requested workflow steps."
        prompt = (
            "Quick completion check — did the last action(s) reach EVERY part of the goal?\n"
            "Do NOT return true if remaining goal steps (like Checkout, filling a form, or Finish) have not yet been executed.\n"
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
                  memory_hints=None, cancel_check=None,
                  block_external_navigations=True, stream_frames=False):
        """Run the perceive -> analyze buttons -> decide -> act -> reflect loop."""
        subgoals = list(subgoals or [goal])
        emit = on_event or (lambda evt: None)
        visual_headless = bool(headless) and not bool(stream_frames)
        trajectory = []
        edge_weights = {}
        visited_nodes = {}
        transition_counts = {}
        node_action_counts = {}
        last_node_out = {}
        oscillation_hits = 0
        login_error_seen = False
        last_login_error = ""
        missing_input_retries = 0
        filled_controls = set()
        last_outgoing_filled_count = {}
        ambiguous_labels = set()
        item_added_to_cart = False
        (
            requested_add_count,
            wants_cart_remove,
            requested_remove_count,
            wants_place_order,
        ) = _parse_cart_workflow(goal)
        wants_multiple_items = requested_add_count >= 2 or bool(re.search(
            r"\b(multiple|all|several)\s+(items?|products?|shirts?|bags?)\b",
            str(goal or "").lower(),
        ))
        cart_adds_done = 0
        cart_removes_done = 0
        max_cart_count_seen = 0
        llm_success_count = 0
        llm_failure_count = 0
        last_llm_error = ""
        reflections = []
        recent_actions = []
        prev_obs = None
        prev_node = None
        prev_action = None
        prev_operation = None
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

        launch_args = ["--disable-blink-features=AutomationControlled"]
        if os.path.exists("/.dockerenv") or os.environ.get("FORCE_HEADLESS", "").strip().lower() in ("1", "true", "yes"):
            launch_args.extend(["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=headless,
                args=launch_args,
            )
            context = await browser.new_context(viewport={"width": 1280, "height": 720})
            page = await context.new_page()
            dialog_events = []
            blocked_external_navigations = []
            allowed_origin = _origin_of(url)

            def _on_dialog(dialog):
                dialog_events.append({
                    "type": getattr(dialog, "type", "dialog"),
                    "message": getattr(dialog, "message", ""),
                })
                ae.asyncio.ensure_future(dialog.dismiss())

            page.on("dialog", _on_dialog)

            if block_external_navigations and allowed_origin is not None:
                async def _origin_route_guard(route):
                    req = route.request
                    try:
                        if req.is_navigation_request() and req.frame == page.main_frame:
                            req_origin = _origin_of(req.url)
                            if req_origin is not None and req_origin != allowed_origin:
                                blocked_external_navigations.append(req.url)
                                await route.abort("blockedbyclient")
                                return
                    except Exception:
                        pass
                    await route.continue_()

                await context.route("**/*", _origin_route_guard)

            try:
                emit({"type": "status", "agent": "navigator",
                      "message": f"Opening {url} in Chromium (headless={headless})..."})
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await ae.safe_wait_for_load(page)
                if not headless:
                    try:
                        await page.bring_to_front()
                    except Exception:
                        pass
                if not visual_headless:
                    await _update_showcase_hud(
                        page,
                        "Autonomous QA Agent Active",
                        f"Analyzing page controls for: {goal[:90]}",
                        headless=visual_headless,
                    )
                    await _capture_live_frame(
                        page, emit, page.url,
                        f"Opened {url}", headless=visual_headless,
                    )

                creds = credentials if isinstance(credentials, dict) else {}
                has_creds = bool(creds.get("username") and creds.get("password"))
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
                                await _capture_live_frame(
                                    page, emit, page.url,
                                    "Authenticated & loaded dashboard",
                                    headless=visual_headless,
                                )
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
                    frame_by_option = {}
                    cross_origin_iframe_detected = False
                    # Merge interactive controls from accessible same-origin child iframes
                    for cf in page.frames[1:]:
                        try:
                            cf_origin = _origin_of(cf.url)
                            page_origin = _origin_of(current_url)
                            if page_origin and cf_origin and cf_origin != page_origin:
                                cross_origin_iframe_detected = True
                                continue
                            cf_disc = await ae.extract_page_elements(
                                cf, DEFAULT_SELECTORS, ae.ENABLE_MECHANICAL_EXTERNAL_DETECTION
                            )
                            if cf_disc.get("options"):
                                existing_opts = set(discovery["options"])
                                for opt in cf_disc["options"]:
                                    out_opt = opt if opt not in existing_opts else f"{opt} [frame]"
                                    existing_opts.add(out_opt)
                                    discovery["options"].append(out_opt)
                                    discovery["labels"].append(out_opt)
                                    discovery["by_option"][out_opt] = cf_disc["by_option"][opt]
                                    discovery["by_label"][out_opt] = cf_disc["by_option"][opt]
                                    discovery["option_index"][out_opt] = (out_opt, 0)
                                    discovery["hints"][out_opt] = "agent_id"
                                    rec_cf = cf_disc["by_option"].get(opt)
                                    if rec_cf:
                                        discovery["records"].append(rec_cf)
                                    if cf_disc.get("option_to_agent_id", {}).get(opt):
                                        discovery["option_to_agent_id"][out_opt] = cf_disc["option_to_agent_id"][opt]
                                    if opt in (cf_disc.get("disabled") or set()):
                                        discovery["disabled"].add(out_opt)
                                    if opt in (cf_disc.get("mechanical_safety_tags") or {}):
                                        discovery["mechanical_safety_tags"][out_opt] = cf_disc["mechanical_safety_tags"][opt]
                                    frame_by_option[out_opt] = cf
                        except Exception:
                            cross_origin_iframe_detected = True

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
                    visited_nodes[node_hash] = visited_nodes.get(node_hash, 0) + 1
                    if obs_diff.get("url_changed"):
                        filled_controls.clear()
                        last_outgoing_filled_count.clear()

                    # Detect futile no-op OR multi-step oscillation (e.g. Login <-> Dismiss error).
                    # Returning to a node after filling NEW form inputs is forward progress, not a stall.
                    if prev_node is not None and prev_action is not None:
                        t_key = (prev_node, prev_action, node_hash)
                        transition_counts[t_key] = transition_counts.get(t_key, 0) + 1
                        is_input_step = prev_operation in ae._INPUT_OPERATIONS
                        made_input_progress = (
                            len(filled_controls) > last_outgoing_filled_count.get(node_hash, 0)
                        )
                        is_same_node = (
                            node_hash == prev_node
                            and not obs_diff.get("url_changed")
                            and not is_input_step
                        )
                        is_revisit_cycle = (
                            not is_same_node
                            and not is_input_step
                            and not obs_diff.get("url_changed")
                            and not made_input_progress
                            and visited_nodes.get(node_hash, 0) >= 2
                            and transition_counts[t_key] >= 1
                        )
                        if is_input_step:
                            if trajectory:
                                trajectory[-1]["state_changed"] = True
                                trajectory[-1]["url_after"] = current_url
                        elif is_same_node:
                            old_cost = edge_weights.get((prev_node, prev_action), 1)
                            edge_weights[(prev_node, prev_action)] = (
                                old_cost + ae.FUTILE_ACTION_PENALTY
                            )
                            note = self.reflect_on_failure(
                                goal=goal, url=current_url, action=prev_action,
                                reason="Page state and URL did not change after interacting.",
                                available_elements=options,
                            )
                            reflections.append(note)
                            emit({"type": "reflection", "agent": "navigator",
                                  "step": step, "action": prev_action, "note": note})
                        elif is_revisit_cycle:
                            oscillation_hits += 1
                            edge_weights[(prev_node, prev_action)] = (
                                edge_weights.get((prev_node, prev_action), 1) + 150
                            )
                            prior_out = last_node_out.get(node_hash)
                            if prior_out:
                                edge_weights[(node_hash, prior_out)] = (
                                    edge_weights.get((node_hash, prior_out), 1) + 150
                                )
                            note = (
                                f"Detected state oscillation returning to previous UI state via "
                                f"'{prev_action}'. Avoid repeating '{prior_out or prev_action}' "
                                f"and fill missing required fields or choose a new path."
                            )
                            reflections.append(note)
                            emit({"type": "reflection", "agent": "navigator",
                                  "step": step, "action": prev_action, "note": note})
                        elif trajectory:
                            trajectory[-1]["state_changed"] = True
                            trajectory[-1]["url_after"] = current_url

                    # Track whether a login error banner appeared at any step
                    if _LOGIN_ERROR_RE.search(ui_text or ""):
                        login_error_seen = True
                        last_login_error = _extract_login_error_line(ui_text) or last_login_error

                    # Stop cleanly on an unauthenticated login wall instead of spinning 50 steps
                    if (
                        not has_creds
                        and step >= 4
                        and _has_password_form(records)
                        and (
                            oscillation_hits >= 2
                            or (oscillation_hits >= 1 and login_error_seen and len(filled_controls) >= 2)
                        )
                    ):
                        stopped_reason = "STOPPED_NEEDS_CREDENTIALS"
                        err_detail = f' Site error: "{last_login_error}"' if last_login_error else ""
                        emit({
                            "type": "barrier",
                            "agent": "navigator",
                            "step": step,
                            "reason": (
                                "Login form requires valid credentials (enter them in the Launch Run form) "
                                "and is repeating the same error loop without advancing." + err_detail
                            ),
                            "url": current_url,
                        })
                        break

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

                    if blocked_external_navigations:
                        stopped_reason = "BLOCKED_EXTERNAL_REDIRECT"
                        emit({
                            "type": "barrier",
                            "agent": "navigator",
                            "step": step,
                            "reason": f"Blocked outbound navigation to off-domain URL: {blocked_external_navigations[-1]}",
                            "url": current_url,
                        })
                        break

                    # Check completion BEFORE checking empty safe_options so terminal
                    # confirmation/receipt pages with no buttons still complete cleanly.
                    last_exec = next((t for t in reversed(trajectory) if t.get("executed")), None)
                    if (
                        step > 1
                        and last_exec
                        and last_exec.get("state_changed")
                        and last_exec.get("operation") not in ae._INPUT_OPERATIONS
                    ):
                        done, done_reason = self._should_stop_check(
                            goal=goal, url=current_url, title=title,
                            page_text=ui_text, trajectory=trajectory, subgoals=subgoals,
                            cart_adds_done=cart_adds_done,
                            max_cart_count_seen=max_cart_count_seen,
                            cart_removes_done=cart_removes_done,
                        )
                        if done:
                            stopped_reason = "NAVIGATOR_GOAL_REACHED"
                            emit({"type": "status", "agent": "navigator",
                                  "step": step, "message": f"Goal reached: {done_reason}"})
                            break

                    safe_options = [o for o in options if o not in disabled]
                    if not safe_options:
                        if discovery.get("closed_shadow_hosts", 0) > 0 or cross_origin_iframe_detected:
                            stopped_reason = "BLOCKED_BY_UNSUPPORTED_BOUNDARY"
                            emit({
                                "type": "barrier",
                                "agent": "navigator",
                                "step": step,
                                "reason": "No actionable controls reachable due to unsupported DOM boundary (closed shadow root or cross-origin iframe).",
                                "url": current_url,
                            })
                        else:
                            stopped_reason = "NO_ACTIONABLE_CONTROLS"
                        break

                    occluded_now = discovery.get("occluded") or {}
                    dismiss_set = set(discovery.get("dismiss_candidates") or [])
                    unoccluded_non_dismiss = [
                        o for o in safe_options
                        if o not in occluded_now and o not in dismiss_set
                    ]
                    if occluded_now and _is_protected_overlay(obs) and not unoccluded_non_dismiss:
                        stopped_reason = "BLOCKED_BY_PROTECTED_OVERLAY"
                        emit({
                            "type": "barrier",
                            "agent": "navigator",
                            "step": step,
                            "reason": "Protected confirmation/consent overlay blocks page controls and must not be auto-dismissed.",
                            "url": current_url,
                        })
                        break

                    # Track live shopping-cart quantity and stage progress
                    obs_cart_count = _extract_cart_count(safe_options, ui_text)
                    if obs_cart_count is not None:
                        if obs_cart_count > 0:
                            item_added_to_cart = True
                        max_cart_count_seen = max(max_cart_count_seen, obs_cart_count)
                    effective_cart_count = (
                        obs_cart_count
                        if obs_cart_count is not None
                        else max(0, cart_adds_done - cart_removes_done)
                    )
                    all_items_added = (
                        max_cart_count_seen >= requested_add_count
                        or cart_adds_done >= requested_add_count
                    )

                    _stop_words = {
                        "and", "the", "for", "with", "into", "from", "this", "that",
                        "open", "click", "page", "item", "items", "add", "verify",
                        "then", "shopping", "continue", "remaining", "each", "both",
                    }
                    _workflow_words = {
                        "cart", "bag", "basket", "checkout", "place", "order",
                        "product", "products", "remove", "delete", "drop",
                        "finish", "complete", "sort", "one", "two", "three",
                        "four", "five",
                    }
                    goal_tokens = {
                        tok for tok in re.findall(r"[a-z0-9]{3,}", (goal or "").lower())
                        if tok not in _stop_words
                    }
                    item_tokens = goal_tokens - _workflow_words
                    low_cur_url = (current_url or "").lower()
                    on_cart_page = "/cart" in low_cur_url
                    on_checkout_page = "/checkout" in low_cur_url
                    needs_cart_remove_now = bool(
                        on_cart_page
                        and wants_cart_remove
                        and cart_removes_done < requested_remove_count
                        and (
                            effective_cart_count >= 2
                            or sum(1 for o in safe_options if o.lower().startswith("remove")) >= 2
                            or (effective_cart_count >= 1 and requested_add_count == 1)
                        )
                    )
                    has_named_item_match = bool(item_tokens) and any(
                        (
                            obs.status_of(o) not in (ae.OBS_AMBIGUOUS, ae.OBS_HIDDEN, ae.OBS_OBSCURED)
                            and o not in ambiguous_labels
                            and bool(item_tokens & set(re.findall(r"[a-z0-9]{3,}", o.lower())))
                        )
                        for o in safe_options
                    )

                    # Build prompt context including reflections and memory hints
                    goal_with_context = goal
                    exec_steps = [t for t in trajectory if t.get("executed")]
                    if exec_steps:
                        done_str = " -> ".join(
                            f"{t['action']}" for t in exec_steps[-5:]
                        )
                        goal_with_context += (
                            f"\nCOMPLETED ACTIONS SO FAR (do NOT repeat completed steps; advance to the NEXT subgoal): {done_str}"
                        )
                    if on_checkout_page:
                        goal_with_context += (
                            "\nCHECKOUT PAGE OPEN: Do NOT go back to 'Cart' or 'Cancel'. Fill any empty checkout fields ('First Name', 'Last Name', 'Zip/Postal Code') with safe placeholder strings if needed, or click 'Continue' / 'Finish'."
                        )
                    elif needs_cart_remove_now:
                        goal_with_context += (
                            f"\nCART PAGE OPEN — REMOVE STEP REQUIRED FIRST: Cart currently has {effective_cart_count} item(s). "
                            f"The goal asks to remove {requested_remove_count} item(s) in the cart BEFORE Checkout. "
                            "Pick a unique 'Remove' button (e.g. 'Remove #2' if bare 'Remove' is ambiguous); do NOT click 'Checkout' yet."
                        )
                    elif on_cart_page:
                        goal_with_context += (
                            "\nCART PAGE OPEN: You are ALREADY on the shopping cart page. Do NOT remove more items or click 'Cart' or 'Continue Shopping' — click 'Checkout' (or finish goal verification) now."
                        )
                    elif wants_multiple_items and not all_items_added:
                        if any(o.lower() == "back to products" for o in safe_options) and any(
                            o.lower().startswith("remove") for o in safe_options
                        ):
                            goal_with_context += (
                                f"\nCART STATUS: Cart has {effective_cart_count}/{requested_add_count} item(s). "
                                "This item is already added; click 'Back to products' to return to the catalog and add the next item."
                            )
                        else:
                            goal_with_context += (
                                f"\nCART STATUS: Cart currently has {effective_cart_count} of {requested_add_count} requested item(s). "
                                "Add another product now before opening the cart or checkout."
                            )
                    elif all_items_added or (item_added_to_cart and not wants_multiple_items):
                        goal_with_context += (
                            f"\nCART STATUS: Requested item count ({effective_cart_count}/{requested_add_count}) is already in the cart. "
                            "Do NOT click any more 'Add to cart' or 'Remove' buttons on the catalog; open the Shopping Cart now."
                        )
                    elif has_named_item_match:
                        goal_with_context += (
                            "\nCATALOG RULE: Do NOT click unlabeled numbered buttons like 'Add to cart #2' or 'Add to cart #3'. First open the product link whose label explicitly names the requested item (e.g. 'View details for ...')."
                        )
                    if filled_controls:
                        goal_with_context += (
                            "\nINPUT FIELDS ALREADY FILLED ON THIS PAGE (now fill any remaining empty fields or click Submit/Login): "
                            + json.dumps(sorted(filled_controls))
                        )
                    goal_with_context += (
                        '\nIMPORTANT: Whenever choosing a text/password input field, you MUST provide a concrete non-empty value in "action_inputs": {"<control>": "<value>"}. For non-sensitive QA/checkout form inputs (e.g. First Name, Last Name, Zip/Postal Code, Email), use safe dummy test values if none were specified in the goal.'
                    )
                    if not has_creds and _has_password_form(records):
                        goal_with_context += (
                            "\nLOGIN NOTE: If test credentials appear in VISIBLE PAGE TEXT, copy both the username and password CHARACTER-FOR-CHARACTER VERBATIM from the page text (never substitute or guess)."
                        )
                    ambig_now = [
                        o for o in safe_options
                        if obs.status_of(o) == ae.OBS_AMBIGUOUS or o in ambiguous_labels
                    ]
                    if ambig_now:
                        goal_with_context += (
                            f"\nAMBIGUOUS DUPLICATE LABELS (blocked — do NOT pick these): {json.dumps(ambig_now)}. "
                            "Pick a UNIQUE control matching your goal (e.g. 'View details for <item>' or a specific named control)."
                        )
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

                    await _update_showcase_hud(
                        page,
                        f"Step {step}/{max_steps}: Analyzing {len(safe_options)} Controls",
                        f"Choosing best action toward goal: {goal[:80]}",
                        headless=visual_headless,
                    )

                    llm_options = prune_candidate_options(
                        safe_options,
                        obs,
                        goal=goal,
                        goal_tokens=goal_tokens,
                        item_tokens=item_tokens,
                        has_named_item_match=has_named_item_match,
                        on_cart_page=on_cart_page,
                        on_checkout_page=on_checkout_page,
                        item_added_to_cart=item_added_to_cart,
                        all_items_added=all_items_added,
                        wants_multiple_items=wants_multiple_items,
                        wants_cart_remove=wants_cart_remove,
                        needs_cart_remove_now=needs_cart_remove_now,
                        filled_controls=filled_controls,
                        ambiguous_labels=ambiguous_labels,
                        mech_tags=mech_tags,
                    )
                    ref_map = _build_ref_map(llm_options)
                    llm_obs = _build_llm_observation(obs, llm_options, safe_options)

                    decision = ae.ask_ai_navigator(
                        llm_options,
                        goal_with_context,
                        recent_actions,
                        page_url=current_url,
                        page_title=title,
                        page_text_snippet=(ui_text or "")[:900],
                        step_index=step,
                        max_steps=max_steps,
                        mechanical_safety_tags=mech_tags,
                        disabled_elements=disabled,
                        observation=llm_obs,
                        observation_diff=obs_diff,
                        llm_config=self.llm_config,
                        ref_map=ref_map,
                    )

                    if decision is not None:
                        llm_success_count += 1
                    else:
                        llm_failure_count += 1
                        err_detail = str(getattr(ae, "LAST_LLM_ERROR", "") or "").strip()
                        if err_detail:
                            last_llm_error = err_detail
                            emit({
                                "type": "status",
                                "agent": "navigator",
                                "step": step,
                                "message": f"LLM unavailable ({err_detail[:180]}) — fallback check active.",
                            })
                        if err_detail and re.search(
                            r"(HTTP\s+(401|403|404|429)|API key env var is not set|invalid_api_key|unauthorized|forbidden)",
                            err_detail,
                            re.IGNORECASE,
                        ):
                            stopped_reason = "BLOCKED_BY_LLM_ERROR"
                            emit({
                                "type": "barrier",
                                "agent": "navigator",
                                "step": step,
                                "reason": (
                                    f"LLM request failed ({err_detail[:220]}); stopping instead of running without a working LLM."
                                ),
                                "url": current_url,
                            })
                            break

                    # Apply AI ranking + safety penalties + goal-relevance tie-breakers + history costs
                    ai_tags = (decision or {}).get("safety_tags") or {}
                    ai_inputs = (decision or {}).get("action_inputs") or {}
                    raw_best = (decision or {}).get("best_choice")
                    ai_ranked = []
                    if decision:
                        if raw_best in safe_options:
                            ai_ranked.append(raw_best)
                        backups = decision.get("ranked_backup") or []
                        if isinstance(backups, str):
                            backups = [backups]
                        for b in backups:
                            if b in safe_options and b not in ai_ranked:
                                ai_ranked.append(b)

                    has_unfilled_checkout_inputs = on_checkout_page and any(
                        ae.operation_for_record(obs.record_for(o)) in ae._INPUT_OPERATIONS
                        and o not in filled_controls
                        for o in safe_options
                    )

                    def _score(opt):
                        # Preserve LLM rank for explicit AI choices (1..k); use flat baseline
                        # for unranked DOM controls so unrelated index-0 items (e.g. Open Menu)
                        # do not outrank goal-matching controls further down the page.
                        if opt in ai_ranked:
                            base = float(ai_ranked.index(opt) + 1)
                        else:
                            base = 20.0
                            if opt.endswith("#2") or " #" in opt:
                                base += 0.25
                        low_opt = opt.lower()
                        opt_tokens = set(re.findall(r"[a-z0-9]{3,}", low_opt))
                        overlap = len(goal_tokens & opt_tokens)
                        if overlap and opt not in ai_ranked:
                            base -= min(12.0, overlap * 3.5)

                        # Avoid clicking unlabeled numbered catalog buttons (e.g. "Add to cart #2")
                        # when a control explicitly naming the goal's target item exists on the page.
                        if (
                            has_named_item_match
                            and not (item_tokens & opt_tokens)
                            and re.match(r"^(add to cart|add to bag|add|select|buy|choose)\s+#\d+$", low_opt)
                        ):
                            base += 35

                        # Avoid adding more items once requested item count is already in cart
                        is_add_btn = bool(re.match(r"^(add to cart|add to bag|add to basket)\b", low_opt))
                        if is_add_btn:
                            if all_items_added or (item_added_to_cart and not wants_multiple_items):
                                base += 120
                            elif wants_multiple_items and not all_items_added and not has_named_item_match:
                                base -= 12.0

                        # Stage-aware Cart / Remove / Checkout workflow progression
                        if on_cart_page:
                            if needs_cart_remove_now:
                                if (
                                    low_opt.startswith("cart")
                                    or "continue shopping" in low_opt
                                    or low_opt.startswith("back to")
                                    or "checkout" in low_opt
                                ):
                                    base += 120
                                elif low_opt.startswith("remove"):
                                    base -= 18.0
                            else:
                                if (
                                    low_opt.startswith("cart")
                                    or "continue shopping" in low_opt
                                    or low_opt.startswith("back to")
                                ):
                                    base += 80
                                elif low_opt.startswith("remove"):
                                    base += 200
                                elif "checkout" in low_opt and any(
                                    k in (goal or "").lower()
                                    for k in ("checkout", "order", "buy", "pay")
                                ):
                                    base -= 14.0
                        elif on_checkout_page:
                            if (
                                low_opt.startswith("cart")
                                or "continue shopping" in low_opt
                                or low_opt in ("cancel", "back")
                                or low_opt.startswith("back to")
                            ):
                                base += 80
                            elif (
                                ae.operation_for_record(obs.record_for(opt)) in ae._INPUT_OPERATIONS
                                and opt not in filled_controls
                            ):
                                base -= 8.0
                            elif low_opt in ("continue", "finish", "place order", "complete"):
                                base += (20 if has_unfilled_checkout_inputs else -15.0)
                        elif wants_multiple_items and not all_items_added:
                            if low_opt.startswith("cart"):
                                base += 60
                            elif low_opt.startswith("remove"):
                                base += 160
                            elif low_opt == "back to products" and any(
                                o.lower().startswith("remove") for o in safe_options
                            ):
                                base -= 12.0
                        elif all_items_added or (item_added_to_cart and not wants_multiple_items):
                            if "continue shopping" in low_opt or low_opt.startswith("back to"):
                                base += 40
                            elif low_opt.startswith("remove"):
                                base += 200
                            elif low_opt.startswith("cart"):
                                base -= 14.0

                        rec = obs.record_for(opt)
                        m_tag = mech_tags.get(opt, 0)
                        a_tag = ai_tags.get(opt, 0) if isinstance(ai_tags, dict) else 0
                        if m_tag == ae.SAFETY_EXTERNAL_SITE:
                            base += 400
                        elif _is_destructive_control(opt, rec, a_tag):
                            # Avoid unprompted destructive/logout actions unless explicitly named in goal
                            low_goal_str = str(goal or "").lower()
                            checkout_wanted = wants_place_order or any(
                                w in low_goal_str for w in ("checkout", "order", "buy", "pay", "purchase")
                            )
                            dest_allowed = (
                                (checkout_wanted and any(w in low_opt for w in ("checkout", "finish", "place order", "complete")))
                                or any(
                                    k in low_goal_str
                                    for k in ("remove", "delete", "logout", "sign out")
                                    if k in low_opt
                                )
                                or (needs_cart_remove_now and low_opt.startswith("remove"))
                            )
                            if not dest_allowed:
                                base += 400
                            elif a_tag == ae.SAFETY_DESTRUCTIVE and base > 1 and not (needs_cart_remove_now and low_opt.startswith("remove")):
                                base += ae.COST_FOR_SAFETY_DESTRUCTIVE
                        base += edge_weights.get((node_hash, opt), 0)
                        base += node_action_counts.get((node_hash, opt), 0) * 15
                        if opt in filled_controls:
                            base += 25
                        if opt in ambiguous_labels or obs.status_of(opt) in (
                            ae.OBS_AMBIGUOUS, ae.OBS_HIDDEN, ae.OBS_OBSCURED
                        ):
                            base += 500
                        return base

                    candidates = [o for o in safe_options if _score(o) < 999]
                    if not candidates:
                        if not has_creds and _has_password_form(records):
                            stopped_reason = "STOPPED_NEEDS_CREDENTIALS"
                            emit({
                                "type": "barrier",
                                "agent": "navigator",
                                "step": step,
                                "reason": (
                                    "Login form requires valid credentials (or input values) "
                                    "to advance past authentication."
                                ),
                                "url": current_url,
                            })
                        else:
                            stopped_reason = "GRAPH_COMPLETELY_EXHAUSTED"
                        break

                    chosen = min(candidates, key=_score)
                    sorted_top = sorted(candidates, key=_score)[:5]
                    overridden_ambiguous = bool(
                        raw_best
                        and raw_best != chosen
                        and (
                            raw_best in ambiguous_labels
                            or obs.status_of(raw_best) in (ae.OBS_AMBIGUOUS, ae.OBS_HIDDEN, ae.OBS_OBSCURED)
                        )
                    )
                    overridden_generic = bool(raw_best and raw_best != chosen and not overridden_ambiguous)
                    used_fallback = (
                        not bool(decision and decision.get("reasoning"))
                        or overridden_ambiguous
                        or overridden_generic
                    )
                    if overridden_ambiguous:
                        reasoning = (
                            f"Skipped ambiguous duplicate '{raw_best}'; selected best goal-aligned "
                            f"unambiguous control '{chosen}' instead."
                        )
                    elif overridden_generic:
                        reasoning = (
                            f"Avoided generic/repeated '{raw_best}'; selected '{chosen}' to match "
                            "the specific goal target without adding unrelated items."
                        )
                    else:
                        reasoning = (
                            (decision or {}).get("reasoning")
                            or "Fallback heuristic (LLM did not return structured reasoning) — selected lowest-cost grounded control."
                        )

                    emit({
                        "type": "ai_decision",
                        "agent": "navigator",
                        "step": step,
                        "chosen": chosen,
                        "reasoning": reasoning,
                        "used_fallback": used_fallback,
                        "ranked_top": sorted_top,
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
                        if (
                            (req_input is None or str(req_input).strip() == "")
                            and on_checkout_page
                            and operation == ae.OP_FILL
                            and not _has_password_form(records)
                        ):
                            req_input = _default_checkout_input(chosen, target_record)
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

                    # Safety check (exempt benign cart-item 'Remove' when goal explicitly asks to remove from cart)
                    raw_a_tag = ai_tags.get(chosen, 0) if isinstance(ai_tags, dict) else mech_tags.get(chosen, 0)
                    if needs_cart_remove_now and chosen.lower().startswith("remove"):
                        dest_check = False
                    else:
                        dest_check = _is_destructive_control(
                            chosen, target_record, raw_a_tag,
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
                    missing_empty_fill = (
                        operation == ae.OP_FILL and str(req_input or "").strip() == ""
                    )
                    if ground_code == ae.GROUND_MISSING_INPUT or missing_empty_fill:
                        missing_input_retries += 1
                        bump = 10 if missing_input_retries >= 2 else 0
                        if bump:
                            edge_weights[(node_hash, chosen)] = (
                                edge_weights.get((node_hash, chosen), 1) + bump
                            )
                        note = (
                            f"Control '{chosen}' needs a non-empty value in "
                            f"action_inputs['{chosen}']. Look for test values in the page text or supply user-provided credentials."
                        )
                        reflections.append(note)
                        trajectory.append({
                            "step": step, "action": chosen, "operation": operation,
                            "executed": False, "error": note, "reflection": note,
                        })
                        emit({"type": "reflection", "agent": "navigator",
                              "step": step, "action": chosen, "note": note})
                        prev_action = None
                        prev_operation = None
                        if (
                            missing_input_retries >= 3
                            and not has_creds
                            and _has_password_form(records)
                        ):
                            stopped_reason = "STOPPED_NEEDS_CREDENTIALS"
                            emit({
                                "type": "barrier",
                                "agent": "navigator",
                                "step": step,
                                "reason": (
                                    "Login form requires username/password input values "
                                    "that were not provided."
                                ),
                                "url": current_url,
                            })
                            break
                        continue
                    if ground_code != ae.GROUND_OK:
                        reason = ae.grounding_message(ground_code, intent)
                        edge_weights[(node_hash, chosen)] = 999
                        ambiguous_labels.add(chosen)
                        note = (
                            f"Control '{chosen}' could not be grounded safely ({reason}); "
                            f"choose a uniquely named control or next subgoal target instead."
                        )
                        reflections.append(note)
                        trajectory.append({
                            "step": step, "action": chosen, "operation": operation,
                            "executed": False, "error": reason, "reflection": note,
                        })
                        emit({"type": "reflection", "agent": "navigator",
                              "step": step, "action": chosen, "note": note})
                        prev_action = None
                        prev_operation = None
                        continue

                    target_frame = frame_by_option.get(chosen, page)
                    locator, provenance = await ae.build_locator_for_edge(
                        target_frame, chosen, hints, agent_ids=agent_id_map
                    )
                    if agent_id_map.get(chosen) and provenance != ae.RESOLVE_GROUNDED:
                        note = (
                            f"DOM rerendered between discovery and click for '{chosen}'; "
                            "re-acquiring fresh controls instead of clicking stale selector."
                        )
                        reflections.append(note)
                        trajectory.append({
                            "step": step, "action": chosen, "operation": operation,
                            "executed": False, "error": "stale DOM rerender", "reflection": note,
                        })
                        emit({"type": "reflection", "agent": "navigator",
                              "step": step, "action": chosen, "note": note})
                        prev_action = None
                        prev_operation = None
                        continue
                    blocked_before = len(blocked_external_navigations)
                    try:
                        if target_frame is page:
                            await _hover_and_highlight_choice(
                                page, locator, chosen, reasoning, headless=visual_headless, emit=emit
                            )
                        try:
                            outcome = await ae.execute_action(page, locator, intent)
                        finally:
                            if target_frame is page:
                                await _clear_highlight_choice(locator, page=page, headless=visual_headless)
                        await ae.safe_wait_for_load(page)
                        if len(blocked_external_navigations) > blocked_before:
                            blocked_url = blocked_external_navigations[-1]
                            stopped_reason = "BLOCKED_EXTERNAL_REDIRECT"
                            emit({
                                "type": "barrier",
                                "agent": "navigator",
                                "step": step,
                                "reason": f"Blocked outbound JS redirect to external URL: {blocked_url}",
                                "url": current_url,
                            })
                            trajectory.append({
                                "step": step,
                                "action": chosen,
                                "operation": operation,
                                "input_redacted": str(req_input or ""),
                                "outcome": "blocked_external_redirect",
                                "executed": False,
                                "error": f"Blocked off-domain redirect: {blocked_url}",
                                "url_after": page.url,
                                "state_changed": False,
                            })
                            break
                        await _capture_live_frame(
                            page,
                            emit,
                            page.url,
                            f"Executed {operation} on '{chosen}'",
                            headless=visual_headless,
                        )
                        node_action_counts[(node_hash, chosen)] = (
                            node_action_counts.get((node_hash, chosen), 0) + 1
                        )
                        last_node_out[node_hash] = chosen
                        if operation in ae._INPUT_OPERATIONS:
                            filled_controls.add(chosen)
                            missing_input_retries = 0
                            login_error_seen = False
                            oscillation_hits = 0
                            transition_counts.clear()
                            for ek in list(edge_weights):
                                if edge_weights[ek] < 999:
                                    edge_weights[ek] = min(edge_weights[ek], 5)
                            edge_weights[(node_hash, chosen)] = (
                                edge_weights.get((node_hash, chosen), 1) + 25
                            )
                        else:
                            last_outgoing_filled_count[node_hash] = len(filled_controls)
                            if re.match(r"^(add to cart|add to bag|add to basket)\b", chosen.lower()):
                                item_added_to_cart = True
                                cart_adds_done += 1
                            elif on_cart_page and chosen.lower().startswith("remove"):
                                cart_removes_done += 1
                            edge_weights[(node_hash, chosen)] = (
                                edge_weights.get((node_hash, chosen), 1) + 5
                            )
                        recent_actions.append(chosen)
                        prev_action = chosen
                        prev_operation = operation
                        url_changed_now = bool(page.url and page.url != current_url)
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
                            "state_changed": url_changed_now,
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
                observed_final = page.url
                if stopped_reason == "BLOCKED_EXTERNAL_REDIRECT" and observed_final.startswith("chrome-error://"):
                    final_url = current_url
                else:
                    final_url = observed_final
                try:
                    final_title = await page.title()
                    final_text = await page.evaluate(
                        "() => document.body ? document.body.innerText.slice(0, 2000) : ''"
                    )
                    fin_disc = await ae.extract_page_elements(
                        page, DEFAULT_SELECTORS, ae.ENABLE_MECHANICAL_EXTERNAL_DETECTION
                    )
                    final_elements = fin_disc.get("options") or []
                    if trajectory and trajectory[-1].get("executed"):
                        fin_hash = ae.compute_node_hash(final_url, final_elements)
                        if final_url != prev_obs.url if prev_obs else False:
                            trajectory[-1]["state_changed"] = True
                        elif prev_node is not None and fin_hash != prev_node:
                            trajectory[-1]["state_changed"] = True
                        trajectory[-1]["url_after"] = final_url
                except Exception:
                    pass
                if not stopped_reason and trajectory:
                    last_exec = next((t for t in reversed(trajectory) if t.get("executed")), None)
                    if last_exec and last_exec.get("state_changed"):
                        done, done_reason = self._should_stop_check(
                            goal=goal, url=final_url, title=final_title,
                            page_text=final_text, trajectory=trajectory, subgoals=subgoals,
                            cart_adds_done=cart_adds_done,
                            max_cart_count_seen=max_cart_count_seen,
                            cart_removes_done=cart_removes_done,
                        )
                        if done:
                            stopped_reason = "NAVIGATOR_GOAL_REACHED"
                            emit({"type": "status", "agent": "navigator",
                                  "message": f"Goal reached: {done_reason}"})
                if not stopped_reason:
                    stopped_reason = "MAX_DEPTH_EXHAUSTED"
                if not visual_headless and stopped_reason != "CANCELLED_BY_USER":
                    await _update_showcase_hud(
                        page,
                        f"Finished: {stopped_reason}",
                        f"Executed {sum(1 for t in trajectory if t.get('executed'))} action(s)",
                        headless=visual_headless,
                    )
                    await _capture_live_frame(
                        page,
                        emit,
                        final_url,
                        f"Finished ({stopped_reason})",
                        headless=visual_headless,
                    )
                    if not headless:
                        await asyncio.sleep(1.5)
            finally:
                await browser.close()

        resolved_provider, resolved_model, _ = ae._resolve_llm_settings(self.llm_config)
        return {
            "stopped_reason": stopped_reason,
            "trajectory": trajectory,
            "reflections": reflections,
            "final_url": final_url,
            "final_title": final_title,
            "final_text": final_text,
            "final_elements": final_elements,
            "llm_stats": {
                "provider": resolved_provider,
                "model": resolved_model,
                "succeeded": llm_success_count,
                "failed": llm_failure_count,
                "last_error": last_llm_error,
            },
        }
