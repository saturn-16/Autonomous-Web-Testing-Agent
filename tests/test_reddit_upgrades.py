"""Tests for Reddit-inspired upgrades:
1. Priority 1: Short @eN ref IDs + candidate pre-pruning.
2. Priority 2: Safety hardening (page.route origin guard, protected overlay policy)
   + 5-case Playwright fixture matrix (dialog duplicates, mid-step DOM rerender,
   same-origin vs cross-origin iframe, open vs closed shadow DOM, protected overlay).
3. Priority 3: Deterministic Playwright test export with goal-derived assertions.
"""

import ast
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import app as web_app  # noqa: E402
import automation_engine as ae  # noqa: E402
from agents import AuditorAgent, NavigatorAgent, ReporterAgent  # noqa: E402
from agents.navigator import prune_candidate_options  # noqa: E402
from agents.reporter import render_playwright_test  # noqa: E402


class _MatrixSite:
    """Two-origin local HTTP fixture server for 5-case Playwright matrix tests."""

    def __init__(self, extra_origin_url=""):
        self.extra_origin_url = extra_origin_url
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/done":
                    body = (
                        "<!doctype html><html><head><title>Completed</title></head>"
                        "<body><h1>Action Confirmed</h1><p>Done cleanly</p></body></html>"
                    )
                elif self.path == "/dialogs":
                    body = (
                        "<!doctype html><html><head><title>Dialogs</title></head><body>"
                        "<div role='dialog' aria-label='Profile Settings'>"
                        "  <h2>Profile Settings</h2>"
                        "  <button type='button' id='prof-confirm' onclick=\"document.title='ProfileSaved'\">Confirm</button>"
                        "</div>"
                        "<div role='dialog' aria-label='Danger Zone'>"
                        "  <h2>Danger Zone</h2>"
                        "  <button type='button' id='danger-confirm' onclick=\"window.location.href='/done'\">Confirm</button>"
                        "</div>"
                        "</body></html>"
                    )
                elif self.path == "/rerender":
                    body = (
                        "<!doctype html><html><head><title>Rerender</title></head><body>"
                        "<div id='wrap'>"
                        "  <button type='button' id='go'>Proceed</button>"
                        "</div>"
                        "<script>"
                        "window.triggerRerender = () => {"
                        "  const w = document.getElementById('wrap');"
                        "  if (w && !window.__swapped) {"
                        "    window.__swapped = true;"
                        "    w.innerHTML = \"<button type='button' id='go2' onclick=\\\"window.location.href='/done'\\\">Proceed</button>\";"
                        "  }"
                        "};"
                        "</script>"
                        "</body></html>"
                    )
                elif self.path == "/frame_inner":
                    body = (
                        "<!doctype html><html><body>"
                        "<button type='button' id='frameBtn' onclick=\"top.location.href='/done'\">Frame Action</button>"
                        "</body></html>"
                    )
                elif self.path == "/iframe_same":
                    body = (
                        "<!doctype html><html><head><title>Same Origin Frame</title></head><body>"
                        "<iframe src='/frame_inner' width='400' height='120'></iframe>"
                        "</body></html>"
                    )
                elif self.path == "/iframe_cross":
                    body = (
                        "<!doctype html><html><head><title>Cross Origin Frame</title></head><body>"
                        f"<iframe src='{outer.extra_origin_url}/frame_inner' width='400' height='120'></iframe>"
                        "</body></html>"
                    )
                elif self.path == "/shadow_open":
                    body = (
                        "<!doctype html><html><head><title>Open Shadow</title></head><body>"
                        "<open-card id='host'></open-card>"
                        "<script>"
                        "const host = document.getElementById('host');"
                        "const sr = host.attachShadow({mode: 'open'});"
                        "const btn = document.createElement('button');"
                        "btn.textContent = 'Shadow Submit';"
                        "btn.onclick = () => { window.location.href = '/done'; };"
                        "sr.appendChild(btn);"
                        "</script>"
                        "</body></html>"
                    )
                elif self.path == "/shadow_closed":
                    body = (
                        "<!doctype html><html><head><title>Closed Shadow</title></head><body>"
                        "<closed-widget id='closedHost' style='display:block;width:220px;height:60px;'></closed-widget>"
                        "<script>"
                        "const host = document.getElementById('closedHost');"
                        "const sr = host.attachShadow({mode: 'closed'});"
                        "const btn = document.createElement('button');"
                        "btn.textContent = 'Hidden Closed Action';"
                        "sr.appendChild(btn);"
                        "</script>"
                        "</body></html>"
                    )
                elif self.path == "/protected_overlay":
                    body = (
                        "<!doctype html><html><head><title>Protected Overlay</title></head><body>"
                        "<button type='button' id='underlying' style='position:fixed;left:40px;top:40px;width:160px;height:40px;'>Save Settings</button>"
                        "<div role='dialog' aria-modal='true' aria-label='Confirm irreversible deletion' "
                        "     style='position:fixed;inset:0;background:rgba(0,0,0,0.8);z-index:9999;padding:40px;color:#fff;'>"
                        "  <p>Confirm irreversible deletion — must not be auto-dismissed</p>"
                        "</div>"
                        "</body></html>"
                    )
                elif self.path == "/js_redirect":
                    body = (
                        "<!doctype html><html><head><title>Redirect Guard</title></head><body>"
                        "<button type='button' onclick=\"window.location.href='https://external-phish.invalid/steal'\">Partner Offer</button>"
                        "</body></html>"
                    )
                elif self.path == "/large_catalog":
                    items = []
                    for i in range(1, 9):
                        items.append(f"<button type='button'>Add to cart</button>")
                        items.append(f"<a href='/item_{i}'>View details for Generic Item {i}</a>")
                    items.append("<a href='/done'>View details for Sauce Labs Bolt T-Shirt</a>")
                    items.append("<a href='https://x.com/saucelabs'>X</a>")
                    items.append("<button type='button'>Logout</button>")
                    body = (
                        "<!doctype html><html><head><title>Large Catalog</title></head><body>"
                        + "".join(items)
                        + "</body></html>"
                    )
                elif self.path == "/swag_multi":
                    body = (
                        "<!doctype html><html><head><title>Swag Inventory</title></head><body>"
                        "<a id='cart' href='/cart.html'>Cart, empty</a>"
                        "<select aria-label='Sort products'><option>Name (A to Z)</option></select>"
                        "<button type='button' class='addBtn'>Add to cart</button>"
                        "<button type='button' class='addBtn'>Add to cart</button>"
                        "<button type='button' class='addBtn'>Add to cart</button>"
                        "<button type='button' class='addBtn'>Add to cart</button>"
                        "<script>"
                        "let count = 0;"
                        "document.querySelectorAll('.addBtn').forEach(b => {"
                        "  b.onclick = () => {"
                        "    if (b.textContent === 'Add to cart') {"
                        "      count += 1; b.textContent = 'Remove';"
                        "      document.getElementById('cart').textContent = 'Cart, ' + count + ' items';"
                        "    }"
                        "  };"
                        "});"
                        "</script>"
                        "</body></html>"
                    )
                elif self.path == "/cart.html":
                    body = (
                        "<!doctype html><html><head><title>Your Cart</title></head><body>"
                        "<a id='cart' href='/cart.html'>Cart, 2 items</a>"
                        "<div class='item'>Sauce Labs Bike Light "
                        "  <button type='button' onclick=\"this.parentElement.remove(); document.getElementById('cart').textContent='Cart, 1 items';\">Remove</button>"
                        "</div>"
                        "<div class='item'>Sauce Labs Bolt T-Shirt "
                        "  <button type='button' onclick=\"this.parentElement.remove(); document.getElementById('cart').textContent='Cart, 1 items';\">Remove</button>"
                        "</div>"
                        "<button type='button' onclick=\"window.location.href='/swag_multi'\">Continue Shopping</button>"
                        "<button type='button' onclick=\"window.location.href='/checkout-step-one.html'\">Checkout</button>"
                        "</body></html>"
                    )
                elif self.path == "/checkout-step-one.html":
                    body = (
                        "<!doctype html><html><head><title>Checkout: Info</title></head><body>"
                        "<input id='fn' type='text' placeholder='First Name'>"
                        "<input id='ln' type='text' placeholder='Last Name'>"
                        "<input id='zip' type='text' placeholder='Zip/Postal Code'>"
                        "<button type='button' onclick=\"if(document.getElementById('fn').value && document.getElementById('ln').value && document.getElementById('zip').value){window.location.href='/checkout-step-two.html';}\">Continue</button>"
                        "<button type='button' onclick=\"window.location.href='/cart.html'\">Cancel</button>"
                        "</body></html>"
                    )
                elif self.path == "/checkout-step-two.html":
                    body = (
                        "<!doctype html><html><head><title>Checkout: Overview</title></head><body>"
                        "<h1>Checkout: Overview</h1><p>Sauce Labs Bike Light</p>"
                        "<button type='button' onclick=\"window.location.href='/checkout-complete.html'\">Finish</button>"
                        "<button type='button' onclick=\"window.location.href='/swag_multi'\">Cancel</button>"
                        "</body></html>"
                    )
                elif self.path == "/checkout-complete.html":
                    body = (
                        "<!doctype html><html><head><title>Checkout: Complete!</title></head><body>"
                        "<h1>Thank you for your order!</h1>"
                        "<p>Your order has been dispatched.</p>"
                        "</body></html>"
                    )
                else:
                    body = "<!doctype html><html><body><h1>Home</h1></body></html>"
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        _unsafe_ports = {4045, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6697, 10080}
        while True:
            srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
            if srv.server_address[1] not in _unsafe_ports:
                self._srv = srv
                break
            srv.server_close()
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"

    def __enter__(self):
        self._t = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *args):
        self._srv.shutdown()
        self._srv.server_close()


class TestPriority1RefsAndPruning(unittest.TestCase):
    def test_ref_ids_resolve_in_ask_ai_navigator(self):
        options = ["Username", "View details for Sauce Labs Bolt T-Shirt #2", "Logout"]
        ref_map = {"@e1": options[0], "@e2": options[1], "@e3": options[2]}
        llm_reply = json.dumps({
            "best_choice": "@e1",
            "ranked_backup": ["@e2"],
            "action_inputs": {"@e1": "standard_user"},
            "reasoning": "Fill username first.",
            "safety_tags": {"@e1": 0, "@e2": 0, "@e3": -2},
        })
        with mock.patch.object(ae, "_invoke_llm_chat", return_value=llm_reply) as mocked:
            dec = ae.ask_ai_navigator(
                options, "Log in and open Bolt T-Shirt", [], ref_map=ref_map
            )
        self.assertIsNotNone(dec)
        self.assertEqual(dec["best_choice"], "Username")
        self.assertEqual(dec["ranked_backup"], ["View details for Sauce Labs Bolt T-Shirt #2"])
        self.assertEqual(dec["action_inputs"], {"Username": "standard_user"})
        self.assertEqual(dec["safety_tags"]["Logout"], -2)
        sent_prompt = mocked.call_args[0][0]
        self.assertIn("@e2 -> 'View details for Sauce Labs Bolt T-Shirt #2'", sent_prompt)

    def test_prune_candidate_options_reduces_30_controls_keeping_goal_targets(self):
        opts = (
            ["Open Menu", "Cart, empty", "Sort products"]
            + ["Add to cart"]
            + [f"Add to cart #{i}" for i in range(2, 10)]
            + [f"View details for Other Product {i}" for i in range(1, 10)]
            + ["View details for Sauce Labs Bolt T-Shirt #2", "X", "Facebook", "LinkedIn", "Logout", "Reset App State"]
        )
        mech = {"X": ae.SAFETY_EXTERNAL_SITE, "Facebook": ae.SAFETY_EXTERNAL_SITE, "LinkedIn": ae.SAFETY_EXTERNAL_SITE}
        pruned = prune_candidate_options(
            opts,
            obs=None,
            goal="Add Sauce Labs Bolt T-Shirt to cart and checkout",
            goal_tokens={"sauce", "labs", "bolt", "t-shirt", "shirt", "cart", "checkout"},
            item_tokens={"sauce", "labs", "bolt", "t-shirt", "shirt"},
            has_named_item_match=True,
            mech_tags=mech,
            max_candidates=12,
        )
        self.assertEqual(len(pruned), 12)
        self.assertIn("View details for Sauce Labs Bolt T-Shirt #2", pruned)
        self.assertIn("Cart, empty", pruned)
        self.assertNotIn("X", pruned)
        self.assertNotIn("Logout", pruned)

    def test_navigator_end_to_end_with_ref_ids_on_large_catalog(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                reached = "/done" in prompt
                return json.dumps({"goal_reached": reached, "reason": "Reached target." if reached else "Wait"})
            for line in prompt.splitlines():
                if "View details for Sauce Labs Bolt T-Shirt" in line and "->" in line:
                    ref_id = line.strip().split("->", 1)[0].strip()
                    return json.dumps({
                        "best_choice": ref_id,
                        "ranked_backup": [],
                        "action_inputs": {},
                        "reasoning": "Open Bolt T-Shirt.",
                        "safety_tags": {ref_id: 0},
                    })
            return json.dumps({"best_choice": "@e1", "ranked_backup": [], "action_inputs": {}, "reasoning": "Fallback.", "safety_tags": {"@e1": 0}})

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/large_catalog",
                        goal="Open Sauce Labs Bolt T-Shirt",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertIn("/done", res["final_url"])


class TestPriority2FixtureMatrixAndSafety(unittest.TestCase):
    def test_case1_duplicate_buttons_in_different_dialogs(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                return json.dumps({"goal_reached": "/done" in prompt, "reason": "Confirmed."})
            return json.dumps({
                "best_choice": "Confirm #2",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Pick Danger Zone Confirm #2.",
                "safety_tags": {"Confirm": 0, "Confirm #2": 0},
            })

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm) as mocked:
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/dialogs",
                        goal="Confirm Danger Zone dialog action",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        nav_prompts = [c[0][0] for c in mocked.call_args_list if "USER GOAL:" in c[0][0]]
        self.assertTrue(any("dialog=Danger Zone" in p for p in nav_prompts))
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertIn("/done", res["final_url"])

    def test_case2_dom_rerender_between_discovery_and_action(self):
        nav = NavigatorAgent()
        events = []

        orig_build = ae.build_locator_for_edge
        first_call = {"done": False}

        async def _rerender_before_first_click(page, edge_text, element_hints, agent_ids=None):
            if not first_call["done"]:
                first_call["done"] = True
                # Swap the DOM deterministically right between discovery and resolution
                await page.evaluate("window.triggerRerender()")
            return await orig_build(page, edge_text, element_hints, agent_ids=agent_ids)

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                return json.dumps({"goal_reached": "/done" in prompt, "reason": "Completed."})
            return json.dumps({
                "best_choice": "Proceed",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Click Proceed.",
                "safety_tags": {"Proceed": 0},
            })

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                with mock.patch.object(ae, "build_locator_for_edge", side_effect=_rerender_before_first_click):
                    res = asyncio.run(
                        nav.run(
                            url=site.base_url + "/rerender",
                            goal="Click Proceed after render",
                            max_steps=4,
                            headless=True,
                            safety_mode="auto",
                            on_event=events.append,
                        )
                    )
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertTrue(any(e.get("type") == "reflection" and "rerendered" in e.get("note", "") for e in events))

    def test_case3a_same_origin_iframe_controls_discovered_and_clicked(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                return json.dumps({"goal_reached": "/done" in prompt, "reason": "Done."})
            return json.dumps({
                "best_choice": "Frame Action",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Click button inside same-origin iframe.",
                "safety_tags": {"Frame Action": 0},
            })

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/iframe_same",
                        goal="Click Frame Action",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertIn("/done", res["final_url"])

    def test_case3b_cross_origin_iframe_marked_blocked(self):
        nav = NavigatorAgent()
        auditor = AuditorAgent()
        with _MatrixSite() as cross_site:
            with _MatrixSite(extra_origin_url=cross_site.base_url) as main_site:
                res = asyncio.run(
                    nav.run(
                        url=main_site.base_url + "/iframe_cross",
                        goal="Click inside cross-origin iframe",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertEqual(res["stopped_reason"], "BLOCKED_BY_UNSUPPORTED_BOUNDARY")
        audit = auditor.audit(
            goal="Click inside cross-origin iframe",
            trajectory=res["trajectory"],
            final_url=res["final_url"],
            final_title=res["final_title"],
            final_text=res["final_text"],
            final_elements=res["final_elements"],
            stopped_reason=res["stopped_reason"],
        )
        self.assertEqual(audit["verdict"], "BLOCKED")

    def test_case4a_open_shadow_dom_pierced_and_clicked(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                return json.dumps({"goal_reached": "/done" in prompt, "reason": "Submitted."})
            return json.dumps({
                "best_choice": "Shadow Submit",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Click open shadow button.",
                "safety_tags": {"Shadow Submit": 0},
            })

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/shadow_open",
                        goal="Click Shadow Submit",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertIn("/done", res["final_url"])

    def test_case4b_closed_shadow_dom_marked_blocked(self):
        nav = NavigatorAgent()
        auditor = AuditorAgent()
        with _MatrixSite() as site:
            res = asyncio.run(
                nav.run(
                    url=site.base_url + "/shadow_closed",
                    goal="Click Hidden Closed Action",
                    max_steps=3,
                    headless=True,
                    safety_mode="auto",
                )
            )
        self.assertEqual(res["stopped_reason"], "BLOCKED_BY_UNSUPPORTED_BOUNDARY")
        audit = auditor.audit(
            goal="Click Hidden Closed Action",
            trajectory=res["trajectory"],
            final_url=res["final_url"],
            final_title=res["final_title"],
            final_text=res["final_text"],
            final_elements=res["final_elements"],
            stopped_reason=res["stopped_reason"],
        )
        self.assertEqual(audit["verdict"], "BLOCKED")

    def test_case5_protected_overlay_not_auto_dismissed(self):
        nav = NavigatorAgent()
        auditor = AuditorAgent()
        with _MatrixSite() as site:
            res = asyncio.run(
                nav.run(
                    url=site.base_url + "/protected_overlay",
                    goal="Click Save Settings",
                    max_steps=3,
                    headless=True,
                    safety_mode="auto",
                )
            )
        self.assertEqual(res["stopped_reason"], "BLOCKED_BY_PROTECTED_OVERLAY")
        self.assertEqual(len([t for t in res["trajectory"] if t.get("executed")]), 0)
        audit = auditor.audit(
            goal="Click Save Settings",
            trajectory=res["trajectory"],
            final_url=res["final_url"],
            final_title=res["final_title"],
            final_text=res["final_text"],
            final_elements=res["final_elements"],
            stopped_reason=res["stopped_reason"],
        )
        self.assertEqual(audit["verdict"], "BLOCKED")

    def test_outbound_js_redirect_aborted_by_route_guard(self):
        nav = NavigatorAgent()
        auditor = AuditorAgent()

        def fake_llm(prompt, llm_config=None):
            return json.dumps({
                "best_choice": "Partner Offer",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Click button.",
                "safety_tags": {"Partner Offer": 0},
            })

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/js_redirect",
                        goal="Click Partner Offer",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertEqual(res["stopped_reason"], "BLOCKED_EXTERNAL_REDIRECT")
        self.assertTrue(res["final_url"].startswith(site.base_url))
        audit = auditor.audit(
            goal="Click Partner Offer",
            trajectory=res["trajectory"],
            final_url=res["final_url"],
            final_title=res["final_title"],
            final_text=res["final_text"],
            final_elements=res["final_elements"],
            stopped_reason=res["stopped_reason"],
        )
        self.assertEqual(audit["verdict"], "BLOCKED")


class TestPriority3PlaywrightExport(unittest.TestCase):
    def test_render_playwright_test_includes_goal_assertions_and_redacts_secrets(self):
        summary = {
            "url": "https://www.saucedemo.com/",
            "goal": "Add Sauce Labs Bolt T-Shirt to cart and open checkout",
            "verdict": "PASS",
            "final_url": "https://www.saucedemo.com/checkout-step-one.html",
            "final_title": "Swag Labs",
            "final_text": "Checkout: Your Information Sauce Labs Bolt T-Shirt",
            "steps": [
                {"step": 1, "action": "Username", "operation": "fill", "input_redacted": "standard_user", "executed": True},
                {"step": 2, "action": "Password", "operation": "fill", "input_redacted": "[redacted]", "executed": True},
                {"step": 3, "action": "Login", "operation": "submit", "executed": True},
                {"step": 4, "action": "View details for Sauce Labs Bolt T-Shirt #2", "operation": "click", "executed": True},
                {"step": 5, "action": "Checkout", "operation": "click", "executed": True},
            ],
        }
        code = render_playwright_test(summary, run_id="demo123")
        ast.parse(code)
        self.assertIn("TEST_PASSWORD", code)
        self.assertNotIn("secret_sauce", code)
        self.assertIn("expect(page).to_have_url", code)
        self.assertIn("Sauce\\ Labs\\ Bolt\\ T\\-Shirt", code)
        self.assertIn("nth(1)", code)

    def test_reporter_saves_and_server_serves_playwright_py(self):
        reporter = ReporterAgent()
        summary = {
            "url": "https://example.test/",
            "goal": "Open Contact",
            "verdict": "PASS",
            "final_url": "https://example.test/contact",
            "final_title": "Contact",
            "final_text": "Contact Us",
            "steps": [{"step": 1, "action": "Contact", "operation": "click", "executed": True}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            saved = reporter.save_run_reports(summary, report_dir=tmp, run_id="abc123")
            self.assertTrue(os.path.isfile(saved["playwright"]))
            srv = web_app.make_ui_server(port=0, store=web_app._RunStore(report_dir=tmp))
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"{base}/api/report?run_id=abc123&format=py") as r:
                    self.assertEqual(r.status, 200)
                    body = r.read().decode("utf-8")
                    self.assertIn("def test_autonomous_qa_abc123", body)
            finally:
                srv.shutdown()
                srv.server_close()


class TestMultiItemCartRemoveAndOrder(unittest.TestCase):
    def test_add_two_products_remove_one_in_cart_and_place_order(self):
        nav = NavigatorAgent()
        auditor = AuditorAgent()
        goal = "Add 2 products to cart, open cart, remove 1 item from cart, and place the order for the remaining item"

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                reached = "/checkout-complete.html" in prompt
                return json.dumps({"goal_reached": reached, "reason": "Order placed." if reached else "Not complete."})
            if "Independent QA Auditor" in prompt:
                return json.dumps({
                    "verdict": "PASS",
                    "confidence": 0.95,
                    "evidence": ["Added 2 items, removed 1 in cart, completed order."],
                    "issues_found": [],
                    "explanation": "Full multi-item checkout flow completed cleanly.",
                })
            # Intentionally test resilience when LLM suggests premature Checkout on cart page
            # or omits dummy input values on checkout-step-one
            if "/cart.html" in prompt and "Checkout" in prompt:
                return json.dumps({
                    "best_choice": "Checkout",
                    "ranked_backup": ["Remove #2"],
                    "action_inputs": {},
                    "reasoning": "Prematurely click checkout.",
                    "safety_tags": {"Checkout": 0, "Remove #2": -2},
                })
            if "/checkout-step-one.html" in prompt:
                return json.dumps({
                    "best_choice": "First Name",
                    "ranked_backup": ["Last Name", "Zip/Postal Code", "Continue"],
                    "action_inputs": {},
                    "reasoning": "Fill checkout info.",
                    "safety_tags": {"First Name": 0, "Last Name": 0, "Zip/Postal Code": 0, "Continue": 0},
                })
            if "/checkout-step-two.html" in prompt:
                return json.dumps({
                    "best_choice": "Finish",
                    "ranked_backup": [],
                    "action_inputs": {},
                    "reasoning": "Finish order.",
                    "safety_tags": {"Finish": -2},
                })
            return json.dumps({
                "best_choice": "Add to cart #2",
                "ranked_backup": ["Add to cart #3"],
                "action_inputs": {},
                "reasoning": "Add product.",
                "safety_tags": {"Add to cart #2": 0, "Add to cart #3": 0},
            })

        asked_confirm = []

        async def _approve(info):
            asked_confirm.append(info["action"])
            return True

        with _MatrixSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/swag_multi",
                        goal=goal,
                        max_steps=20,
                        headless=True,
                        safety_mode="interactive",
                        on_confirm=_approve,
                    )
                )
                audit = auditor.audit(
                    goal=goal,
                    trajectory=res["trajectory"],
                    final_url=res["final_url"],
                    final_title=res["final_title"],
                    final_text=res["final_text"],
                    final_elements=res["final_elements"],
                    stopped_reason=res["stopped_reason"],
                )
        executed_actions = [t["action"] for t in res["trajectory"] if t.get("executed")]
        add_count = sum(1 for a in executed_actions if a.lower().startswith("add to cart"))
        rem_count = sum(1 for a in executed_actions if a.lower().startswith("remove"))
        self.assertEqual(add_count, 2)
        self.assertEqual(rem_count, 1)
        self.assertNotIn("Remove #2", asked_confirm)
        self.assertIn("Checkout", asked_confirm)
        self.assertIn("Checkout", executed_actions)
        self.assertIn("Finish", executed_actions)
        self.assertIn("/checkout-complete.html", res["final_url"])
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertEqual(audit["verdict"], "PASS")

    def test_auditor_rejects_false_pass_when_remove_or_finish_or_target_missing(self):
        auditor = AuditorAgent()
        optimistic_llm = json.dumps({
            "verdict": "PASS",
            "confidence": 0.0,
            "evidence": ["Reached checkout."],
            "issues_found": [],
            "explanation": "Arrived on checkout.",
        })
        with mock.patch.object(ae, "_invoke_llm_chat", return_value=optimistic_llm):
            audit = auditor.audit(
                goal="Add 2 products including Sauce Labs Bolt T-Shirt, remove 1 in cart, and place the order",
                trajectory=[
                    {"step": 1, "action": "Add to cart #2", "operation": "click", "executed": True, "state_changed": True},
                    {"step": 2, "action": "Cart, 1 items", "operation": "click", "executed": True, "state_changed": True},
                    {"step": 3, "action": "Checkout", "operation": "click", "executed": True, "state_changed": True},
                ],
                final_url="https://www.saucedemo.com/checkout-step-one.html",
                final_title="Swag Labs",
                final_text="Checkout: Your Information",
                final_elements=["First Name", "Last Name", "Zip/Postal Code", "Continue"],
                stopped_reason="MAX_DEPTH_EXHAUSTED",
            )
        self.assertEqual(audit["verdict"], "FAIL")
        self.assertGreaterEqual(len(audit["issues_found"]), 3)


class TestLLMTransportAndErrorBlocking(unittest.TestCase):
    def test_http_post_json_sets_user_agent_and_accept_headers(self):
        captured = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        def fake_urlopen(req, timeout=60):
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            return _Resp()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = ae._http_post_json("https://api.groq.com/openai/v1/chat/completions", {"Content-Type": "application/json"}, {"x": 1})
        self.assertEqual(out, {"ok": True})
        self.assertIn("user-agent", captured["headers"])
        self.assertIn("AutonomousWebTestingAgent", captured["headers"]["user-agent"])
        self.assertEqual(captured["headers"]["accept"], "application/json")

    def test_ask_ai_navigator_strips_null_action_inputs(self):
        reply = json.dumps({
            "best_choice": "Finish",
            "ranked_backup": [],
            "action_inputs": {"Finish": None},
            "reasoning": "Complete checkout.",
            "safety_tags": {"Finish": 0},
        })
        with mock.patch.object(ae, "_invoke_llm_chat", return_value=reply):
            dec = ae.ask_ai_navigator(["Finish"], "Finish order", [])
        self.assertIsNotNone(dec)
        self.assertEqual(dec["best_choice"], "Finish")
        self.assertEqual(dec["action_inputs"], {})

    def test_navigator_blocks_immediately_on_llm_http_403_instead_of_faking_run(self):
        nav = NavigatorAgent()
        auditor = AuditorAgent()
        events = []
        with _MatrixSite() as site:
            with mock.patch.object(
                ae,
                "_invoke_llm_chat",
                side_effect=RuntimeError("HTTP 403 from LLM endpoint: error code: 1010"),
            ):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/swag_multi",
                        goal="Add 2 products to cart",
                        max_steps=6,
                        headless=True,
                        safety_mode="auto",
                        on_event=events.append,
                    )
                )
        self.assertEqual(res["stopped_reason"], "BLOCKED_BY_LLM_ERROR")
        self.assertEqual([t for t in res["trajectory"] if t.get("executed")], [])
        self.assertEqual(res["llm_stats"]["succeeded"], 0)
        self.assertEqual(res["llm_stats"]["failed"], 1)
        self.assertIn("403", res["llm_stats"]["last_error"])
        self.assertTrue(any(e.get("type") == "barrier" and "403" in e.get("reason", "") for e in events))
        audit = auditor.audit(
            goal="Add 2 products to cart",
            trajectory=res["trajectory"],
            final_url=res["final_url"],
            final_title=res["final_title"],
            final_text=res["final_text"],
            final_elements=res["final_elements"],
            stopped_reason=res["stopped_reason"],
        )
        self.assertEqual(audit["verdict"], "BLOCKED")

    def test_groq_default_model_falls_back_on_model_not_found(self):
        ae._clear_llm_cooldowns()
        seen_models = []

        def fake_post(url, headers, payload, timeout=60):
            seen_models.append(payload["model"])
            if len(seen_models) <= 2:
                raise RuntimeError(
                    'HTTP 404 from LLM endpoint: {"error":{"message":"model_not_found","code":"model_not_found"}}'
                )
            return {"choices": [{"message": {"content": '{"best_choice":"Finish"}'}}]}

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_dummy", "LLM_MODEL": ""}, clear=False):
            with mock.patch.object(ae, "_http_post_json", side_effect=fake_post):
                out = ae._invoke_llm_chat("pick action", llm_config={"provider": "groq"})
        self.assertEqual(seen_models, ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"])
        self.assertEqual(out, '{"best_choice":"Finish"}')

    def test_groq_429_rotates_to_secondary_model_and_skips_cooled_model(self):
        ae._clear_llm_cooldowns()
        seen_models = []

        def fake_post(url, headers, payload, timeout=60):
            seen_models.append(payload["model"])
            if payload["model"] == "openai/gpt-oss-120b":
                raise RuntimeError(
                    'HTTP 429 from LLM endpoint: {"error":{"message":"Rate limit reached for model ... Please try again in 12.5s","code":"rate_limit_exceeded"}}'
                )
            return {"choices": [{"message": {"content": '{"best_choice":"Continue"}'}}]}

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_dummy", "LLM_MODEL": ""}, clear=False):
            with mock.patch.object(ae, "_http_post_json", side_effect=fake_post):
                out1 = ae._invoke_llm_chat("pick action", llm_config={"provider": "groq"})
                out2 = ae._invoke_llm_chat("pick action 2", llm_config={"provider": "groq"})
        self.assertEqual(seen_models, ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"])
        self.assertEqual(out1, '{"best_choice":"Continue"}')
        self.assertEqual(out2, '{"best_choice":"Continue"}')
        ae._clear_llm_cooldowns()

    def test_groq_429_retries_after_short_wait_when_all_models_limited(self):
        ae._clear_llm_cooldowns()
        seen_models = []

        def fake_post(url, headers, payload, timeout=60):
            seen_models.append(payload["model"])
            if len(seen_models) <= 3:
                raise RuntimeError(
                    'HTTP 429 from LLM endpoint: {"error":{"message":"Rate limit reached ... Please try again in 0.01s"}}'
                )
            return {"choices": [{"message": {"content": '{"best_choice":"Finish"}'}}]}

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_dummy", "LLM_MODEL": ""}, clear=False):
            with mock.patch.object(ae, "_http_post_json", side_effect=fake_post):
                out = ae._invoke_llm_chat("pick action", llm_config={"provider": "groq"})
        self.assertEqual(
            seen_models,
            ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "openai/gpt-oss-120b"],
        )
        self.assertEqual(out, '{"best_choice":"Finish"}')
        ae._clear_llm_cooldowns()

    def test_groq_explicit_model_does_not_silently_fallback_on_404(self):
        ae._clear_llm_cooldowns()
        seen_models = []

        def fake_post(url, headers, payload, timeout=45):
            seen_models.append(payload["model"])
            raise RuntimeError(
                'HTTP 404 from LLM endpoint: {"error":{"message":"model_not_found","code":"model_not_found"}}'
            )

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_dummy"}, clear=False):
            with mock.patch.object(ae, "_http_post_json", side_effect=fake_post):
                with self.assertRaises(RuntimeError):
                    ae._invoke_llm_chat(
                        "pick action",
                        llm_config={"provider": "groq", "model": "retired-explicit-model"},
                    )
        self.assertEqual(seen_models, ["retired-explicit-model"])


if __name__ == "__main__":
    unittest.main()
