"""Tests for the four-agent autonomous QA pipeline and Live Web UI server."""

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
from agents import (  # noqa: E402
    AuditorAgent,
    NavigatorAgent,
    PlannerAgent,
    ReporterAgent,
    run_autonomous_qa,
)


class _SampleSite:
    def __init__(self):
        self.events = []
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/contact":
                    body = ("<!doctype html><html><head><title>Contact</title></head>"
                            "<body><h1>Contact Us</h1><p>Email: qa@sample.test</p>"
                            "<a href='/'>Home</a></body></html>")
                elif self.path == "/login_loop":
                    body = (
                        "<!doctype html><html><head><title>Login</title></head>"
                        "<body><h1>Sign In</h1>"
                        "<input id='u' type='text' aria-label='Username' placeholder='Username'>"
                        "<input id='p' type='password' aria-label='Password' placeholder='Password'>"
                        "<div id='err' style='display:none'>"
                        "<span>Password is required</span>"
                        "<button type='button' id='dismiss' onclick=\""
                        "document.getElementById('err').style.display='none'\">Dismiss error</button>"
                        "</div>"
                        "<button type='button' id='loginBtn' onclick=\""
                        "if (document.getElementById('u').value && document.getElementById('p').value) {"
                        " window.location.href='/contact'; }"
                        " else { document.getElementById('err').style.display='block'; }"
                        "\">Login</button>"
                        "</body></html>"
                    )
                elif self.path == "/shop":
                    body = (
                        "<!doctype html><html><head><title>Shop</title></head>"
                        "<body><h1>Inventory</h1>"
                        "<button type='button'>Open Menu</button>"
                        "<button type='button'>Logout</button>"
                        "<button type='button'>Add to cart</button>"
                        "<button type='button'>Add to cart</button>"
                        "<a href='/contact'>View details for Bolt T-Shirt</a>"
                        "</body></html>"
                    )
                elif self.path == "/shop_multi":
                    body = (
                        "<!doctype html><html><head><title>Catalog</title></head>"
                        "<body><h1>Inventory</h1>"
                        "<a id='cart' href='/contact'>Cart, empty</a>"
                        "<button type='button'>Add to cart</button>"
                        "<button type='button'>Add to cart</button>"
                        "<a href='/item_bolt'>View details for Bolt T-Shirt</a>"
                        "<a href='/item_bolt'>View details for Bolt T-Shirt</a>"
                        "</body></html>"
                    )
                elif self.path == "/item_bolt":
                    body = (
                        "<!doctype html><html><head><title>Bolt T-Shirt</title></head>"
                        "<body><h1>Bolt T-Shirt</h1>"
                        "<a id='cart' href='/contact'>Cart, empty</a>"
                        "<button type='button' id='addBtn' onclick=\""
                        "document.getElementById('cart').textContent='Cart, 1 items';"
                        "this.textContent='Remove';\">Add to cart</button>"
                        "</body></html>"
                    )
                elif self.path == "/cart.html":
                    body = (
                        "<!doctype html><html><head><title>Cart</title></head>"
                        "<body><h1>Your Cart</h1>"
                        "<a href='/cart.html'>Cart, 1 items</a>"
                        "<a href='/shop_multi'>Continue Shopping</a>"
                        "<a href='/checkout-step-one.html'>Checkout</a>"
                        "</body></html>"
                    )
                elif self.path == "/checkout-step-one.html":
                    body = (
                        "<!doctype html><html><head><title>Checkout</title></head>"
                        "<body><h1>Checkout: Your Information</h1>"
                        "<button type='button'>Continue</button>"
                        "</body></html>"
                    )
                else:
                    body = ("<!doctype html><html><head><title>Sample Portal</title></head>"
                            "<body><h1>Sample Portal</h1>"
                            "<a href='/contact'>Contact Page</a>"
                            "<a href='https://external.example.com/'>Partner</a>"
                            "<button type='button' id='noop'>Refresh Status</button>"
                            "<button type='button' id='del'>Delete Account</button>"
                            "</body></html>")
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._srv.shutdown()
        self._srv.server_close()


class TestFourAgentUnits(unittest.TestCase):
    def test_planner_proposes_cold_start_goal_when_none_given(self):
        planner = PlannerAgent()
        snapshot = {
            "url": "https://example.test/",
            "pages": [{"url": "https://example.test/", "title": "Shop",
                       "role": "catalog", "labels": ["Search", "Cart"]}],
            "discovered_controls": ["Search", "Cart"],
            "forms": [],
        }
        reply = json.dumps({
            "primary_goal": "Search for an item and open the Cart",
            "alternative_goals": ["Open Cart directly"],
            "subgoals": ["Use Search", "Open Cart"],
            "rationale": "Covers main catalog flow.",
        })
        with mock.patch.object(ae, "_invoke_llm_chat", return_value=reply):
            plan = planner.propose_plan(snapshot, user_goal="")
        self.assertIn("Search", plan["goal"])
        self.assertEqual(len(plan["subgoals"]), 2)

    def test_auditor_respects_safety_stop_as_blocked(self):
        auditor = AuditorAgent()
        res = auditor.audit(
            goal="Delete account",
            trajectory=[],
            final_url="https://example.test/account",
            final_title="Account",
            final_text="Delete Account",
            final_elements=["Delete Account"],
            stopped_reason="STOPPED_AWAITING_CONFIRMATION",
        )
        self.assertEqual(res["verdict"], "BLOCKED")

    def test_reporter_persists_and_reloads_site_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            planner = PlannerAgent(memory_dir=tmp)
            mem, _ = planner.load_site_memory("https://example.test/")
            reporter = ReporterAgent()
            path = reporter.persist_learning(
                mem,
                goal="Open contact page",
                audit_result={"verdict": "PASS"},
                nav_result={
                    "final_url": "https://example.test/contact",
                    "trajectory": [{"action": "Contact Page", "executed": True}],
                },
            )
            self.assertTrue(path and os.path.isfile(path))
            _, reloaded = planner.load_site_memory("https://example.test/")
            self.assertEqual(reloaded["record_count"], 1)
            self.assertEqual(reloaded["outcomes"][0]["value"]["verdict"], "PASS")


class TestLiveLocalFourAgentPipeline(unittest.TestCase):
    def test_end_to_end_cold_start_and_button_analysis_on_local_site(self):
        events = []

        def fake_llm(prompt, llm_config=None):
            if "Agent 01 (Planner)" in prompt:
                return json.dumps({
                    "primary_goal": "Open the Contact Page and verify the email address",
                    "alternative_goals": [],
                    "subgoals": ["Click Contact Page", "Verify qa@sample.test is shown"],
                    "rationale": "Verifies primary navigation.",
                })
            if "Quick completion check" in prompt:
                reached = "/contact" in prompt
                return json.dumps({
                    "goal_reached": reached,
                    "reason": "Reached contact page." if reached else "Not there yet.",
                })
            if "Agent 03 (Independent QA Auditor)" in prompt:
                return json.dumps({
                    "verdict": "PASS",
                    "confidence": 0.95,
                    "evidence": ["Navigated to /contact", "Found qa@sample.test"],
                    "issues_found": [],
                    "explanation": "Contact page reached and email verified.",
                })
            # Navigator decision
            return json.dumps({
                "best_choice": "Contact Page",
                "ranked_backup": ["Refresh Status"],
                "action_inputs": {},
                "reasoning": "Contact Page leads directly to contact details.",
                "safety_tags": {
                    "Contact Page": 0,
                    "Partner": -1,
                    "Refresh Status": 0,
                    "Delete Account": -2,
                },
            })

        with _SampleSite() as site, tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                summary = asyncio.run(
                    run_autonomous_qa(
                        url=site.base_url,
                        goal="",  # Cold start: no goal provided!
                        max_steps=4,
                        headless=True,
                        safety_mode="interactive",
                        memory_dir=tmp,
                        on_event=events.append,
                    )
                )

        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["actions_executed"], 1)
        self.assertIn("/contact", summary["final_url"])
        analyzed = [e for e in events if e.get("type") == "elements_analyzed"]
        self.assertTrue(analyzed)
        labels = [el["label"] for el in analyzed[0]["elements"]]
        self.assertIn("Contact Page", labels)
        self.assertIn("Delete Account", labels)
        # Verify destructive & external detection flags on analyzed controls
        by_lbl = {el["label"]: el for el in analyzed[0]["elements"]}
        self.assertTrue(by_lbl["Partner"]["external"])
        self.assertTrue(by_lbl["Delete Account"]["destructive_hint"])

    def test_auditor_maps_stopped_needs_credentials_to_blocked(self):
        auditor = AuditorAgent()
        res = auditor.audit(
            goal="Log in and buy item",
            trajectory=[],
            final_url="https://example.test/",
            final_title="Login",
            final_text="Username Password Login Username is required",
            final_elements=["Username", "Password", "Login"],
            stopped_reason="STOPPED_NEEDS_CREDENTIALS",
        )
        self.assertEqual(res["verdict"], "BLOCKED")
        self.assertEqual(res["confidence"], 1.0)

    def test_navigator_stops_login_oscillation_instead_of_looping(self):
        nav = NavigatorAgent()
        events = []
        # Simulate LLM returning None (fallback) which would otherwise ping-pong
        # Login -> Dismiss error -> Login for all max_steps.
        with _SampleSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=RuntimeError("offline")):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/login_loop",
                        goal="Open dashboard",
                        max_steps=15,
                        headless=True,
                        safety_mode="auto",
                        on_event=events.append,
                    )
                )
        self.assertEqual(res["stopped_reason"], "STOPPED_NEEDS_CREDENTIALS")
        self.assertLessEqual(len(res["trajectory"]), 6)
        self.assertTrue(any(e.get("type") == "barrier" for e in events))

    def test_navigator_allows_retry_after_filling_missing_password(self):
        nav = NavigatorAgent()
        # Replay exact sequence:
        # 1. Fill Username -> 2. Click Login (triggers 'Password is required' + Dismiss error)
        # 3. Fill Password -> 4. Click Dismiss error (returns to H0 with both fields filled)
        # 5. Click Login again -> navigates to /contact!
        nav_steps = iter([
            json.dumps({
                "best_choice": "Username",
                "ranked_backup": ["Password", "Login"],
                "action_inputs": {"Username": "alice_demo"},
                "reasoning": "Enter username first.",
                "safety_tags": {"Username": 0, "Password": 0, "Login": 0},
            }),
            json.dumps({
                "best_choice": "Login",
                "ranked_backup": ["Password"],
                "action_inputs": {},
                "reasoning": "Try login.",
                "safety_tags": {"Username": 0, "Password": 0, "Login": 0},
            }),
            json.dumps({
                "best_choice": "Password",
                "ranked_backup": ["Dismiss error", "Login"],
                "action_inputs": {"Password": "demo_value_1"},
                "reasoning": "Fill missing password.",
                "safety_tags": {"Username": 0, "Password": 0, "Dismiss error": 0, "Login": 0},
            }),
            json.dumps({
                "best_choice": "Dismiss error",
                "ranked_backup": ["Login"],
                "action_inputs": {},
                "reasoning": "Dismiss old error banner.",
                "safety_tags": {"Username": 0, "Password": 0, "Dismiss error": 0, "Login": 0},
            }),
            json.dumps({
                "best_choice": "Login",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Both fields filled; click Login now.",
                "safety_tags": {"Username": 0, "Password": 0, "Login": 0},
            }),
        ])

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                reached = "/contact" in prompt
                return json.dumps({
                    "goal_reached": reached,
                    "reason": "Reached /contact." if reached else "Not yet.",
                })
            return next(nav_steps)

        with _SampleSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/login_loop",
                        goal="Open contact page after login",
                        max_steps=8,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")
        self.assertIn("/contact", res["final_url"])

    def test_ui_server_serves_dashboard_and_status(self):
        srv = web_app.make_ui_server(port=0)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(base + "/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Autonomous Web Testing Agent", html)
            self.assertIn("liveScreen", html)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_run_store_tracks_latest_browser_frame_without_event_bloat(self):
        store = web_app._RunStore()
        rid = "testframe1"
        store.runs[rid] = {
            "id": rid,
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
        store._emit(rid, {"type": "status", "message": "Opening..."})
        store._emit(rid, {
            "type": "browser_frame",
            "url": "https://example.test/",
            "caption": "Hovering Login",
            "image": "data:image/jpeg;base64,ZmFrZQ==",
        })
        st = store.status(rid, since=0)
        self.assertEqual(len(st["events"]), 1)
        self.assertEqual(st["frame_seq"], 1)
        self.assertEqual(st["frame"]["caption"], "Hovering Login")

    def test_reporter_saves_and_server_serves_html_md_json_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = web_app._RunStore(report_dir=tmp)
            reporter = ReporterAgent()
            summary = reporter.build_summary(
                url="https://example.test/",
                plan={
                    "goal": "Open Contact <Page>",
                    "subgoals": ["Click Contact Page"],
                    "rationale": "Checks navigation.",
                    "source": "user",
                },
                nav_result={
                    "stopped_reason": "NAVIGATOR_GOAL_REACHED",
                    "final_url": "https://example.test/contact",
                    "final_title": "Contact",
                    "final_text": "Email: qa@sample.test",
                    "final_elements": ["Home"],
                    "reflections": [],
                    "trajectory": [{
                        "step": 1,
                        "action": "Contact Page",
                        "operation": "navigate",
                        "input_redacted": "",
                        "executed": True,
                        "reasoning": "Opens contact details.",
                        "outcome": "clicked",
                        "url_after": "https://example.test/contact",
                        "state_changed": True,
                    }],
                },
                audit_result={
                    "verdict": "PASS",
                    "confidence": 0.98,
                    "explanation": "Reached /contact cleanly.",
                    "evidence": ["URL moved to /contact"],
                    "issues_found": [],
                },
            )
            events = [
                {
                    "type": "elements_analyzed",
                    "step": 1,
                    "url": "https://example.test/",
                    "count": 2,
                    "elements": [{"label": "Contact Page"}, {"label": "Home"}],
                },
                {
                    "type": "ai_decision",
                    "step": 1,
                    "chosen": "Contact Page",
                    "reasoning": "Opens contact details.",
                    "used_fallback": False,
                },
            ]
            saved = reporter.save_run_reports(summary, events=events, report_dir=tmp, run_id="rep123")
            for k in ("json", "md", "html"):
                self.assertTrue(os.path.isfile(saved[k]))

            srv = web_app.make_ui_server(port=0, store=store)
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                runs_json = json.loads(opener.open(base + "/api/runs", timeout=5).read().decode("utf-8"))
                self.assertEqual(runs_json["runs"][0]["run_id"], "rep123")
                html_rep = opener.open(base + "/api/report?run_id=rep123&format=html", timeout=5).read().decode("utf-8")
                self.assertIn("Open Contact &lt;Page&gt;", html_rep)
                self.assertIn("Opens contact details.", html_rep)
                md_rep = opener.open(base + "/api/report?run_id=rep123&format=md", timeout=5).read().decode("utf-8")
                self.assertIn("Contact Page", md_rep)
                self.assertIn("qa@sample.test", md_rep)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_navigator_prefers_goal_relevant_unique_item_over_menu_or_logout(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                return json.dumps({
                    "goal_reached": "/contact" in prompt,
                    "reason": "Reached details.",
                })
            # Simulate LLM returning ambiguous bare 'Add to cart' without backups
            return json.dumps({
                "best_choice": "Add to cart",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Add Bolt T-Shirt to cart.",
                "safety_tags": {"Add to cart": 0},
            })

        with _SampleSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/shop",
                        goal="Add Bolt T-Shirt to cart and checkout",
                        max_steps=3,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertIn("/contact", res["final_url"])
        self.assertEqual(res["trajectory"][0]["action"], "View details for Bolt T-Shirt")

    def test_navigator_opens_named_product_and_stops_adding_extra_items(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                return json.dumps({
                    "goal_reached": "/contact" in prompt,
                    "reason": "Opened cart.",
                })
            # On catalog (/shop_multi), LLM picks unlabeled Add to cart #2;
            # on product page (/item_bolt), picks Add to cart; after adding,
            # tries picking Add to cart / Remove again, proving Cart wins instead.
            if "Add to cart #2" in prompt:
                return json.dumps({
                    "best_choice": "Add to cart #2",
                    "ranked_backup": [],
                    "action_inputs": {},
                    "reasoning": "Add item to cart.",
                    "safety_tags": {"Add to cart #2": 0},
                })
            if "Add to cart" in prompt:
                return json.dumps({
                    "best_choice": "Add to cart",
                    "ranked_backup": [],
                    "action_inputs": {},
                    "reasoning": "Add Bolt T-Shirt to cart.",
                    "safety_tags": {"Add to cart": 0},
                })
            return json.dumps({
                "best_choice": "Cart, 1 items",
                "ranked_backup": [],
                "action_inputs": {},
                "reasoning": "Open cart.",
                "safety_tags": {"Cart, 1 items": 0},
            })

        with _SampleSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/shop_multi",
                        goal="Add Bolt T-Shirt to cart and open cart",
                        max_steps=5,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        actions = [t["action"] for t in res["trajectory"] if t.get("executed")]
        self.assertEqual(actions[0], "View details for Bolt T-Shirt #2")
        self.assertEqual(actions[1], "Add to cart")
        self.assertEqual(actions[2], "Cart, 1 items")
        self.assertNotIn("Add to cart #2", actions)

    def test_navigator_chooses_checkout_over_continue_shopping_on_cart_page(self):
        nav = NavigatorAgent()

        def fake_llm(prompt, llm_config=None):
            if "Quick completion check" in prompt:
                reached = "/checkout-step-one.html" in prompt
                return json.dumps({
                    "goal_reached": reached,
                    "reason": "Reached checkout." if reached else "Not yet.",
                })
            return json.dumps({
                "best_choice": "Continue Shopping",
                "ranked_backup": ["Cart, 1 items"],
                "action_inputs": {},
                "reasoning": "Shopping control.",
                "safety_tags": {"Continue Shopping": 0, "Cart, 1 items": 0, "Checkout": 0},
            })

        with _SampleSite() as site:
            with mock.patch.object(ae, "_invoke_llm_chat", side_effect=fake_llm):
                res = asyncio.run(
                    nav.run(
                        url=site.base_url + "/cart.html",
                        goal="Add Bolt T-Shirt to cart and open cart and checkout",
                        max_steps=2,
                        headless=True,
                        safety_mode="auto",
                    )
                )
        self.assertIn("/checkout-step-one.html", res["final_url"])
        self.assertEqual(res["trajectory"][0]["action"], "Checkout")
        self.assertTrue(res["trajectory"][0]["state_changed"])
        self.assertEqual(res["stopped_reason"], "NAVIGATOR_GOAL_REACHED")


if __name__ == "__main__":
    unittest.main()
