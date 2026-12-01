"""Tests for multi-provider LLM routing, CLI flags, and key non-leakage."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import automation_engine as ae  # noqa: E402


class _MockLLMServer:
    """Minimal local HTTP endpoint mimicking OpenAI, Anthropic, and Gemini."""

    def __init__(self, handler_fn):
        self.requests = []
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append({
                    "path": self.path,
                    "headers": dict(self.headers),
                    "body": body,
                })
                status, payload = handler_fn(self.path, body)
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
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


class TestLLMProviderSettings(unittest.TestCase):
    def test_cli_parses_provider_and_model(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            opts = ae._parse_cli([
                "--provider", "anthropic", "--model", "claude-haiku-4-5-20251001"
            ])
        self.assertEqual(opts["provider"], "anthropic")
        self.assertEqual(opts["model"], "claude-haiku-4-5-20251001")

    def test_load_config_applies_provider_and_model_overrides(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         encoding="utf-8") as fh:
            json.dump({"portal_url": "https://example.test"}, fh)
            path = fh.name
        try:
            cfg = ae.load_config(
                path, provider_override="openai", model_override="gpt-4o-mini"
            )
            self.assertEqual(cfg["llm"]["provider"], "openai")
            self.assertEqual(cfg["llm"]["model"], "gpt-4o-mini")
        finally:
            os.unlink(path)

    def test_resolve_auto_prefers_reachable_ollama(self):
        with mock.patch.object(ae, "_ollama_server_reachable", return_value=True):
            provider, model, _ = ae._resolve_llm_settings()
        self.assertEqual(provider, "ollama")
        self.assertEqual(model, "llama3.2")

    def test_resolve_auto_uses_env_api_keys_when_ollama_unreachable(self):
        env = {"OPENAI_API_KEY": "env-placeholder"}
        with mock.patch.object(ae, "_ollama_server_reachable", return_value=False), \
             mock.patch.dict(os.environ, env, clear=True):
            provider, model, _ = ae._resolve_llm_settings()
        self.assertEqual(provider, "openai")
        self.assertEqual(model, "gpt-4o-mini")


class TestLLMHTTPAdapters(unittest.TestCase):
    def test_openai_adapter_roundtrip(self):
        def handle(path, body):
            return 200, {"choices": [{"message": {"content": '{"ok": true}'}}]}

        with _MockLLMServer(handle) as srv, \
             mock.patch.dict(os.environ, {"OPENAI_API_KEY": "unit-val"}, clear=False):
            out = ae._invoke_llm_chat(
                "hi",
                llm_config={"provider": "openai", "model": "gpt-4o-mini",
                            "base_url": srv.base_url},
            )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(srv.requests[0]["path"], "/chat/completions")

    def test_anthropic_adapter_roundtrip(self):
        def handle(path, body):
            return 200, {"content": [{"type": "text", "text": '["step 1"]'}]}

        with _MockLLMServer(handle) as srv, \
             mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "unit-val"}, clear=False):
            out = ae._invoke_llm_chat(
                "hi",
                llm_config={"provider": "anthropic", "model": "claude-haiku-4-5-20251001",
                            "base_url": srv.base_url},
            )
        self.assertEqual(out, '["step 1"]')
        self.assertEqual(srv.requests[0]["path"], "/v1/messages")

    def test_gemini_adapter_roundtrip_sends_key_in_header_not_url(self):
        def handle(path, body):
            return 200, {
                "candidates": [{"content": {"parts": [{"text": '{"best_choice": "Go"}'}]}}]
            }

        sentinel = "unit-gemini-sentinel-99"
        with _MockLLMServer(handle) as srv, \
             mock.patch.dict(os.environ, {"GEMINI_API_KEY": sentinel}, clear=False):
            out = ae._invoke_llm_chat(
                "hi",
                llm_config={"provider": "gemini", "model": "gemini-2.5-flash",
                            "base_url": srv.base_url},
            )
        self.assertEqual(out, '{"best_choice": "Go"}')
        req = srv.requests[0]
        self.assertNotIn(sentinel, req["path"])
        headers_lower = {k.lower(): v for k, v in req["headers"].items()}
        self.assertEqual(headers_lower.get("x-goog-api-key"), sentinel)

    def test_error_from_endpoint_does_not_leak_api_key(self):
        def handle(path, body):
            return 401, {"error": "unauthorized"}

        sentinel = "unit-never-leak-token-42"
        with _MockLLMServer(handle) as srv, \
             mock.patch.dict(os.environ, {"OPENAI_API_KEY": sentinel}, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                ae._invoke_llm_chat(
                    "hi",
                    llm_config={"provider": "openai", "base_url": srv.base_url},
                )
        self.assertNotIn(sentinel, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
