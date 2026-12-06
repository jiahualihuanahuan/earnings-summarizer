"""Tests for Ollama error handling and transcript trimming."""

from __future__ import annotations

import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, patch

import httpx

from app.main import (
    DEFAULT_OLLAMA_NUM_CTX,
    DEFAULT_OLLAMA_TIMEOUT_S,
    LLMRequestError,
    LLMUnreachableError,
    _env_int,
    call_llm,
    format_llm_failure,
    llm_error_text,
    summarize_with_llm,
    transcript_char_budget,
    trim_transcript,
)


OLLAMA_PROMPT_TOO_LONG = (
    "the prompt is longer than the context length currently available to the "
    "model; shorten the prompt, adjust the context length in settings, or use "
    "a model with a longer context length"
)


class EnvIntTests(unittest.TestCase):
    def test_default_when_unset(self):
        with patch.dict("os.environ", {}, clear=False):
            # Ensure the name is absent.
            import os

            os.environ.pop("TEST_NUM_CTX_UNSET", None)
            self.assertEqual(
                _env_int("TEST_NUM_CTX_UNSET", DEFAULT_OLLAMA_NUM_CTX, minimum=512),
                131072,
            )

    def test_rejects_non_integer(self):
        with patch.dict("os.environ", {"TEST_NUM_CTX_BAD": "eight"}):
            with self.assertRaises(ValueError) as ctx:
                _env_int("TEST_NUM_CTX_BAD", 8192, minimum=512)
        self.assertIn("must be an integer", str(ctx.exception))

    def test_rejects_below_minimum(self):
        with patch.dict("os.environ", {"TEST_NUM_CTX_LOW": "16"}):
            with self.assertRaises(ValueError) as ctx:
                _env_int("TEST_NUM_CTX_LOW", 8192, minimum=512)
        self.assertIn("must be >= 512", str(ctx.exception))


class DefaultContextTests(unittest.TestCase):
    """Default window is sized from the 7.4 GiB measurement at 49152 with q4_0 KV."""

    GIB = 2**30
    # Jenny's measured VRAM at num_ctx=49152 with q4_0 KV, treated as GiB
    # (nvidia-smi / ollama ps figures are usually binary).
    MEASURED_AT_49152 = 7.4 * GIB
    # 2 (K,V) x 8 full-attention layers x 4 KV heads x 256 head_dim
    ELEMS_PER_TOKEN = 2 * 8 * 4 * 256
    KV_PER_TOKEN_F16 = ELEMS_PER_TOKEN * 2
    # q8_0: 34 bytes / 32 values (comparison only)
    KV_PER_TOKEN_Q8_0 = ELEMS_PER_TOKEN * 34 // 32
    # q4_0: 18 bytes / 32 values (homelab server)
    KV_PER_TOKEN_Q4_0 = ELEMS_PER_TOKEN * 18 // 32
    FIXED_PLUS_OVERHEAD = MEASURED_AT_49152 - 49152 * KV_PER_TOKEN_Q4_0
    USABLE = 9.5 * GIB  # "10 GB" card after driver/CUDA context
    # On-disk weights + projector + recurrent, used as a cross-check
    WEIGHTS = 5_629_109_120
    PROJECTOR = 921_704_832
    RECURRENT = 24 * (3 * 8192 + 128 * 128 * 32) * 4

    def test_default_is_131072_and_timeout_is_600(self):
        self.assertEqual(DEFAULT_OLLAMA_NUM_CTX, 131072)
        self.assertEqual(DEFAULT_OLLAMA_TIMEOUT_S, 600)

    def test_kv_and_state_constants(self):
        self.assertEqual(self.ELEMS_PER_TOKEN, 16384)
        self.assertEqual(self.KV_PER_TOKEN_F16, 32768)
        self.assertEqual(self.KV_PER_TOKEN_Q8_0, 17408)
        self.assertEqual(self.KV_PER_TOKEN_Q4_0, 9216)
        self.assertEqual(self.RECURRENT, 52_690_944)
        self.assertAlmostEqual(self.FIXED_PLUS_OVERHEAD / self.GIB, 6.978125, places=9)
        # KV(49152, q4_0) is ~0.42 GiB, as estimated.
        self.assertAlmostEqual(49152 * self.KV_PER_TOKEN_Q4_0 / self.GIB, 0.421875, places=9)

    def test_q4_0_default_fits_and_256k_is_tight(self):
        def total(num_ctx, kv_per_token):
            return self.FIXED_PLUS_OVERHEAD + num_ctx * kv_per_token

        default_q4 = total(DEFAULT_OLLAMA_NUM_CTX, self.KV_PER_TOKEN_Q4_0)
        max_q4 = total(262144, self.KV_PER_TOKEN_Q4_0)
        q8_128k = total(131072, self.KV_PER_TOKEN_Q8_0)
        f16_81920 = total(81920, self.KV_PER_TOKEN_F16)
        f16_65536 = total(65536, self.KV_PER_TOKEN_F16)

        self.assertAlmostEqual(default_q4 / self.GIB, 8.103125, places=9)
        self.assertAlmostEqual(max_q4 / self.GIB, 9.228125, places=9)
        self.assertAlmostEqual(q8_128k / self.GIB, 9.103125, places=9)
        self.assertAlmostEqual(f16_81920 / self.GIB, 9.478125, places=9)
        self.assertAlmostEqual(f16_65536 / self.GIB, 8.978125, places=9)

        # 128k q4_0 (the default) has more than 0.5 GiB headroom.
        self.assertGreaterEqual(self.USABLE - default_q4, 0.5 * self.GIB)
        # 256k q4_0 is under 9.5 GiB on paper but under 0.5 GiB headroom
        # (and spilled to the CPU on the 10 GB card).
        self.assertLess(max_q4, self.USABLE)
        self.assertLess(self.USABLE - max_q4, 0.5 * self.GIB)
        # f16 at 81920 is tighter than 256k q4_0; 65536 has more than 0.5 GiB.
        self.assertLess(self.USABLE - f16_81920, 0.5 * self.GIB)
        self.assertGreaterEqual(self.USABLE - f16_65536, 0.5 * self.GIB)

    def test_default_trim_budget(self):
        self.assertEqual(transcript_char_budget(DEFAULT_OLLAMA_NUM_CTX), 387_072)

    def test_typical_49k_transcript_not_trimmed_at_default(self):
        raw = "A" * 49242
        budget = transcript_char_budget(DEFAULT_OLLAMA_NUM_CTX)
        self.assertEqual(trim_transcript(raw, budget), raw)

    def test_worst_case_prompt_fits_in_default_window(self):
        # At the pessimistic 3 chars/token, trimmed text + 2048 reserve == num_ctx.
        budget = transcript_char_budget(DEFAULT_OLLAMA_NUM_CTX)
        self.assertLessEqual(budget / 3 + 2048, DEFAULT_OLLAMA_NUM_CTX)
        trimmed = trim_transcript("B" * 1_000_000, budget)
        self.assertLessEqual(len(trimmed), budget)
        self.assertIn("Middle section condensed", trimmed)


class TranscriptTrimTests(unittest.TestCase):
    def test_budget_for_default_ctx_is_under_42k(self):
        budget = transcript_char_budget(8192)
        # (8192 - 2048) * 3 = 18432
        self.assertEqual(budget, 18432)
        self.assertLess(budget, 42000)

    def test_49k_transcript_is_trimmed_within_budget(self):
        raw = "A" * 49242
        budget = transcript_char_budget(8192)
        trimmed = trim_transcript(raw, budget)
        self.assertLessEqual(len(trimmed), budget)
        self.assertTrue(trimmed.startswith("A"))
        self.assertTrue(trimmed.endswith("A"))
        self.assertIn("Middle section condensed", trimmed)

    def test_short_transcript_unchanged(self):
        raw = "hello earnings"
        self.assertEqual(trim_transcript(raw, 18432), raw)

    def test_trim_accounts_for_marker_length(self):
        raw = "H" * 1000 + "M" * 1000 + "T" * 1000
        trimmed = trim_transcript(raw, 200)
        self.assertLessEqual(len(trimmed), 200)
        self.assertIn("Middle section condensed", trimmed)


class LlmErrorTextTests(unittest.TestCase):
    def test_parses_ollama_error_object(self):
        resp = httpx.Response(
            400,
            json={"error": OLLAMA_PROMPT_TOO_LONG},
            request=httpx.Request("POST", "http://127.0.0.1:11434/api/chat"),
        )
        self.assertEqual(llm_error_text(resp), OLLAMA_PROMPT_TOO_LONG)

    def test_falls_back_to_plain_text(self):
        resp = httpx.Response(
            400,
            text="plain failure",
            request=httpx.Request("POST", "http://127.0.0.1:11434/api/chat"),
        )
        self.assertEqual(llm_error_text(resp), "plain failure")


class FormatFailureTests(unittest.TestCase):
    def test_http_error_is_not_called_unreachable(self):
        exc = LLMRequestError(OLLAMA_PROMPT_TOO_LONG, status_code=400)
        payload = format_llm_failure(exc, 49242, "http://llm.example:11434")
        self.assertNotIn("unreachable", payload["snippet"].lower())
        self.assertIn("HTTP 400", payload["snippet"])
        self.assertIn(OLLAMA_PROMPT_TOO_LONG, payload["snippet"])
        self.assertIn("HTTP 400", payload["summary_markdown"])

    def test_connection_error_is_unreachable(self):
        exc = LLMUnreachableError("ConnectError: all connection attempts failed")
        payload = format_llm_failure(exc, 100, "http://llm.example:11434")
        self.assertIn("was unreachable", payload["snippet"])
        self.assertIn("Connection Error", payload["summary_markdown"])


class _OllamaHandler(BaseHTTPRequestHandler):
    """Minimal mock of Ollama /api/chat."""

    status = 400
    body = b'{"error":"placeholder"}'
    last_payload = None

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            type(self).last_payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            type(self).last_payload = raw
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(self.body)


class CallLlmHttpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _OllamaHandler.status = 400
        _OllamaHandler.body = json.dumps({"error": OLLAMA_PROMPT_TOO_LONG}).encode()
        _OllamaHandler.last_payload = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    async def test_400_raises_request_error_with_ollama_text(self):
        with patch("app.main.USE_OLLAMA", True), patch(
            "app.main.OLLAMA_BASE_URL", self.base_url
        ), patch("app.main.OLLAMA_NUM_CTX", 8192):
            with self.assertRaises(LLMRequestError) as ctx:
                await call_llm(
                    "qwen3.5:9b",
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "A" * 100},
                    ],
                )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(str(ctx.exception), OLLAMA_PROMPT_TOO_LONG)
        payload = _OllamaHandler.last_payload
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload["model"], "qwen3.5:9b")
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertIn("think", payload)
        self.assertFalse(payload["think"])

    async def test_summarize_shows_status_and_error_not_unreachable(self):
        with patch("app.main.USE_OLLAMA", True), patch(
            "app.main.OLLAMA_BASE_URL", self.base_url
        ), patch("app.main.OLLAMA_NUM_CTX", 8192), patch(
            "app.main.resolve_model", new=AsyncMock(return_value="qwen3.5:9b")
        ):
            result = await summarize_with_llm(
                "Example Corp", "EXAM", 2026, 3, "A" * 49242
            )
        self.assertEqual(result["sentiment"], "Neutral")
        self.assertIn("HTTP 400", result["snippet"])
        self.assertIn(OLLAMA_PROMPT_TOO_LONG, result["snippet"])
        self.assertNotIn("unreachable", result["snippet"].lower())
        self.assertEqual(result["model_used"], "qwen3.5:9b")
        # The 49k transcript must have been trimmed before the request.
        sent = _OllamaHandler.last_payload
        user = sent["messages"][1]["content"]
        self.assertLess(len(user), 49242)
        self.assertIn("Middle section condensed", user)

    async def test_connection_failure_is_unreachable(self):
        # Open and immediately close a port so the URL is valid and nothing is listening.
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
        probe.close()
        closed = f"http://127.0.0.1:{closed_port}"
        with patch("app.main.USE_OLLAMA", True), patch(
            "app.main.OLLAMA_BASE_URL", closed
        ), patch("app.main.ACTIVE_LLM_URL", closed), patch(
            "app.main.resolve_model", new=AsyncMock(return_value="qwen3.5:9b")
        ):
            result = await summarize_with_llm("Example Corp", "EXAM", 2026, 3, "short")
        self.assertIn("was unreachable", result["snippet"])
        self.assertNotIn("rejected the request", result["snippet"])


if __name__ == "__main__":
    unittest.main()
