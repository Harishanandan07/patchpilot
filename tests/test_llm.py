import io
import json
import unittest
import urllib.error
from pathlib import Path

from patchpilot import llm
from patchpilot.tools import TOOL_SCHEMAS

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Records requests and replays a list of results (dicts or exceptions)."""

    def __init__(self, results):
        self.results = list(results)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return FakeResponse(json.dumps(r).encode())


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(b'{"error":"x"}'))


CONVERSATION = [
    {"role": "system", "content": "You fix bugs."},
    {"role": "user", "content": "Fix median."},
    {"role": "assistant", "content": "Reading.", "tool_calls": [
        {"id": "c1", "name": "read_file", "args": {"path": "a.py"}},
        {"id": "c2", "name": "search_code", "args": {"text": "median"}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "1| def median(): ..."},
    {"role": "tool", "tool_call_id": "c2", "name": "search_code", "content": "a.py:1: def median"},
]


class GeminiTest(unittest.TestCase):
    def test_build_request(self):
        body = llm.build_gemini_request(CONVERSATION, TOOL_SCHEMAS)
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "You fix bugs."}]})
        roles = [c["role"] for c in body["contents"]]
        self.assertEqual(roles, ["user", "model", "user"])
        model_parts = body["contents"][1]["parts"]
        self.assertEqual(model_parts[0], {"text": "Reading."})
        self.assertEqual(model_parts[1], {"functionCall": {"name": "read_file", "args": {"path": "a.py"}}})
        # Both tool results are grouped into ONE user turn, in order.
        responses = body["contents"][2]["parts"]
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0]["functionResponse"]["name"], "read_file")
        self.assertEqual(responses[1]["functionResponse"]["response"], {"result": "a.py:1: def median"})

    def test_tool_declarations(self):
        decls = llm.build_gemini_request(CONVERSATION, TOOL_SCHEMAS)["tools"][0]["functionDeclarations"]
        by_name = {d["name"]: d for d in decls}
        self.assertEqual(set(by_name), {"list_files", "read_file", "search_code", "edit_file", "run_tests", "finish"})
        # run_tests takes no arguments: Gemini rejects empty OBJECT schemas.
        self.assertNotIn("parameters", by_name["run_tests"])
        self.assertEqual(by_name["edit_file"]["parameters"]["required"], ["path", "old_text", "new_text"])
        self.assertNotIn("required", by_name["list_files"]["parameters"])

    def test_parse_function_calls(self):
        resp = llm.parse_gemini_response(load("gemini_function_call.json"))
        self.assertEqual(resp.text, "Let me read the file.")  # thought part skipped
        self.assertEqual([c.name for c in resp.tool_calls], ["read_file", "search_code"])
        self.assertEqual(resp.tool_calls[0].args["end_line"], 40)
        self.assertEqual(len({c.id for c in resp.tool_calls}), 2)  # ids are unique

    def test_raw_parts_sent_back_unchanged(self):
        # Gemini 2.5 needs its thoughtSignature echoed back in the next request.
        resp = llm.parse_gemini_response(load("gemini_function_call.json"))
        msgs = [{"role": "user", "content": "hi"}, llm.assistant_message(resp)]
        body = llm.build_gemini_request(msgs, [])
        self.assertEqual(body["contents"][1]["parts"][2]["thoughtSignature"], "c2lnbmF0dXJlLWJ5dGVz")

    def test_parse_text_and_blocked(self):
        resp = llm.parse_gemini_response(load("gemini_text.json"))
        self.assertEqual(resp.text, "The bug is in median().")
        self.assertEqual(resp.tool_calls, [])
        with self.assertRaises(llm.LLMError):
            llm.parse_gemini_response(load("gemini_blocked.json"))

    def test_provider_url_and_key_header(self):
        opener = FakeOpener([load("gemini_text.json")])
        p = llm.GeminiProvider("KEY123", "gemini-2.5-flash", opener=opener)
        p.chat(CONVERSATION[:2], TOOL_SCHEMAS)
        req = opener.requests[0]
        self.assertEqual(req.full_url, "https://generativelanguage.googleapis.com/v1beta/models/"
                                       "gemini-2.5-flash:generateContent")
        self.assertNotIn("KEY123", req.full_url)  # key is in a header, not the URL
        self.assertEqual(req.get_header("X-goog-api-key"), "KEY123")
        self.assertIn("contents", json.loads(req.data))

    def test_missing_key(self):
        with self.assertRaises(llm.LLMError):
            llm.GeminiProvider("", "gemini-2.5-flash")


class RetryTest(unittest.TestCase):
    def test_retries_429_then_succeeds(self):
        waits = []
        opener = FakeOpener([http_error(429), http_error(503), {"ok": 1}])
        out = llm.post_json("https://x", {}, {}, opener=opener, sleep=waits.append)
        self.assertEqual(out, {"ok": 1})
        self.assertEqual(waits, [2, 4])  # exponential backoff

    def test_gives_up_after_max_retries(self):
        waits = []
        opener = FakeOpener([http_error(429)] * 6)
        with self.assertRaises(llm.LLMError):
            llm.post_json("https://x", {}, {}, opener=opener, sleep=waits.append)
        self.assertEqual(waits, [2, 4, 8, 16, 32])

    def test_no_retry_on_400(self):
        opener = FakeOpener([http_error(400)])
        with self.assertRaises(llm.LLMError):
            llm.post_json("https://x", {}, {}, opener=opener, sleep=lambda s: None)
        self.assertEqual(len(opener.requests), 1)


class OpenAITest(unittest.TestCase):
    def test_build_request(self):
        body = llm.build_openai_request(CONVERSATION, TOOL_SCHEMAS, "llama")
        self.assertEqual(body["model"], "llama")
        asst = body["messages"][2]
        self.assertEqual(asst["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(asst["tool_calls"][0]["function"]["arguments"]), {"path": "a.py"})
        self.assertEqual(body["messages"][3], {"role": "tool", "tool_call_id": "c1",
                                               "content": "1| def median(): ..."})
        self.assertEqual(body["tools"][0]["type"], "function")

    def test_parse(self):
        resp = llm.parse_openai_response(load("openai_tool_call.json"))
        self.assertEqual(resp.tool_calls[0].name, "edit_file")
        self.assertEqual(resp.tool_calls[0].args["new_text"], "x + 1")

    def test_provider_auth_header(self):
        opener = FakeOpener([load("openai_tool_call.json")])
        p = llm.OpenAIProvider("sk-test", "llama", "https://api.example.com/v1", opener=opener)
        p.chat(CONVERSATION[:2], TOOL_SCHEMAS)
        self.assertEqual(opener.requests[0].full_url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(opener.requests[0].get_header("Authorization"), "Bearer sk-test")


class ScriptedTest(unittest.TestCase):
    def test_replays_then_finishes(self):
        p = llm.ScriptedProvider(steps=[{"tool": "list_files", "args": {}}, {"text": "thinking"}])
        self.assertEqual(p.chat([], []).tool_calls[0].name, "list_files")
        self.assertEqual(p.chat([], []).text, "thinking")
        self.assertEqual(p.chat([], []).tool_calls[0].name, "finish")

    def test_example_scripts_are_valid(self):
        scripts = Path(__file__).resolve().parents[1] / "examples" / "scripts"
        names = {t["name"] for t in TOOL_SCHEMAS}
        for path in scripts.glob("*.json"):
            for step in json.loads(path.read_text())["steps"]:
                if "tool" in step:
                    self.assertIn(step["tool"], names, path.name)


if __name__ == "__main__":
    unittest.main()
