"""Talking to the language model.

The rest of PatchPilot only ever calls `chat(messages, tools)`. Behind it sit
small "providers" that translate our neutral message format into each API's
own JSON, so swapping the model is a config change, not a rewrite.

Neutral message format (a list of dicts):
    {"role": "system",    "content": "..."}
    {"role": "user",      "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [{"id", "name", "args"}]}
    {"role": "tool",      "tool_call_id": "...", "name": "...", "content": "..."}

We use plain urllib instead of an SDK: fewer dependencies, and the exact HTTP
request is visible, which is easier to explain in an interview.
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 5


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list = field(default_factory=list)
    # Provider-specific copy of the assistant turn. Gemini 2.5 attaches
    # "thought signatures" to its parts that must be sent back unchanged.
    raw: object = None


def assistant_message(resp):
    """Turn a response into a neutral assistant message for the history."""
    msg = {"role": "assistant", "content": resp.text,
           "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in resp.tool_calls]}
    if resp.raw is not None:
        msg["raw"] = resp.raw
    return msg


# ---------------------------------------------------------------------------
# HTTP with retry
# ---------------------------------------------------------------------------

def post_json(url, body, headers, opener=None, sleep=time.sleep, max_retries=MAX_RETRIES):
    """POST JSON and return the decoded JSON reply.

    Rate limits (429) and server errors (5xx) are usually temporary, so we
    wait and try again with exponential backoff: 2, 4, 8, 16, 32 seconds.
    Doubling the wait gives the server room to recover instead of hammering it.
    """
    opener = opener or urllib.request.urlopen
    data = json.dumps(body).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with opener(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == max_retries:
                detail = e.read().decode("utf-8", "replace")[:500]
                raise LLMError(f"HTTP {e.code} from LLM API: {detail}") from None
            wait = 2 ** (attempt + 1)
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.isdigit():
                wait = max(wait, int(retry_after))
            print(f"[AGENT] LLM API returned {e.code}, waiting {wait}s (retry {attempt + 1}/{max_retries})",
                  flush=True)
            sleep(wait)
        except urllib.error.URLError as e:
            if attempt == max_retries:
                raise LLMError(f"cannot reach LLM API: {e.reason}") from None
            wait = 2 ** (attempt + 1)
            print(f"[AGENT] network error ({e.reason}), waiting {wait}s", flush=True)
            sleep(wait)
    raise LLMError("unreachable")


# ---------------------------------------------------------------------------
# Gemini (generativelanguage.googleapis.com, REST v1beta)
# ---------------------------------------------------------------------------

def gemini_tools(tools):
    decls = []
    for t in tools:
        d = {"name": t["name"], "description": t["description"]}
        params = t.get("parameters") or {}
        # Gemini rejects an OBJECT schema with no properties, so tools
        # without arguments (run_tests) simply omit "parameters".
        if params.get("properties"):
            p = {"type": "object", "properties": params["properties"]}
            if params.get("required"):
                p["required"] = params["required"]
            d["parameters"] = p
        decls.append(d)
    return [{"functionDeclarations": decls}]


def build_gemini_request(messages, tools, temperature=0.2):
    """Neutral messages -> Gemini generateContent request body."""
    system_parts, contents = [], []
    pending_responses = []  # consecutive tool results go into ONE user turn

    def flush():
        if pending_responses:
            contents.append({"role": "user", "parts": list(pending_responses)})
            pending_responses.clear()

    for m in messages:
        role = m["role"]
        if role == "tool":
            pending_responses.append({"functionResponse": {
                "name": m["name"], "response": {"result": m["content"]}}})
            continue
        flush()
        if role == "system":
            system_parts.append({"text": m["content"]})
        elif role == "user":
            contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        elif role == "assistant":
            raw = m.get("raw")
            if isinstance(raw, dict) and raw.get("provider") == "gemini":
                parts = raw["parts"]  # send back exactly what the model sent
            else:
                parts = []
                if m.get("content"):
                    parts.append({"text": m["content"]})
                for c in m.get("tool_calls", []):
                    parts.append({"functionCall": {"name": c["name"], "args": c["args"]}})
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
    flush()

    body = {"contents": contents, "generationConfig": {"temperature": temperature}}
    if system_parts:
        body["systemInstruction"] = {"parts": system_parts}
    if tools:
        body["tools"] = gemini_tools(tools)
    return body


def parse_gemini_response(data):
    """Gemini generateContent JSON -> LLMResponse."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
        raise LLMError(f"Gemini returned no answer ({reason})")
    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    texts, calls = [], []
    for i, part in enumerate(parts):
        if "functionCall" in part:
            fc = part["functionCall"]
            calls.append(ToolCall(id=fc.get("id") or f"call_{i}", name=fc["name"],
                                  args=fc.get("args") or {}))
        elif "text" in part and not part.get("thought"):
            texts.append(part["text"])
    if not parts and cand.get("finishReason") not in (None, "STOP"):
        texts.append(f"(model stopped: {cand.get('finishReason')})")
    return LLMResponse(text="".join(texts), tool_calls=calls,
                       raw={"provider": "gemini", "parts": parts})


class GeminiProvider:
    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key, model, opener=None, sleep=time.sleep):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is empty. Put it in patchpilot/.env "
                           "(or use PP_PROVIDER=scripted for a demo without a key).")
        self.api_key, self.model, self.opener, self.sleep = api_key, model, opener, sleep

    def chat(self, messages, tools):
        url = f"{self.BASE}/{self.model}:generateContent"
        # The key goes in a header, not the URL, so it never shows up in
        # error messages or logs that print the URL.
        data = post_json(url, build_gemini_request(messages, tools),
                         {"x-goog-api-key": self.api_key}, opener=self.opener, sleep=self.sleep)
        return parse_gemini_response(data)


# ---------------------------------------------------------------------------
# OpenAI-compatible chat/completions (Groq, OpenRouter, local servers, ...)
# ---------------------------------------------------------------------------

def build_openai_request(messages, tools, model, temperature=0.2):
    out = []
    for m in messages:
        if m["role"] == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or None}
            if m.get("tool_calls"):
                msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                                     for c in m["tool_calls"]]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    body = {"model": model, "messages": out, "temperature": temperature}
    if tools:
        body["tools"] = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tools]
    return body


def parse_openai_response(data):
    choices = data.get("choices") or []
    if not choices:
        raise LLMError(f"API returned no choices: {str(data)[:200]}")
    msg = choices[0].get("message") or {}
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_invalid_json": fn.get("arguments")}
        calls.append(ToolCall(id=c.get("id", ""), name=fn.get("name", ""), args=args))
    return LLMResponse(text=msg.get("content") or "", tool_calls=calls)


class OpenAIProvider:
    def __init__(self, api_key, model, base_url, opener=None, sleep=time.sleep):
        if not api_key:
            raise LLMError("OPENAI_API_KEY is empty (needed for PP_PROVIDER=openai)")
        self.api_key, self.model, self.base_url = api_key, model, base_url
        self.opener, self.sleep = opener, sleep

    def chat(self, messages, tools):
        data = post_json(f"{self.base_url}/chat/completions",
                         build_openai_request(messages, tools, self.model),
                         {"Authorization": f"Bearer {self.api_key}"},
                         opener=self.opener, sleep=self.sleep)
        return parse_openai_response(data)


# ---------------------------------------------------------------------------
# Scripted provider: replays a fixed list of tool calls. No network, no key.
# Used by the unit tests and for demos/benchmarks of the plumbing itself.
# ---------------------------------------------------------------------------

class ScriptedProvider:
    """Script file format:
        {"description": "...", "steps": [{"tool": "read_file", "args": {...}}, {"text": "..."}]}
    Each chat() call returns the next step. When the script runs out we call
    finish(), like a model that has given up.
    """

    def __init__(self, script_path=None, steps=None):
        if steps is None:
            if not script_path or not Path(script_path).is_file():
                raise LLMError(f"scripted provider: script not found: {script_path}")
            steps = json.loads(Path(script_path).read_text(encoding="utf-8"))["steps"]
        self.steps = list(steps)
        self.pos = 0

    def chat(self, messages, tools):
        if self.pos >= len(self.steps):
            return LLMResponse(tool_calls=[ToolCall("s-end", "finish", {"summary": "script ended"})])
        step = self.steps[self.pos]
        self.pos += 1
        if "tool" in step:
            return LLMResponse(text=step.get("text", ""),
                               tool_calls=[ToolCall(f"s-{self.pos}", step["tool"], step.get("args", {}))])
        return LLMResponse(text=step.get("text", ""))


# ---------------------------------------------------------------------------

def make_provider(settings, bug_id=None):
    """Pick the provider named by PP_PROVIDER."""
    if settings.provider == "gemini":
        return GeminiProvider(settings.gemini_api_key, settings.model)
    if settings.provider == "openai":
        return OpenAIProvider(settings.openai_api_key, settings.model, settings.openai_base_url)
    if settings.provider == "scripted":
        # One script for everything (PP_SCRIPT) or one per bug: <scripts_dir>/<bug_id>.json
        path = settings.script or os.path.join(settings.scripts_dir, f"{bug_id}.json")
        return ScriptedProvider(path)
    raise LLMError(f"unknown PP_PROVIDER '{settings.provider}' (use gemini, openai or scripted)")


def chat(messages, tools, provider):
    """The one function the agent uses. Everything provider-specific is hidden."""
    return provider.chat(messages, tools)
