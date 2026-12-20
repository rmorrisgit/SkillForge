"""LLM access for the three agents: settings, providers (Ollama, mock) and a call recorder for provenance.

An LLMProvider turns (agent settings, chat messages) into text plus the facts needed to reproduce and compare runs:
the model name, its digest when the server reports one, the generation settings, wall time and token counts.
OllamaProvider talks to a local Ollama server over HTTP using only the standard library and never starts Ollama or pulls
a model; if the server or the model is missing it raises LLMUnavailable. Retries are bounded (settings["max_retries"])
with exponential back-off. MockProvider answers from a script or function so the whole workflow runs without a model.

Every call (success or failure) is appended to a CallRecorder, which the workflow writes into the run directory."""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


CHARS_PER_TOKEN = 3.8        # the same estimate as skillforge.discovery.knowledge.CHARS_PER_TOKEN (measured on recorded Qwen2.5-Coder prompts)


class LLMUnavailable(RuntimeError):
    """The server cannot be reached, the model is missing, or all bounded retries failed."""


@dataclass
class LLMResponse:
    text: str
    model: str
    digest: object = None
    duration_s: float = 0.0
    prompt_tokens: object = None
    completion_tokens: object = None
    load_s: object = None
    resident_bytes: object = None
    attempts: int = 1
    finish_reason: object = None            # Ollama's done_reason: "stop" (finished), "length" (cut off at max_tokens), ...


class CallRecorder:
    """Ordered log of every model call, with who asked (role), what settings and schema applied, and what came back.
    When attached to a JSONL path (`llm_calls.jsonl`), every call and parse annotation is flushed and fsynced immediately
    so completed calls remain recoverable after unexpected termination."""

    def __init__(self, jsonl_path=None):
        self.calls = []
        self.jsonl_path = None
        if jsonl_path:
            self.attach(jsonl_path)

    def attach(self, jsonl_path):
        """Attach an incremental JSONL log file (creates parent dir; writes any calls already buffered)."""
        self.jsonl_path = os.path.abspath(jsonl_path) if jsonl_path else None
        if self.jsonl_path and self.calls:
            for c in self.calls:
                self._append_jsonl(c)

    def _append_jsonl(self, record):
        if not self.jsonl_path:
            return
        os.makedirs(os.path.dirname(self.jsonl_path), exist_ok=True)
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        with open(self.jsonl_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    def add(self, **fields):
        fields["call_index"] = len(self.calls)
        self.calls.append(fields)
        self._append_jsonl(fields)
        return fields

    def annotate(self, call_index, **parse_fields):
        """Attach parse results to an existing call record and persist the update incrementally."""
        if not (0 <= call_index < len(self.calls)):
            return None
        call = self.calls[call_index]
        call.setdefault("parse", {}).update(parse_fields)
        if parse_fields:
            self._append_jsonl({"_patch": True, "call_index": call_index, "parse": dict(call["parse"])})
        return call


from skillforge.llm_calls import load_calls


def public_settings(settings):
    """Generation settings to record (no secrets exist in them, but keep the record to the relevant keys)."""
    keys = ("endpoint", "model", "temperature", "num_ctx", "max_tokens", "seed", "timeout_s", "max_retries", "keep_alive")
    return {k: settings[k] for k in keys}


class OllamaProvider:
    name = "ollama"

    def __init__(self, opener=None, sleep=time.sleep):
        self._open = opener or urllib.request.urlopen
        self._sleep = sleep
        self._digests = {}

    def _request(self, settings, path, payload=None, timeout=None):
        url = settings["endpoint"].rstrip("/") + path
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
        with self._open(req, timeout=timeout or settings["timeout_s"]) as r:
            return json.loads(r.read().decode("utf-8"))

    def models(self, settings):
        """The models installed at the endpoint ({name: digest}, from /api/tags). Raises OSError/ValueError when the server cannot be reached.
        Read only: nothing is pulled, loaded or started."""
        tags = self._request(settings, "/api/tags", timeout=5)
        return {m.get("name"): m.get("digest") for m in tags.get("models", []) if m.get("name")}

    def digest(self, settings):
        """The model's digest from /api/tags (None when unavailable). Cached per (endpoint, model)."""
        key = (settings["endpoint"], settings["model"])
        if key not in self._digests:
            try:
                tags = self._request(settings, "/api/tags", timeout=10)
                names = {m.get("name"): m.get("digest") for m in tags.get("models", [])}
                self._digests[key] = names.get(settings["model"]) or names.get(settings["model"] + ":latest")
            except (OSError, ValueError):
                self._digests[key] = None
        return self._digests[key]

    def complete(self, settings, messages, schema=None):
        """`schema`: a JSON schema the reply must satisfy (Ollama's structured output, the `format` request field)."""
        if not settings["model"]:
            raise LLMUnavailable("no model configured: set llm.model (or llm.agents.<role>.model) in configs/discovery.toml")
        payload = {"model": settings["model"], "messages": messages, "stream": False, "keep_alive": settings["keep_alive"],
                   "options": {"temperature": settings["temperature"], "num_ctx": settings["num_ctx"],
                               "num_predict": settings["max_tokens"], "seed": settings["seed"]}}
        if schema is not None:
            payload["format"] = schema
        last, attempts = None, settings["max_retries"] + 1
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            try:
                out = self._request(settings, "/api/chat", payload)
                text = out["message"]["content"]
                resident = None
                try:
                    ps = self._request(settings, "/api/ps", timeout=5)
                    resident = next((m.get("size") for m in ps.get("models", []) if m.get("name", "").startswith(settings["model"].split(":")[0])), None)
                except (OSError, ValueError):
                    pass
                return LLMResponse(text, settings["model"], self.digest(settings), time.perf_counter() - started,
                                   out.get("prompt_eval_count"), out.get("eval_count"),
                                   (out.get("load_duration") or 0) / 1e9, resident, attempt, out.get("done_reason"))
            except urllib.error.HTTPError as e:
                if e.code == 404:                           # model not pulled: retrying cannot help
                    raise LLMUnavailable(f"model {settings['model']!r} not found on {settings['endpoint']} (pull it with `ollama pull`)")
                last = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = f"{type(e).__name__}: {getattr(e, 'reason', e)}"
            except (KeyError, ValueError, TypeError) as e:
                last = f"malformed server response ({type(e).__name__})"
            if attempt < attempts:
                self._sleep(settings["retry_backoff_s"] * 2 ** (attempt - 1))
        raise LLMUnavailable(f"Ollama at {settings['endpoint']} failed after {attempts} attempt(s): {last}. "
                             f"Is `ollama serve` running and the model pulled?")


class MockProvider:
    """Deterministic stand-in for a model. `responder(role, messages, call_index) -> str` or a dict role -> list of
    replies (consumed in order; the last repeats). Tags every response with model "mock/<role>" so provenance shows
    the content was scripted, never generated."""
    name = "mock"

    def __init__(self, responder):
        self._responder, self._counts, self.calls = responder, {}, 0

    def complete(self, settings, messages, schema=None):
        role, started = settings["role"], time.perf_counter()
        n = self._counts[role] = self._counts.get(role, -1) + 1
        self.calls += 1
        if callable(self._responder):
            text = self._responder(role, messages, n)
        else:
            replies = self._responder[role]
            text = replies[min(n, len(replies) - 1)]
        if isinstance(text, Exception):
            raise text
        return LLMResponse(text, f"mock/{role}", "mock", time.perf_counter() - started, 0, 0, finish_reason="mock")


def origin_for(provider):
    """Provenance of what a provider produces: "llm" only for a real model backend (OllamaProvider), otherwise "mock".
    Derived from the provider object in use, never from configuration, so scripted replies cannot be labelled as discoveries."""
    return "llm" if isinstance(provider, OllamaProvider) else "mock"


@dataclass
class Agents:
    """Per-role settings + one provider + the recorder. backend objects call `invoke`."""
    provider: object
    settings: dict
    recorder: CallRecorder = field(default_factory=CallRecorder)

    def invoke(self, role, messages, meta=None, options=None):
        """One model call. `options` may carry `seed` (replaces the role's seed for this call only) and `schema` (structured output).
        The exact messages, raw reply, effective seed and finish reason are recorded with the call."""
        s, options = dict(self.settings[role]), options or {}
        if options.get("seed") is not None:
            s["seed"] = options["seed"]
        schema = options.get("schema")
        schema_sha = hashlib.sha256(json.dumps(schema, sort_keys=True).encode("utf-8")).hexdigest() if schema is not None else None
        started = time.time()
        chars = sum(len(m.get("content", "")) for m in messages)
        common = dict(role=role, settings=public_settings(s), started=started, meta=meta or {}, messages=messages, seed=s["seed"],
                      structured=schema is not None, schema=schema, schema_sha256=schema_sha,
                      prompt_chars=chars, est_prompt_tokens=int(round(chars / CHARS_PER_TOKEN)))
        try:
            r = self.provider.complete(s, messages, schema=schema) if schema is not None else self.provider.complete(s, messages)
        except LLMUnavailable as e:
            self.recorder.add(ok=False, error=str(e), **common)
            raise
        self.recorder.add(ok=True, provider=self.provider.name, model=r.model, model_digest=r.digest, duration_s=round(r.duration_s, 4),
                          load_s=r.load_s, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                          resident_bytes=r.resident_bytes, attempts=r.attempts, finish_reason=r.finish_reason, response=r.text, **common)
        return r.text
