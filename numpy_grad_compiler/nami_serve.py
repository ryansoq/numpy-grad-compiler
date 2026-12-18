"""OpenAI-compatible endpoint for nami-lm, generating on the GPU (v0.2).

    python -m numpy_grad_compiler.nami_serve <model_dir>            # 127.0.0.1:18809
    python -m numpy_grad_compiler.nami_serve <model_dir> --backend cpu --port 9000

    curl http://127.0.0.1:18809/v1/chat/completions -H "Content-Type: application/json" \\
      -d '{"model":"nami-lm","messages":[{"role":"user","content":"Nami是誰？"}]}'

GET /v1/models, GET /health, POST /v1/chat/completions (plain JSON or
"stream": true as server-sent events). Same answers as nami-lm's own
openai_server.py (port 18808), whose request preprocessing is copied below:
only the last user message counts, Orca/OpenCode wrapping is stripped
(user_says), and only the person's own last line, at most 48 characters
(the end of it), is answered. Sampling params are accepted and ignored.
Not copied: nami-lm's Orca mail-reply tool-call scaffold and the memory
tidy-up no-op; a request with tools gets a plain text answer here.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_NAME = "nami-lm"
PORT = 18809
MAX_PROMPT_CHARS = 48  # nami-lm context is 64 tokens incl. the answer

# ---- copied from nami-lm openai_server.py --------------------------------
_TAG_BLOCK = re.compile(r"<([A-Za-z_][\w-]*)[^>]*>.*?</\1>", re.S)
_NOTE = re.compile(r"^\[(?:Orca|Agent mail|Payload|Reply)\b.*?\]\s*$", re.M | re.S)
_DATA_BLOCK = re.compile(r"^<<<[ \t]*$.*?^>>>[ \t]*$", re.M | re.S)
_MAIL_HDR = re.compile(r"^─+\s*From:")


def _mail_question(text: str) -> str | None:
    """Question of the last "──── From: …" mail block: the first body line
    after Subject (skipping [..] lines), else the Subject. None if no mail."""
    lines = text.splitlines()
    hdrs = [k for k, ln in enumerate(lines) if _MAIL_HDR.match(ln.strip())]
    if not hdrs:
        return None
    subject, body = "", []
    for ln in lines[hdrs[-1] + 1:]:
        ln = ln.strip()
        if ln.startswith("─"):
            break
        if not ln or ln.startswith("["):
            continue
        if ln.lower().startswith("subject:"):
            subject = ln.split(":", 1)[1].strip()
        else:
            body.append(ln)
    return body[0] if body else subject


def user_says(text: str) -> str:
    """What the person said in one user message, without Orca/OpenCode
    wrapping. Falls back to the last non-empty line."""
    text = _TAG_BLOCK.sub("", text or "")
    q = _mail_question(text)
    if q:
        return q
    stripped = _NOTE.sub("", _DATA_BLOCK.sub("", text))
    lines = [ln.strip() for ln in stripped.splitlines()
             if ln.strip() and not ln.strip().startswith("Orca: ")]
    if not lines:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _text_of(content) -> str:
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type", "text") == "text")
    return content if isinstance(content, str) else ""


def last_user_text(messages) -> str:
    """The question to answer: the last user message only, the person's own
    line, capped to the last MAX_PROMPT_CHARS characters."""
    for m in reversed(messages or []):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        q = user_says(_text_of(m.get("content")))
        if q:
            return q[-MAX_PROMPT_CHARS:]
    return ""
# ---- end of copy ------------------------------------------------------------


class Server:
    def __init__(self, chat):
        self.chat = chat
        self.lock = threading.Lock()      # one device graph, one call at a time

    def answer(self, question: str) -> str:
        with self.lock:
            return self.chat(question).lstrip("？? ")

    def handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                print(f"{self.address_string()} {fmt % args}", file=sys.stderr)

            def _send(self, code, body, ctype="application/json; charset=utf-8"):
                b = body if isinstance(body, bytes) else json.dumps(
                    body, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _err(self, code, msg):
                self._send(code, {"error": {"message": msg, "type": "invalid_request_error"}})

            def do_GET(self):
                path = self.path.split("?")[0].rstrip("/")
                if path in ("/v1/models", "/models"):
                    return self._send(200, {"object": "list", "data": [{
                        "id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "nami"}]})
                if path in ("", "/health", "/v1/health"):
                    return self._send(200, {"ok": True, "backend": srv.chat.logits.name})
                self._err(404, f"no route {self.path}")

            def do_POST(self):
                path = self.path.split("?")[0].rstrip("/")
                if path not in ("/v1/chat/completions", "/chat/completions"):
                    return self._err(404, f"no route {self.path}")
                try:
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                    if not isinstance(req, dict):
                        raise ValueError("body must be a JSON object")
                except (ValueError, UnicodeDecodeError) as e:
                    return self._err(400, f"bad JSON: {e}")
                q = last_user_text([m for m in (req.get("messages") or []) if isinstance(m, dict)])
                if not q:
                    return self._err(400, "no user message")
                t0 = time.perf_counter()
                text = srv.answer(q)
                print(f"[nami-gpu] {q!r} -> {text!r} ({1e3 * (time.perf_counter() - t0):.0f} ms)",
                      file=sys.stderr, flush=True)
                cid, now = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
                model = req.get("model") or MODEL_NAME
                message = {"role": "assistant", "content": text}
                if not req.get("stream"):
                    return self._send(200, {
                        "id": cid, "object": "chat.completion", "created": now, "model": model,
                        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})

                def chunk(d, fin=None):
                    return "data: " + json.dumps({
                        "id": cid, "object": "chat.completion.chunk", "created": now,
                        "model": model, "choices": [{"index": 0, "delta": d,
                                                     "finish_reason": fin}]},
                        ensure_ascii=False) + "\n\n"
                body = (chunk(message) + chunk({}, "stop") + "data: [DONE]\n\n").encode("utf-8")
                self._send(200, body, "text/event-stream; charset=utf-8")

        return Handler


def main(argv=None):
    from .nami_lm import Chat
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="OpenAI-compatible nami-lm on the GPU")
    ap.add_argument("model_dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--backend", default="opencl", choices=["opencl", "cpu", "numpy"])
    a = ap.parse_args(argv)
    if a.port == 18808:
        raise SystemExit("18808 is nami-lm's own server; use another port")
    chat = Chat(a.model_dir, a.backend, batch=1)
    print(f"nami-lm ({chat.logits.name}) OpenAI-compatible API on http://{a.host}:{a.port}/v1 "
          f"(model dir {a.model_dir}; load {chat.t_load:.1f} s, compile {chat.t_compile:.1f} s)",
          file=sys.stderr, flush=True)
    ThreadingHTTPServer((a.host, a.port), Server(chat).handler()).serve_forever()


if __name__ == "__main__":
    main()
