"""OpenAI-compatible endpoint for nami-lm, generating on the GPU (v0.2, v0.3).

    python -m numpy_grad_compiler.nami_serve <model_dir>            # 127.0.0.1:18809
    python -m numpy_grad_compiler.nami_serve <model_dir> --backend cpu --port 9000

    curl http://127.0.0.1:18809/v1/chat/completions -H "Content-Type: application/json" \\
      -d '{"model":"nami-lm","messages":[{"role":"user","content":"Nami是誰？"}]}'

GET /v1/models, GET /health, POST /v1/chat/completions (plain JSON or
"stream": true as server-sent events). Meant as a drop-in for nami-lm's own
openai_server.py (port 18808); its request handling is copied below (and
tests/test_nami_serve_parity.py feeds the same requests to both):
  * only the last user message counts, Orca/OpenCode wrapping is stripped
    (user_says), and only the person's own last line, at most 48 characters
    (the end of it), is answered. Sampling params are accepted and ignored;
  * the Orca mail-reply scaffold (NAMI_MAIL_REPLY=0 disables): if the request
    offers a shell tool and the latest user message is an Orca mail with a
    "[Reply: orca orchestration reply --id msg_…" line, the response is one
    tool call running exactly `orca orchestration reply --id <id> [--from <id>]
    --body '<answer>'`; once that tool result is back, a plain final message;
  * the memory tidy-up no-op ("MEMORY.md unchanged").
Generation uses the KV cache (v0.3) unless --no-kv.
"""

from __future__ import annotations

import argparse
import json
import os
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

# Orca mail-reply scaffold (NAMI_MAIL_REPLY=0 disables).
#
# A ~1M-param model cannot learn tool calling, so when an agent client
# (OpenCode as the Orca bot) hands us an Orca mail with a
# "[Reply: orca orchestration reply --id msg_… --body" line and offers a shell
# tool, we deterministically answer with ONE tool call that runs exactly
#     orca orchestration reply --id <id> --body '<nami-lm answer>'
# and, once a tool result for that call is back, a plain final message.
# No other command is ever emitted.
MAIL_REPLY = os.environ.get("NAMI_MAIL_REPLY", "1") != "0"
# Orca writes "--from orca_session_id:<uuid>" between --id and --body for bots;
# the value is echoed into the command, so only a safe charset is accepted.
_REPLY_RE = re.compile(r"\[Reply: orca orchestration reply --id (msg_[0-9a-f]+)"
                       r"(?: --from ([A-Za-z0-9_:.\-]+))? --body")
MAX_REPLY_CHARS = 400
_SHELL_NAMES = ("bash", "shell", "run_shell_command", "exec", "execute",
                "terminal", "run_terminal_cmd", "powershell")


def _find_mail(messages):
    """(msg_id, from_or_None, question, index) when the LATEST user message
    is an Orca mail with a [Reply: …] line, else None. Only the last user
    message counts: older, answered mails stay in the resent chat history."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        text = _text_of(m.get("content"))
        hits = list(_REPLY_RE.finditer(text))
        if not hits:
            return None
        hit = hits[-1]
        question = _mail_question(_TAG_BLOCK.sub("", text[:hit.start()])) or ""
        return hit.group(1), hit.group(2), question, i
    return None


def _shell_tool(tools):
    """(name, properties, required) of the client's shell tool, or None."""
    cands = []
    for t in tools or []:
        f = (t or {}).get("function") or {}
        props = ((f.get("parameters") or {}).get("properties") or {})
        if "command" in props:
            cands.append((f.get("name", ""), props,
                          (f.get("parameters") or {}).get("required") or []))
    for c in cands:
        if c[0].lower() in _SHELL_NAMES:
            return c
    return cands[0] if cands else None


def _already_replied(messages, after: int, msg_id: str) -> bool:
    needle = f"orchestration reply --id {msg_id} "  # matches with or without --from
    called = set()
    for m in messages[after + 1:]:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            args = ((tc or {}).get("function") or {}).get("arguments") or ""
            if needle in (args if isinstance(args, str) else json.dumps(args)):
                called.add(tc.get("id"))
        if m.get("role") == "tool" and (m.get("tool_call_id") in called or not m.get("tool_call_id")) and called:
            return True
    return False


def shell_quote(text: str) -> str:
    """Single-quoted POSIX string, newline/control-free, length-capped."""
    clean = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in text)
    clean = re.sub(r"\s+", " ", clean).strip()[:MAX_REPLY_CHARS] or "…"
    return "'" + clean.replace("'", "'\\''") + "'"


# Orca's nightly memory tidy-up asks for MEMORY.md blocks or exactly this line;
# a Q&A model's free text there would be junk, so answer the safe no-op.
_TIDY_UP = "Tidy-up: tidy your memory"
TIDY_NOOP = "MEMORY.md unchanged"


def plan(req, answer, mail_reply=None):
    """("text", answer) or ("tool", (tool_name, arguments_json)).
    answer(question) -> str is the model; mail_reply None: MAIL_REPLY."""
    mail_reply = MAIL_REPLY if mail_reply is None else mail_reply
    messages = [m for m in (req.get("messages") or []) if isinstance(m, dict)]
    tools = req.get("tools") or []
    mail = _find_mail(messages) if mail_reply else None
    tool = _shell_tool(tools) if mail_reply else None
    # one diagnostic line per request so it is visible why the scaffold fired
    print(f"[mail-scaffold] enabled={'yes' if mail_reply else 'no'} "
          f"tools={'yes' if tools else 'no'}({len(tools)}) "
          f"shell_tool={tool[0] if tool else 'none'} "
          f"mail={mail[0] if mail else 'none'}"
          f"{' from=' + mail[1] if mail and mail[1] else ''}",
          file=sys.stderr, flush=True)
    if mail_reply and tools:
        if mail and tool:
            msg_id, sender, question, idx = mail
            reply = answer(question[-MAX_PROMPT_CHARS:]) if question else "…"
            if _already_replied(messages, idx, msg_id):
                return "text", reply
            name, props, required = tool
            frm = f"--from {sender} " if sender else ""
            args = {"command": f"orca orchestration reply --id {msg_id} {frm}"
                               f"--body {shell_quote(reply)}"}
            if "description" in props:
                args["description"] = "Reply to Orca mail with the nami-lm answer"
            for r in required:  # any other required field we cannot fill sensibly
                if r not in args:
                    return "text", reply
            return "tool", (name, json.dumps(args, ensure_ascii=False))
    last = next((_text_of(m.get("content")) for m in reversed(messages)
                 if m.get("role") == "user"), "")
    if _TIDY_UP in last and TIDY_NOOP in last:
        return "text", TIDY_NOOP
    q = last_user_text(messages)
    if not q:
        raise ValueError("no user message")
    return "text", answer(q)
# ---- end of copy ------------------------------------------------------------


class Server:
    def __init__(self, chat, mail_reply=None, model_dir=None):
        self.chat = chat
        self.mail_reply = mail_reply          # None: NAMI_MAIL_REPLY (default on)
        self.model_dir = model_dir
        self.lock = threading.Lock()      # one device graph, one call at a time

    def answer(self, question: str) -> str:
        with self.lock:
            t0 = time.perf_counter()
            text = self.chat(question).lstrip("？? ")
        print(f"[nami-gpu] {question!r} -> {text!r} ({1e3 * (time.perf_counter() - t0):.0f} ms)",
              file=sys.stderr, flush=True)
        return text

    def respond(self, req):
        """(status, body dict) or (200, SSE bytes) for one chat completion
        request: the same responses nami-lm's openai_server Handler.do_POST
        makes (ids and timestamps aside)."""
        try:
            kind, payload = plan(req, self.answer, self.mail_reply)
        except ValueError as e:
            return 400, {"error": {"message": str(e), "type": "invalid_request_error"}}
        cid, now = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        model = req.get("model") or MODEL_NAME
        if kind == "tool":
            name, args = payload
            call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                    "function": {"name": name, "arguments": args}}
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            finish, delta = "tool_calls", {"role": "assistant", "content": None,
                                           "tool_calls": [dict(call, index=0)]}
        else:
            message = {"role": "assistant", "content": payload}
            finish, delta = "stop", {"role": "assistant", "content": payload}
        if not req.get("stream"):
            return 200, {
                "id": cid, "object": "chat.completion", "created": now, "model": model,
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

        # Streaming: everything in one delta, then the finish chunk + [DONE].
        def chunk(d, fin=None):
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "created": now,
                "model": model, "choices": [{"index": 0, "delta": d,
                                             "finish_reason": fin}]},
                ensure_ascii=False) + "\n\n"
        return 200, (chunk(delta) + chunk({}, finish) + "data: [DONE]\n\n").encode("utf-8")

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
                    return self._send(200, {"ok": True, "model_dir": str(srv.model_dir),
                                            "backend": srv.chat.logits.name})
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
                code, body = srv.respond(req)
                if isinstance(body, bytes):
                    return self._send(code, body, "text/event-stream; charset=utf-8")
                self._send(code, body)

        return Handler


def main(argv=None):
    from .nami_lm import Chat
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser(description="OpenAI-compatible nami-lm on the GPU")
    ap.add_argument("model_dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--backend", default="opencl", choices=["opencl", "cpu", "numpy"])
    ap.add_argument("--no-kv", action="store_true", help="no KV cache (recompute the prefix)")
    a = ap.parse_args(argv)
    if a.port == 18808:
        raise SystemExit("18808 is nami-lm's own server; use another port")
    chat = Chat(a.model_dir, a.backend, batch=1, kv=not a.no_kv)
    print(f"nami-lm ({chat.logits.name}) OpenAI-compatible API on http://{a.host}:{a.port}/v1 "
          f"(model dir {a.model_dir}; load {chat.t_load:.1f} s, compile {chat.t_compile:.1f} s)",
          file=sys.stderr, flush=True)
    print(f"Orca mail-reply scaffold {'on' if MAIL_REPLY else 'off (NAMI_MAIL_REPLY=0)'}",
          file=sys.stderr, flush=True)
    ThreadingHTTPServer((a.host, a.port), Server(chat, model_dir=a.model_dir).handler()).serve_forever()


if __name__ == "__main__":
    main()
