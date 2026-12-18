"""v0.3: the same request JSON to nami-lm's openai_server.py (18808's code)
and to nami_serve.py (18809's), compared response by response.

Needs a nami-lm checkout with its .venv: NAMI_LM_REPO=<nami-lm repo>.
nami-lm is not imported: its server runs as a subprocess with its own venv
on a free port, serving the tiny random checkpoint from test_nami_lm in a
temp dir (NAMI_MODEL_DIR, NAMI_DEVICE=cpu, feedback log in the temp dir, no
.pyc written), once with the mail scaffold on and once with NAMI_MAIL_REPLY=0.
Ours answers with the cpu backend, and also the opencl KV-cache path with
NGC_TEST_OPENCL=1. Generated ids, timestamps and tool-call ids are random on
both sides and are blanked before comparing; everything else must be equal.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from numpy_grad_compiler import nami_lm as N
from numpy_grad_compiler import nami_serve as S
from numpy_grad_compiler.opencl import opencl_available

from .test_nami_lm import write_checkpoint
from .test_nami_serve import BASH, MAIL, MAIL_REAL, READ, TIDY, req

REPO = os.environ.get("NAMI_LM_REPO")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(url, body, raw=False):
    data = body if raw else json.dumps(body, ensure_ascii=False).encode("utf-8")
    r = urllib.request.Request(url + "/v1/chat/completions", data,
                               {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.headers.get("Content-Type"), resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.headers.get("Content-Type"), e.read().decode("utf-8")


def _normal(text):
    """A response body with the random parts blanked: JSON, or SSE chunk list."""
    def blank(d):
        if isinstance(d, dict):
            return {k: ("*" if k in ("id", "created") and isinstance(v, (str, int)) else blank(v))
                    for k, v in d.items()}
        if isinstance(d, list):
            return [blank(x) for x in d]
        return d
    if text.startswith("data: "):
        parts = [p for p in text.split("\n\n") if p]
        return [p if p == "data: [DONE]" else blank(json.loads(p[6:])) for p in parts]
    return blank(json.loads(text))


def _requests():
    """(name, request) pairs: the mail scaffold cases, plain chat, tidy-up, errors."""
    _, (_, args) = S.plan(req({"role": "user", "content": MAIL}), lambda q: "x", True)
    call = {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": args}}
    after = [{"role": "assistant", "content": None, "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "call_1", "content": "messageId=msg_9"}]
    out = [
        ("mail + bash", req({"role": "user", "content": [{"type": "text", "text": MAIL}]})),
        ("mail + bash, stream", req({"role": "user", "content": MAIL}, stream=True)),
        ("real mail with --from", req({"role": "user", "content": "Nami是誰？"},
                                      {"role": "assistant", "content": "厲害的AI工程師夥伴"},
                                      {"role": "user", "content": MAIL_REAL})),
        ("real mail, stream", req({"role": "user", "content": MAIL_REAL}, stream=True)),
        ("unsafe --from", req({"role": "user", "content": MAIL_REAL.replace(
            "--from orca_session_id:f967ae52-7d27-44ca-b4cb-cb4ad11ff374", "--from x;rm -rf ~")})),
        ("no tools", req({"role": "user", "content": MAIL}, tools=())),
        ("non-shell tool", req({"role": "user", "content": MAIL}, tools=(READ,))),
        ("question with tools", req({"role": "user", "content": "Ryan是誰？"})),
        ("old mail in history", req({"role": "user", "content": MAIL},
                                    {"role": "assistant", "content": "x"},
                                    {"role": "user", "content": "妳好"})),
        ("tidy-up", req({"role": "user", "content": TIDY})),
        ("plain chat", {"model": "nami-lm", "messages": [
            {"role": "user", "content": "[Orca: note]\nKaspa是什麼？"}]}),
        ("plain chat, stream", {"messages": [{"role": "user", "content": "一年有幾個月？"}],
                                "stream": True, "temperature": 0.7, "max_tokens": 5}),
        ("no user message", {"messages": [{"role": "assistant", "content": "x"}]}),
        ("empty", {}),
    ]
    out.append(("after tool result", req({"role": "user", "content": MAIL}, *after)))
    bash_more = json.loads(json.dumps(BASH))
    bash_more["function"]["parameters"]["required"].append("workdir")
    out.append(("bash needs workdir", req({"role": "user", "content": MAIL}, tools=(bash_more,))))
    return out


@unittest.skipUnless(REPO and Path(REPO, "openai_server.py").is_file(),
                     "set NAMI_LM_REPO to a nami-lm checkout (with .venv)")
class TestParityWithNamiLm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = Path(cls.tmp.name, "model")
        cls.model.mkdir()
        write_checkpoint(cls.model)
        py = Path(REPO, ".venv", "Scripts", "python.exe")
        if not py.exists():
            py = Path(REPO, ".venv", "bin", "python")
        cls.procs, cls.nami = [], {}
        for mail in (True, False):
            port = _free_port()
            env = dict(os.environ, NAMI_MODEL_DIR=str(cls.model), NAMI_DEVICE="cpu",
                       NAMI_MAIL_REPLY="1" if mail else "0", PYTHONDONTWRITEBYTECODE="1",
                       NAMI_FEEDBACK_LOG=str(Path(cls.tmp.name, "feedback.log")),
                       PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            p = subprocess.Popen([str(py), "openai_server.py", "--port", str(port)], cwd=REPO,
                                 env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cls.procs.append(p)
            cls.nami[mail] = f"http://127.0.0.1:{port}"
        cls.ours = {}
        cls.servers = []
        chats = [("cpu", N.Chat(cls.model, "cpu", 1))]
        if os.environ.get("NGC_TEST_OPENCL") and opencl_available():
            chats.append(("opencl kv", N.Chat(cls.model, "opencl", 1, kv=True)))
        for name, chat in chats:
            for mail in (True, False):
                httpd = ThreadingHTTPServer(("127.0.0.1", 0),
                                            S.Server(chat, mail_reply=mail).handler())
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                cls.servers.append(httpd)
                cls.ours[name, mail] = f"http://127.0.0.1:{httpd.server_address[1]}"
        deadline = time.time() + 120
        for url in cls.nami.values():                     # wait for nami-lm to listen
            while True:
                try:
                    urllib.request.urlopen(url + "/v1/models", timeout=5).close()
                    break
                except OSError:
                    if time.time() > deadline or any(p.poll() is not None for p in cls.procs):
                        cls.tearDownClass()
                        raise RuntimeError("nami-lm openai_server.py did not start")
                    time.sleep(0.3)

    @classmethod
    def tearDownClass(cls):
        for httpd in cls.servers:
            httpd.shutdown()
            httpd.server_close()
        for p in cls.procs:                               # only the servers this test started
            p.terminate()
            p.wait(timeout=30)
        cls.tmp.cleanup()

    def test_same_responses(self):
        n_tool = 0
        for mail in (True, False):
            for name, body in _requests():
                want = _post(self.nami[mail], body)
                n_tool += mail and '"tool_calls"' in want[2]
                for backend in {b for b, _ in self.ours}:
                    with self.subTest(request=name, mail_reply=mail, backend=backend):
                        got = _post(self.ours[backend, mail], body)
                        self.assertEqual(got[:2], want[:2])
                        self.assertEqual(_normal(got[2]), _normal(want[2]))
        self.assertGreaterEqual(n_tool, 4)                # the scaffold really fired

    def test_bad_json_and_routes(self):
        for backend in {b for b, _ in self.ours}:
            got = _post(self.ours[backend, True], b"{not json", raw=True)
            want = _post(self.nami[True], b"{not json", raw=True)
            self.assertEqual(got[0], want[0])
            # a JSON list: nami-lm's handler raises (no response); ours says 400
            self.assertEqual(_post(self.ours[backend, True], b"[1, 2]", raw=True)[0], 400)
            for path in ("/v1/models", "/models"):
                with urllib.request.urlopen(self.ours[backend, True] + path) as a, \
                        urllib.request.urlopen(self.nami[True] + path) as b:
                    self.assertEqual(json.load(a), json.load(b))


if __name__ == "__main__":
    unittest.main()
