"""v0.3: nami_serve's Orca mail-reply scaffold and tidy-up no-op (CPU, no model).

The cases are nami-lm's tests/test_mail_reply.py (read as data, rewritten
here against plan(req, answer)); a stub stands in for the model. The same
requests go to nami-lm's own server in tests/test_nami_serve_parity.py.
"""

import json
import shlex
import unittest

from numpy_grad_compiler import nami_serve as S

# OpenCode v2.x bash tool schema (trimmed descriptions)
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Executes a given bash command",
    "parameters": {"type": "object", "required": ["command", "description"],
                   "properties": {"command": {"type": "string"},
                                  "timeout": {"type": "number"},
                                  "workdir": {"type": "string"},
                                  "description": {"type": "string"}}}}}
READ = {"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"filePath": {"type": "string"}}}}}
MAIL = """<system-reminder>You are a bot. Answer mail.</system-reminder>
──── From: ORCA_SESSION_ID:1684DF50 (orca_session_id:1684df50) (question) ────
Subject: quick question
Nami 是誰？
[Reply: orca orchestration reply --id msg_0123abcd --body '...']
────────────────────────────────────────────────────────────
[Agent mail. Status never wakes: ...]"""
MAIL_REAL = """──── From: ORCA_SESSION_ID:1684DF50-04BB-4927-B909-A7BAF10CF494 (orca_session_id:1684df50-04bb-4927-b909-a7baf10cf494) (question) ────
Subject: Nami是誰？
妳是誰？
[Payload: {"botRequest":{"from":"Nami","for":"your owner","kind":"question: answer it; the job stays theirs","answer":"orca orchestration reply --id msg_c66f5d36cebb --body '<your answer>'"}}]
[Reply: orca orchestration reply --id msg_c66f5d36cebb --from orca_session_id:f967ae52-7d27-44ca-b4cb-cb4ad11ff374 --body '...']
────────────────────────────────────────────────────────────

[Agent mail. Status never wakes: put where your work stands on your item (bot) or task (worker), and read theirs there.]"""
FROM = "orca_session_id:f967ae52-7d27-44ca-b4cb-cb4ad11ff374"
TIDY = ("[Orca: Tidy-up: tidy your memory. Reply with the new MEMORY.md blocks, or exactly "
        "\"MEMORY.md unchanged\" if nothing needs to change.]")


def req(*msgs, tools=(BASH, READ), stream=False):
    return {"model": "nami-lm", "stream": stream, "tools": list(tools),
            "messages": [{"role": "system", "content": "You are opencode. " * 500}, *msgs]}


def fake_answer(q):
    """Deterministic stand-in for the model, with characters that need quoting."""
    return f"答:{q} it's $(x) `y`"


def tool_result(args, call_id="call_1"):
    call = {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": args}}
    return [{"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call_id, "content": "messageId=msg_9"}]


def plan(r, mail_reply=True):
    return S.plan(r, fake_answer, mail_reply)


class TestMailReply(unittest.TestCase):
    def test_mail_with_shell_tool_is_one_reply_call(self):
        kind, (name, args) = plan(req({"role": "user", "content": [{"type": "text", "text": MAIL}]}))
        self.assertEqual((kind, name), ("tool", "bash"))
        a = json.loads(args)
        self.assertTrue(a["command"].startswith("orca orchestration reply --id msg_0123abcd --body '"))
        self.assertTrue(a["description"])
        argv = shlex.split(a["command"])                   # what the shell passes on
        self.assertEqual(argv[:5], ["orca", "orchestration", "reply", "--id", "msg_0123abcd"])
        self.assertEqual(argv[5:], ["--body", fake_answer("Nami 是誰？")])

    def test_final_message_after_tool_result(self):
        _, (_, args) = plan(req({"role": "user", "content": MAIL}))
        kind, text = plan(req({"role": "user", "content": MAIL}, *tool_result(args)))
        self.assertEqual((kind, text), ("text", fake_answer("Nami 是誰？")))

    def test_real_mail_echoes_from(self):
        kind, (_, args) = plan(req({"role": "user", "content": "Nami是誰？"},
                                   {"role": "assistant", "content": "厲害的AI工程師夥伴"},
                                   {"role": "user", "content": MAIL_REAL}, stream=True))
        cmd = json.loads(args)["command"]
        self.assertEqual(kind, "tool")
        self.assertEqual(shlex.split(cmd), ["orca", "orchestration", "reply", "--id",
                                            "msg_c66f5d36cebb", "--from", FROM,
                                            "--body", fake_answer("妳是誰？")])
        self.assertEqual(plan(req({"role": "user", "content": MAIL_REAL},
                                  *tool_result(args, "c2")))[0], "text")

    def test_unsafe_values_give_no_tool_call(self):
        bad = MAIL_REAL.replace("--from " + FROM, "--from x;rm -rf ~")
        self.assertEqual(plan(req({"role": "user", "content": bad}))[0], "text")
        bad_id = MAIL.replace("msg_0123abcd", "msg_01;id")
        self.assertEqual(plan(req({"role": "user", "content": bad_id}))[0], "text")

    def test_when_the_scaffold_stays_off(self):
        user = {"role": "user", "content": MAIL}
        self.assertEqual(plan(req(user, tools=()))[0], "text")            # no tools
        self.assertEqual(plan(req(user, tools=(READ,)))[0], "text")       # no shell tool
        self.assertEqual(plan(req(user), mail_reply=False)[0], "text")    # NAMI_MAIL_REPLY=0
        self.assertEqual(plan(req({"role": "user", "content": "Ryan是誰？"}))[0], "text")
        # an older, answered mail in the history does not fire again
        self.assertEqual(plan(req(user, {"role": "assistant", "content": "x"},
                                  {"role": "user", "content": "妳好"})),
                         ("text", fake_answer("妳好")))

    def test_other_required_field_falls_back_to_text(self):
        tool = json.loads(json.dumps(BASH))
        tool["function"]["parameters"]["required"].append("workdir")
        self.assertEqual(plan(req({"role": "user", "content": MAIL}, tools=(tool,)))[0], "text")

    def test_shell_quote(self):
        q = S.shell_quote("it's \"x\" $(rm -rf ~) `id`\n\tline2\x07" + "長" * 1000)
        (out,) = shlex.split(q)
        self.assertTrue(out.startswith("it's \"x\" $(rm -rf ~) `id` line2"))
        self.assertLessEqual(len(out), S.MAX_REPLY_CHARS)
        self.assertTrue(all(ord(c) >= 32 for c in out))
        self.assertEqual(S.shell_quote(" \n "), "'…'")

    def test_tidy_up_noop(self):
        self.assertEqual(plan(req({"role": "user", "content": TIDY})), ("text", S.TIDY_NOOP))
        self.assertEqual(plan(req({"role": "user", "content": TIDY}, tools=())), ("text", S.TIDY_NOOP))


class _Chat:
    """Server(chat) needs chat(question) and chat.logits.name."""
    class logits:
        name = "stub"

    def __call__(self, q):
        return "？" + fake_answer(q)


class TestResponses(unittest.TestCase):
    def test_tool_call_and_text_responses(self):
        srv = S.Server(_Chat(), mail_reply=True)
        code, body = srv.respond(req({"role": "user", "content": MAIL}))
        self.assertEqual(code, 200)
        ch = body["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertIsNone(ch["message"]["content"])
        (call,) = ch["message"]["tool_calls"]
        self.assertEqual(call["type"], "function")
        self.assertTrue(call["id"].startswith("call_"))
        code, sse = srv.respond(req({"role": "user", "content": MAIL}, stream=True))
        chunks = [json.loads(c[6:]) for c in sse.decode().split("\n\n") if c.startswith("data: {")]  # pyright: ignore[reportAttributeAccessIssue]
        self.assertEqual(chunks[0]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(chunks[1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertTrue(sse.decode().endswith("data: [DONE]\n\n"))  # pyright: ignore[reportAttributeAccessIssue]
        code, body = srv.respond(req({"role": "user", "content": "妳好"}, tools=()))
        self.assertEqual(body["choices"][0]["message"]["content"], fake_answer("妳好"))
        self.assertEqual(srv.respond({"messages": []})[0], 400)


if __name__ == "__main__":
    unittest.main()
