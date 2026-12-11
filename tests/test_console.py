"""The Lab terminal backend (lab/console.py): line positions in job output, redaction, the request checks, the restricted command set, the feed
over discovery records and LLM call records, and the HTTP routes. Temporary folders only; no job is started and the real runs/ is not written."""
import json, os, shutil, tempfile, threading, unittest, urllib.error, urllib.request
from http.server import ThreadingHTTPServer

from lab import console as C
from lab import library as L


class LineLogTests(unittest.TestCase):
    def test_positions_survive_the_bounded_buffer(self):
        log = C.LineLog(5)
        for i in range(12):
            log.append(f"l{i}")
        first, lines, nxt, start = log.since(None)
        self.assertEqual((first, lines, nxt, start), (7, ["l7", "l8", "l9", "l10", "l11"], 12, 7))
        self.assertEqual(log.since(10)[1:3], (["l10", "l11"], 12))
        self.assertEqual(log.since(2)[3], 7)                        # a reader that fell behind starts at the first kept line (the gap is reported)
        self.assertEqual(log.since(12)[1], [])
        self.assertEqual(list(log), ["l7", "l8", "l9", "l10", "l11"])  # still the deque the job queues and pages use


class RedactionTests(unittest.TestCase):
    def test_credentials_are_removed_and_token_counts_kept(self):
        r = C.redact({"api_key": "abc", "Authorization": "Bearer xyz", "prompt_tokens": 12, "nested": [{"secret": 1, "text": "key sk-ABCDEFGHIJKLMNOPQRSTUV end"}],
                      "endpoint": "https://user:pass@host/v1", "header": "Bearer abcdefghijkl"})
        self.assertEqual((r["api_key"], r["Authorization"], r["prompt_tokens"], r["nested"][0]["secret"]), ("[redacted]", "[redacted]", 12, "[redacted]"))
        self.assertNotIn("sk-ABC", r["nested"][0]["text"])
        self.assertNotIn("pass", r["endpoint"])
        self.assertNotIn("abcdefghijkl", r["header"])


class RequestCheckTests(unittest.TestCase):
    def test_other_sites_hosts_and_form_posts_are_refused(self):
        ok = {"Host": "127.0.0.1:8012"}
        self.assertIsNone(C.check_request("GET", ok))
        self.assertIsNone(C.check_request("GET", {**ok, "Origin": "http://127.0.0.1:8012"}))
        self.assertIn("origin", C.check_request("GET", {**ok, "Origin": "http://evil.example"}))
        self.assertIn("host", C.check_request("GET", {"Host": "evil.example:8012"}))
        self.assertIn("header", C.check_request("POST", {**ok, "Content-Type": "application/json"}))
        self.assertIn("JSON", C.check_request("POST", {**ok, "X-SkillForge-Console": "1", "Content-Type": "application/x-www-form-urlencoded"}))
        self.assertIsNone(C.check_request("POST", {**ok, "X-SkillForge-Console": "1", "Content-Type": "application/json"}))


class FakeJob:
    def __init__(self, jid, kind, name, lines, status="running"):
        self.id, self.kind, self.name, self.status = jid, kind, name, status
        self.command, self.created, self.started, self.finished, self.exit_code, self.error = f".\\.venv\\Scripts\\python -m x {name}", 1.0, 2.0, None, None, None
        self.log, self.log_path, self.info = C.LineLog(600), None, {}
        for x in lines:
            self.log.append(x)


class FakeWorker:
    def __init__(self, kind, jobs):
        self.kind, self.jobs = kind, jobs

    def find(self, jid):
        return next((j for j in self.jobs if j.id == jid), None)


def make_run(runs):
    d = os.path.join(runs, "lib", "discovery", "20261210-000000-abc")
    os.makedirs(os.path.join(d, "candidates", "0_s1"))
    json.dump({"run_id": "20261210-000000-abc", "started": "2026-12-10T00:00:00", "objective_source": "fixed", "input_class": "human_objective",
               "agents": {"programmer": {"model": "m1", "num_ctx": 1000}},
               "config": {"discovery": {"capability_kind": "predictive", "knowledge": "KP4R", "search": "independent", "sampling_budget": 4, "provider": "ollama"},
                          "predictive": {"protocol": "option_nav"}, "evaluation": {"ppo_relative": {"screen_only": True}}}}, open(os.path.join(d, "run.json"), "w"))
    with open(os.path.join(d, "events.jsonl"), "w") as f:
        for e in ({"t": 0.1, "kind": "objective", "name": "nav"}, {"t": 1.0, "kind": "malformed_response", "candidate": "0_s1", "attempt": 0, "role": "programmer", "problems": ["static check: x"]},
                  {"t": 2.0, "kind": "evaluated", "candidate": "0_s1", "status": "screened", "last_stage": "dev_pcf", "failed": []}):
            f.write(json.dumps(e) + "\n")
    calls = [{"call_index": 0, "role": "programmer", "ok": True, "prompt_tokens": 600, "completion_tokens": 100, "duration_s": 2.0, "started": 100.0, "finish_reason": "stop",
              "settings": {"model": "m1", "num_ctx": 1000, "api_key": "SECRET"}, "meta": {"candidate": "0_s1", "format_attempt": 1}, "provider": "ollama",
              "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}], "response": "{\"source\": \"x\"}",
              "parse": {"ok": True, "parsed": {"source": "def skill(state):\n    return None\n"}}}]
    json.dump(calls, open(os.path.join(d, "llm_calls.json"), "w"))
    json.dump({"outcome": "screened_candidate", "screened": True, "failure_category": None, "repair_attempts": 1}, open(os.path.join(d, "candidates", "0_s1", "candidate.json"), "w"))
    json.dump({"status": "screened", "screened": True, "accepted": False, "requirements": [{"name": "dev:coverage", "passed": True, "value": 0.7, "threshold": 0.3}]},
              open(os.path.join(d, "candidates", "0_s1", "evaluation.json"), "w"))
    open(os.path.join(d, "candidates", "0_s1", "skill.py"), "w").write("def skill(state):\n    return None\n")
    open(os.path.join(d, "candidates", "0_s1", "programmer_response0.txt"), "w").write("raw reply")
    return d


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        self.dir = make_run(self.runs)
        from lab import discovery as D
        self.jobs = [FakeJob(1, "train", "r1", ["[lab] .\\.venv\\Scripts\\python -m skillforge.train", "step 1", "Traceback: boom"]), FakeJob(2, "discovery", "d1", [], "queued")]
        self.ctx = {"workers": [FakeWorker("train", self.jobs[:1]), FakeWorker("discovery", self.jobs[1:])], "root": self.tmp, "runs_dir": self.runs,
                    "log_dir": os.path.join(self.tmp, "logs"), "read_json": L.read_json, "cached": L.cached, "read_progress": L.read_progress, "read_history": L.read_history,
                    "read_progress_history": lambda p: [], "capability_telemetry": lambda d, c: None, "checkpoints": lambda r: [], "discovery": D,
                    "lab_job_dir": lambda j: None, "rel": lambda p: os.path.relpath(p, self.tmp).replace(os.sep, "/")}
        C.Feed._external = {"t": 0.0, "value": None}

    def test_poll_returns_job_lines_after_the_cursor_and_watched_run_records(self):
        rel = os.path.relpath(self.dir, self.tmp).replace(os.sep, "/")
        d = C.Feed(self.ctx).poll({"watch": [rel], "external": False})
        j1 = next(j for j in d["jobs"] if j["id"] == 1)
        self.assertEqual((j1["stream"], j1["lines"][0][:6], j1["next"]), ("training", "[lab] ", 3))
        self.jobs[0].log.append("step 2")
        d2 = C.Feed(self.ctx).poll({"boot": C.BOOT, "jobs": {"1": 3}, "watch": [rel], "runs": {rel: {"e": 3, "c": 1}}, "external": False})
        self.assertEqual(next(j for j in d2["jobs"] if j["id"] == 1)["lines"], ["step 2"])
        run = d["runs"][0]
        self.assertEqual(([e["kind"] for e in run["events"]], run["calls_total"], run["header"]["knowledge"], run["header"]["screen_only"]),
                         (["objective", "malformed_response", "evaluated"], 1, "KP4R", True))
        c = run["calls"][0]
        self.assertEqual((c["role"], c["candidate"], c["repair_attempt"], round(c["context_used"], 2)), ("programmer", "0_s1", 1, 0.7))
        self.assertEqual((d2["runs"][0]["events"], d2["runs"][0]["calls"]), ([], []))   # nothing new after the cursor
        self.assertEqual([(c["candidate"], c["outcome"]) for c in run["candidates"]], [("0_s1", "screened_candidate")])
        d3 = C.Feed(self.ctx).poll({"boot": C.BOOT, "watch": [rel], "runs": {rel: {"e": 3, "c": 1, "k": run["candidates_sig"]}}, "external": False})
        self.assertIsNone(d3["runs"][0]["candidates"])                               # unchanged candidate records are not sent again

    def test_call_and_candidate_details_label_their_origin_and_redact(self):
        rel = os.path.relpath(self.dir, self.tmp).replace(os.sep, "/")
        feed = C.Feed(self.ctx)
        d = C.call_detail(feed, rel, 0)
        self.assertEqual(d["settings"]["api_key"], "[redacted]")
        self.assertEqual([m["role"] for m in d["messages"]], ["system", "user"])
        self.assertIn("source", d["parse"]["parsed"])
        with self.assertRaises(LookupError):
            C.call_detail(feed, rel, 5)
        cd = C.candidate_detail(feed, rel, "0_s1")
        self.assertTrue(cd["screened"])
        self.assertIn("not accepted, not registered", cd["claim"])
        self.assertEqual(cd["responses"][0]["text"], "raw reply")
        with self.assertRaises(LookupError):
            C.candidate_detail(feed, rel, "../x")
        with self.assertRaises(LookupError):
            C.call_detail(feed, "../../", 0)

    def test_restricted_commands(self):
        ctx = dict(self.ctx, state=lambda: {"train_jobs": [], "heavy": {"exclusive": True, "running": None}}, health=lambda: {"llm": {"available": False, "endpoint": "e"}})
        for bad in ("python -c 1", "powershell ls", ".\\.venv\\Scripts\\python -m skillforge.train", "rm -rf /", "bash"):
            with self.assertRaises(C.CliError):
                C.run_command(bad, ctx)
        with self.assertRaises(C.CliError):
            C.run_command('logs "unterminated', ctx)
        self.assertIn("table", C.run_command("help", ctx))
        self.assertEqual(C.run_command("jobs all", ctx)["table"]["rows"][0][0], 1)
        logs = C.run_command("logs 1 2", ctx)
        self.assertEqual([l["text"] for l in logs["lines"]], ["step 1", "Traceback: boom"])
        self.assertEqual(logs["lines"][1]["level"], "error")
        self.assertIn("queue", C.run_command("status", ctx)["table"]["columns"])
        os.makedirs(ctx["log_dir"])
        open(os.path.join(ctx["log_dir"], "20261210-000000_train_r1.log"), "w").write("a\nb\n")
        self.assertEqual(C.run_command("logs files", ctx)["table"]["rows"][0][0], "20261210-000000_train_r1.log")
        self.assertEqual([l["text"] for l in C.run_command("logs file 20261210-000000_train_r1.log", ctx)["lines"]], ["a", "b"])
        with self.assertRaises(C.CliError):
            C.run_command("logs file ..\\..\\secret.log", ctx)


class RouteTests(unittest.TestCase):
    def setUp(self):
        from lab import server as S
        self.S = S
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}/api/console/"

    def call(self, path, body=None, headers=None):
        h = {"Content-Type": "application/json", **({"X-SkillForge-Console": "1"} if body is not None else {}), **(headers or {})}
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None, method="POST" if body is not None else "GET", headers=h)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def test_poll_cli_and_refusals(self):
        st, d = self.call("poll?c=" + urllib.request.quote(json.dumps({"external": False})))
        self.assertEqual((st, d["format"], d["boot"]), (200, C.FORMAT, C.BOOT))
        st, d = self.call("cli", {"line": "help"})
        self.assertEqual(st, 200)
        st, d = self.call("cli", {"line": "python -c 'import os'"})
        self.assertEqual(st, 400)
        st, d = self.call("poll", headers={"Origin": "http://evil.example"})
        self.assertEqual(st, 403)
        req = urllib.request.Request(self.base + "cli", data=b'{"line":"help"}', method="POST", headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=30)
        self.assertEqual(cm.exception.code, 403)
        st, d = self.call("logfile?name=..%5C..%5Cx.log")
        self.assertEqual(st, 400)
        self.assertTrue(any("403" in e["text"] for e in C.server_since(0)[0]))      # refused requests are server warnings in the console

    def test_job_log_is_still_a_bounded_deque_with_positions(self):
        j = self.S.Job("replay", "x", ["-c", "pass"], "cmd")
        self.assertEqual(j.log.maxlen, self.S.LOG_LINES)
        j.log.append("a")
        self.assertEqual((j.log.total, list(j.log)), (1, ["a"]))


if __name__ == "__main__":
    unittest.main()
