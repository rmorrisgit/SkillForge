"""Access control of the public-only deployment mode (lab/public_mode.py, applied by lab/server.py).

Public mode (SKILLFORGE_PUBLIC=1 or --public) exposes only the Replays, Models and Discoveries pages, the static files they load and their
read-only GET endpoints. Everything else is denied by default; nothing can start or manage a job. Full Lab mode is unchanged.
"""
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import public_mode as pm
from lab import server as lab_server

DENIED = pm.DENIED_MESSAGE


class ApiAllowlistTests(unittest.TestCase):
    """The pure rules: which /api/<parts> a public visitor may GET."""

    def allowed(self, path, method="GET"):
        return pm.api_allowed(method, [p for p in path.strip("/").split("/") if p])

    def test_public_pages_endpoints_are_allowed(self):
        for path in ("library", "library/local:run_1", "library/reference:abc-1.0", "library/imported:pkg", "library/bundled:x",
                     "library/reward-objectives", "library/replay/reference:abc/game_1.json", "library/replay/imported_pkg/game.json",
                     "skills", "skills/detail", "skills/source", "skills/code", "skills/evaluation",
                     "capsets", "capsets/detail", "compare", "games/run_a", "games/run_a/ep_1.json",
                     "heatmaps", "heatmaps/run_a/heat_1.json", "replay/rewards"):
            self.assertTrue(self.allowed(path), path)

    def test_lab_endpoints_are_denied(self):
        for path in ("state", "health", "info", "reward-source", "validate", "queue", "configs", "configs/save", "pause", "clear", "live",
                     "live/run_a", "runs", "results", "training/run_a", "jobs/1", "jobs/1/log", "jobs/1/stop", "jobs/1/remove", "evaluate",
                     "heatmap", "replay-plan", "replay", "discovery", "discovery/start", "discovery/presets", "workspace/inventory",
                     "workspace/archive", "console/cli", "capabilities", "capabilities/libraries",
                     "library/examples", "library/settings", "library/config", "library/export", "library/import", "library/reward-source",
                     "library/local:run/reward-source", "library/local:run/extra",
                     "skills/history", "skills/prompt", "skills/parameters", "skills/diff", "skills/compare", "skills/manifests",
                     "skills/manifest", "skills/experiments", "skills/experiment", "skills/export", "skills/run-export", "skills/import",
                     "capsets/archived", "capsets/meta", "capsets/delete", "games/run_a/ep_1.json/x", "heatmaps/run_a",
                     "compare/x", "replay/other", ""):
            self.assertFalse(self.allowed(path), path)

    def test_ids_cannot_smuggle_a_path(self):
        for bad in ("library/../state", "library/local:../../etc", "library/replay/../x/y.json", "games/../runs", "games/run_a/../../x.json",
                    "library/replay/local:a/b/c.json", "heatmaps/../x/y"):
            self.assertFalse(self.allowed(bad), bad)
        self.assertFalse(pm.api_allowed("GET", ["library", "local:../x"]))
        self.assertFalse(pm.api_allowed("GET", ["library", ".."]))

    def test_only_get_and_head(self):
        for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
            self.assertFalse(pm.api_allowed(method, ["library"]), method)
            self.assertFalse(pm.api_allowed(method, ["queue"]), method)


class StaticAllowlistTests(unittest.TestCase):
    def test_public_files_are_allowed(self):
        for path in ("/", "/index.html", "/models", "/models.html", "/discoveries", "/discoveries.html", "/viewer.mjs", "/viewer.css",
                     "/models.mjs", "/discoveries.mjs", "/leaderboard.mjs", "/rewards_card.mjs", "/activity.mjs", "/replay.mjs",
                     "/pacman_wasm.js", "/pacman_core.wasm", "/pacman_core_strict.wasm", "/favicon.svg", "/heatoverlay.js",
                     "/public/public.css", "/public/nav.mjs", "/public/theme.js", "/public/reward_objectives.mjs",
                     "/vendor/chart.umd.min.js", "/replays/index.json", "/replays/game_1.json", "/healthz", "/leaderboard"):
            self.assertTrue(pm.static_allowed(path), path)

    def test_lab_pages_scripts_and_developer_files_are_denied(self):
        for path in ("/experiments.html", "/library.html", "/runs.html", "/overview.html", "/compare.html", "/evaluation.html",
                     "/discovery.html", "/skills.html", "/replay.html", "/lab.js", "/shell.js", "/style.css", "/console.js", "/workspace.js",
                     "/package.json", "/activity_check.mjs", "/parity.mjs", "/trace.json", "/deaths.mjs", "/capabilities.html",
                     "/public/", "/public", "/replays/", "/vendor/", "/replays/../x.json", "/public/../viewer.mjs", "/../lab/server.py",
                     "/lab/server.py", "/runs/x/config.json", "/configs/default.toml", "/.git/config", "/render.yaml", "/requirements.txt",
                     "/public/%2e%2e/lab.js", "/public\\public.css", "//etc/passwd", "/public/x.py", "/public/a/b.css"):
            self.assertFalse(pm.static_allowed(path), path)


class EnvironmentTests(unittest.TestCase):
    def test_enabled_reads_the_variable(self):
        for v in ("1", "true", "TRUE", "yes", "on", " 1 "):
            self.assertTrue(pm.enabled({pm.ENV_VAR: v}), v)
        for v in ("", "0", "false", "no", "off", "public"):
            self.assertFalse(pm.enabled({pm.ENV_VAR: v}), v)
        self.assertFalse(pm.enabled({}))


class ServerCase(unittest.TestCase):
    """A real server on a loopback port with an empty temporary runs/ folder (nothing in the checkout's runs/ is touched)."""
    public = True

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for p in (mock.patch.object(lab_server, "PUBLIC_MODE", self.public), mock.patch.object(lab_server, "RUNS_DIR", self.tmp)):
            p.start()
            self.addCleanup(p.stop)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), lab_server.Handler)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.port = self.srv.server_address[1]
        self.jobs_before = self.job_count()

    def job_count(self):
        return sum(len(w.jobs) for w in lab_server.JOB_WORKERS)

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            r = conn.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            conn.close()

    def denied_json(self, data):
        try:
            return json.loads(data).get("error") == DENIED
        except ValueError:
            return False


class PublicModeServerTests(ServerCase):
    public = True

    def test_public_pages_and_assets_are_served(self):
        for path, snippet in (("/", b'id="viewer-root"'), ("/index.html", b'id="viewer-root"'), ("/models", b"<h1>Models</h1>"),
                              ("/models.html", b"<h1>Models</h1>"), ("/discoveries", b"<h1>Discoveries</h1>"),
                              ("/discoveries.html", b"<h1>Discoveries</h1>"), ("/models.mjs", b"mountPublicNav"),
                              ("/public/public.css", b".sf-icon-grid"), ("/public/nav.mjs", b"PUBLIC_NAV_ITEMS"),
                              ("/viewer.mjs", b"createPlayer"), ("/replays/index.json", b"replays"), ("/healthz", b"ok")):
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn(snippet, body, path)

    def test_the_lab_button_is_not_in_the_replays_page(self):
        _, _, body = self.request("GET", "/")
        self.assertNotIn(b'<a id="to-workspace"', body)                  # the link itself; the page's guarded script that looks it up stays
        self.assertNotIn(b"/experiments.html", body)
        for path in ("/", "/index.html", "/models", "/models.html", "/discoveries", "/discoveries.html"):
            _, _, body = self.request("GET", path)                         # every public page is marked, so the shared nav builds no Lab link
            self.assertRegex(body, rb'<html data-sf-public="1"[ >]', path)
        _, _, nav = self.request("GET", "/public/nav.mjs")
        self.assertIn(b"dataset.sfPublic", nav)
        self.assertEqual(self.request("GET", "/api/state")[0], 404)        # and even an old copy of the nav finds no Lab behind the site

    def test_the_replay_index_lists_only_replays_that_exist(self):
        web = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, web, ignore_errors=True)
        os.makedirs(os.path.join(web, "replays"))
        with open(os.path.join(web, "replays", "here.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        with open(os.path.join(web, "replays", "index.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "skillforge-replay-index/1", "replays": [
                {"file": "here.json", "title": "present"}, {"file": "gone.json", "title": "missing"}, {"file": "../escape.json"}, "junk"]}, f)
        with mock.patch.object(lab_server, "WEB_DIR", web):
            status, _, body = self.request("GET", "/replays/index.json")
            self.assertEqual(status, 200)
            self.assertEqual([e["file"] for e in json.loads(body)["replays"]], ["here.json"])
            for name in ("index.json", "index.local.json"):                # no index, or an unreadable one, is an empty list
                with open(os.path.join(web, "replays", name), "w", encoding="utf-8") as f:
                    f.write("{not json")
                status, _, body = self.request("GET", "/replays/" + name)
                self.assertEqual((status, json.loads(body)["replays"]), (200, []), name)
            os.remove(os.path.join(web, "replays", "index.local.json"))
            self.assertEqual(json.loads(self.request("GET", "/replays/index.local.json")[2])["replays"], [])

    def test_only_published_models_and_recordings_are_offered(self):
        """This machine's runs/ (and imports, and index.local.json) never reach the public site, even when a local run shares a reference run's name."""
        os.makedirs(os.path.join(self.tmp, "local_run", "replays"))
        with open(os.path.join(self.tmp, "local_run", "config.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        with open(os.path.join(self.tmp, "local_run", "replays", "final__sto_fixed__spread__ep0.json"), "w", encoding="utf-8") as f:
            json.dump({"actions": [], "outcome": {}}, f)
        self.assertNotIn("local_run", lab_server.run_names())
        self.assertFalse(lab_server.is_reference_run("local_run"))
        for path in ("/api/games/local_run", "/api/games/local_run/final__sto_fixed__spread__ep0.json"):
            self.assertEqual(self.request("GET", path)[0], 404, path)
        entries = [{"id": "local:a", "source": "local"}, {"id": "imported:b", "source": "imported"},
                   {"id": "reference:c", "source": "reference"}, {"id": "bundled:d", "source": "bundled"}]
        with mock.patch.object(lab_server.library_mod.Library, "entries", return_value=entries), \
                mock.patch.object(lab_server, "with_actions", side_effect=lambda lib, e: e):
            ids = [e["id"] for e in json.loads(self.request("GET", "/api/library")[2])["entries"]]
        self.assertEqual(ids, ["reference:c", "bundled:d"])
        for path in ("/api/library/local:a", "/api/library/imported:b", "/api/library/replay/imported_pkg/game.json",
                     "/api/library/replay/local:a/game.json"):
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertTrue(self.denied_json(body), path)
        web = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, web, ignore_errors=True)
        os.makedirs(os.path.join(web, "replays"))
        for name in ("mine.json", "index.local.json"):
            with open(os.path.join(web, "replays", name), "w", encoding="utf-8") as f:
                json.dump({"replays": [{"file": "mine.json"}]} if name.startswith("index") else {}, f)
        with mock.patch.object(lab_server, "WEB_DIR", web):
            self.assertEqual(json.loads(self.request("GET", "/replays/index.local.json")[2])["replays"], [])

    def test_the_public_pages_never_link_into_the_lab(self):
        """The leaderboard opens recorded games in the viewer and never navigates to a Lab page; the viewer's empty list says nothing about the Lab."""
        with open(os.path.join(ROOT, "pacman_gym", "web", "leaderboard.mjs"), encoding="utf-8") as f:
            lb = f.read()
        self.assertIn("publicSite && isLabPage(rep.url)", lb)
        self.assertIn("/api/games/${encodeURIComponent(row.e.name)}/${encodeURIComponent(row.gameFile)}", lb)
        self.assertIn('const watchUrl = row.origin === "games" && row.gameFile', lb)       # a Watch button for recorded games in both modes
        with open(os.path.join(ROOT, "pacman_gym", "web", "viewer.mjs"), encoding="utf-8") as f:
            viewer = f.read()
        self.assertIn("No replays have been published yet", viewer)
        self.assertIn("publicSite: PUBLIC_SITE", viewer)
        self.assertIn("hasLab: hasLab && !PUBLIC_SITE", viewer)
        _, _, body = self.request("GET", "/?load=x&config=y")             # the old Lab deep links do not redirect into the Lab
        self.assertIn(b'id="viewer-root"', body)

    def test_the_public_apis_work(self):
        for path, key in (("/api/library", "entries"), ("/api/library/reward-objectives", "objectives"), ("/api/skills", "entries"),
                          ("/api/capsets", "sets")):
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn(key, json.loads(body), path)

    def test_allowed_endpoints_report_their_own_errors_not_the_denial(self):
        for path in ("/api/compare?runs=no_such_run", "/api/games/no_such_run", "/api/library/reference:no_such_run", "/api/skills/detail?id=none",
                     "/api/replay/rewards?file=none.json"):
            status, _, body = self.request("GET", path)
            self.assertFalse(self.denied_json(body), f"{path} was refused by the public gate")
            self.assertIn(status, (200, 400, 404, 503), path)

    def test_lab_pages_and_scripts_are_denied(self):
        for path in ("/experiments.html", "/library.html", "/runs.html", "/overview.html", "/compare.html", "/evaluation.html",
                     "/discovery.html", "/skills.html", "/replay.html", "/lab.js", "/shell.js", "/style.css", "/console.js",
                     "/capabilities.html", "/live.html", "/heatmaps.html", "/package.json", "/activity_check.mjs", "/parity.mjs",
                     "/public/", "/replays/", "/vendor/", "/lab/server.py", "/%2e%2e/lab/server.py", "/public/..%2flab.js",
                     "/runs/x/config.json", "/.git/config", "/render.yaml"):
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertTrue(self.denied_json(body), path)

    def test_lab_apis_are_denied(self):
        for path in ("/api/state", "/api/health", "/api/info", "/api/reward-source", "/api/configs", "/api/configs/x", "/api/live",
                     "/api/runs", "/api/results", "/api/training/x", "/api/jobs/1/log", "/api/discovery/presets", "/api/discovery/state",
                     "/api/workspace/inventory", "/api/console/state", "/api/capabilities", "/api/library/examples", "/api/library/settings",
                     "/api/library/config?id=local:x", "/api/library/export?id=local:x", "/api/library/reward-source?id=local:x",
                     "/api/skills/history?id=x", "/api/skills/export?id=x", "/api/skills/manifests", "/api/capsets/archived",
                     "/api/library/..%2fstate", "/api/nothing"):
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertTrue(self.denied_json(body), path)

    def test_every_write_is_refused_and_no_job_is_created(self):
        for path in ("/api/queue", "/api/validate", "/api/evaluate", "/api/heatmap", "/api/games", "/api/replay", "/api/replay-plan",
                     "/api/pause", "/api/clear", "/api/configs/save", "/api/library/import", "/api/skills/import", "/api/skills/run-import",
                     "/api/discovery/start", "/api/jobs/1/stop", "/api/jobs/1/remove", "/api/jobs/1/up", "/api/capsets/delete",
                     "/api/capsets/archive", "/api/workspace/archive", "/api/console/cli", "/api/capabilities/launch", "/", "/models.html"):
            status, headers, body = self.request("POST", path, {"objective": "score", "timesteps": 1000, "seed": 1, "name": "x"})
            self.assertEqual(status, 405, path)
            self.assertEqual(headers.get("Allow"), "GET, HEAD", path)
            self.assertTrue(self.denied_json(body), path)
        for method in ("PUT", "DELETE", "PATCH", "OPTIONS"):
            for path in ("/api/queue", "/api/library", "/models.html"):
                status, _, _ = self.request(method, path, {})
                self.assertEqual(status, 405, f"{method} {path}")
        self.assertEqual(self.job_count(), self.jobs_before)
        self.assertFalse(lab_server.TRAIN.paused)

    def test_head_requests_follow_the_same_rules(self):
        self.assertEqual(self.request("HEAD", "/models.html")[0], 200)
        self.assertEqual(self.request("HEAD", "/experiments.html")[0], 404)
        self.assertEqual(self.request("HEAD", "/lab.js")[0], 404)

    def test_the_leaderboard_link_goes_to_the_public_replays_page(self):
        status, headers, _ = self.request("GET", "/leaderboard")
        self.assertEqual(status, 302)
        self.assertTrue(headers["Location"].startswith("/?mode=replay"))

    def test_security_headers_are_set(self):
        _, headers, _ = self.request("GET", "/models.html")
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")

    def test_the_denial_gives_nothing_away(self):
        _, _, a = self.request("GET", "/api/jobs/1/log")
        _, _, b = self.request("GET", "/api/definitely/not/a/route")
        self.assertEqual(a, b)


class FullLabModeTests(ServerCase):
    """The default mode keeps every Lab page and API (and none of the public-mode headers)."""
    public = False

    def test_lab_pages_and_apis_still_work(self):
        for path in ("/experiments.html", "/library.html", "/runs.html", "/lab.js", "/style.css", "/models.html", "/discoveries.html", "/"):
            self.assertEqual(self.request("GET", path)[0], 200, path)
        for path in ("/api/state", "/api/health", "/api/info", "/api/library", "/api/skills", "/api/library/examples", "/api/runs"):
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 200, path)
            json.loads(body)

    def test_the_index_keeps_its_lab_button_and_the_old_redirects(self):
        _, _, body = self.request("GET", "/")
        self.assertIn(b'<a id="to-workspace"', body)
        for path in ("/", "/models.html", "/discoveries.html"):
            self.assertNotIn(b"data-sf-public", self.request("GET", path)[2], path)
        status, headers, _ = self.request("GET", "/?load=x")
        self.assertEqual(status, 302)
        self.assertTrue(headers["Location"].startswith("/experiments.html"))

    def test_local_runs_are_still_offered_in_the_lab(self):
        os.makedirs(os.path.join(self.tmp, "local_run"))
        with open(os.path.join(self.tmp, "local_run", "config.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        self.assertIn("local_run", lab_server.run_names())

    def test_posts_are_routed_not_refused(self):
        status, _, body = self.request("POST", "/api/validate", {"objective": "no_such_objective"})
        self.assertNotIn(status, (404, 405))
        self.assertFalse(self.denied_json(body))

    def test_no_public_headers(self):
        _, headers, _ = self.request("GET", "/models.html")
        self.assertNotIn("X-Frame-Options", headers)


class DeploymentTests(unittest.TestCase):
    def test_public_runtime_is_light(self):
        """The server starts and answers the public endpoints with only numpy installed: no torch, gymnasium or stable-baselines3 is imported."""
        code = (
            "import sys, json, threading, http.client\n"
            "from http.server import ThreadingHTTPServer\n"
            "from lab import server\n"
            "assert server.PUBLIC_MODE\n"
            "srv = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)\n"
            "threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
            "for path in ('/api/library', '/api/skills', '/api/capsets', '/api/library/reward-objectives', '/models.html', '/healthz'):\n"
            "    c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=60); c.request('GET', path)\n"
            "    r = c.getresponse(); r.read(); assert r.status == 200, (path, r.status)\n"
            "heavy = [m for m in ('torch', 'stable_baselines3', 'sb3_contrib', 'gymnasium', 'pandas', 'scipy', 'matplotlib') if m in sys.modules]\n"
            "print(json.dumps(heavy))\n")
        env = dict(os.environ, **{pm.ENV_VAR: "1"})
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(json.loads(out.stdout.strip().splitlines()[-1]), [])

    def test_the_runtime_requirements_are_minimal(self):
        with open(os.path.join(ROOT, "requirements-public.txt"), encoding="utf-8") as f:
            lines = [ln.split("#", 1)[0].strip() for ln in f]
        pkgs = [re.split(r"[<>=!~ ]", ln, maxsplit=1)[0].lower() for ln in lines if ln]
        self.assertEqual(pkgs, ["numpy"])

    def test_the_render_blueprint(self):
        with open(os.path.join(ROOT, "render.yaml"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("runtime: python", text)
        self.assertRegex(text, r"key: SKILLFORGE_PUBLIC\s+value: \"1\"")
        self.assertIn("requirements-public.txt", text)
        self.assertIn("deploy/build_public.py", text)
        self.assertIn("python -m lab.server --public", text)
        self.assertIn("healthCheckPath: /healthz", text)
        self.assertNotIn("requirements.txt &&", text)                      # the training stack is not installed

    def test_the_build_script_imports(self):
        out = subprocess.run([sys.executable, "-c", "import importlib.util as u; s = u.spec_from_file_location('b', 'deploy/build_public.py'); "
                              "m = u.module_from_spec(s); s.loader.exec_module(m); assert callable(m.main)"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-1500:])


if __name__ == "__main__":
    unittest.main()
