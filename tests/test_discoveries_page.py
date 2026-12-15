"""Tests for the unified public SkillForge frontend:
  - Shared top navigation (SkillForge, Replays, Models, Discoveries, Lab)
  - Replay viewer default homepage (/) with leaderboard underneath
  - Dedicated Models page (/models and /models.html)
  - Persistent Discoveries page (/discoveries and /discoveries.html) with Capabilities and Capability Sets tabs
  - Shared Lucide capability icons loaded by both Discoveries and Skill Library
"""
import json
import os
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import server as lab_server
from lab import skills as skills_mod


class UnifiedPublicFrontendTests(unittest.TestCase):
    def test_catalogue_always_includes_registered_and_experimental_capabilities(self):
        cat = skills_mod.Catalogue().listing()
        self.assertIn("capability_kind", cat["facets"])
        entries = cat["entries"]
        self.assertGreater(len(entries), 0)
        registered = [e for e in entries if e.get("registered")]
        self.assertGreater(len(registered), 0, "expected registered capabilities to be persistently listed")
        for entry in entries:
            self.assertIn("discovered_at", entry)
            if entry["discovered_at"] is not None:
                self.assertIsInstance(entry["discovered_at"], str)

    def test_shared_navigation_models_and_leaderboard_under_replays(self):
        web_dir = os.path.join(ROOT, "pacman_gym", "web")
        for rel in (
            "index.html",
            "viewer.mjs",
            "leaderboard.mjs",
            "models.html",
            "models.mjs",
            "discoveries.html",
            "discoveries.mjs",
            os.path.join("public", "public.css"),
            os.path.join("public", "nav.mjs"),
            os.path.join("public", "ui.mjs"),
            os.path.join("public", "highlight.mjs"),
            os.path.join("public", "capability_icons.js"),
            os.path.join("public", "ability_icons.mjs"),
        ):
            self.assertTrue(os.path.isfile(os.path.join(web_dir, rel)), f"missing {rel}")

        with open(os.path.join(web_dir, "public", "nav.mjs"), encoding="utf-8") as f:
            nav_js = f.read()
        for label in ("SkillForge", "Replays", "Models", "Discoveries", "Lab"):
            self.assertIn(label, nav_js)

        with open(os.path.join(web_dir, "index.html"), encoding="utf-8") as f:
            home = f.read()
        self.assertIn('id="brand-splash"', home)
        self.assertIn('id="to-workspace"', home)
        self.assertIn('href="/models.html"', home)
        self.assertIn('href="/discoveries.html"', home)
        self.assertIn('data-nav-key="replays"', home)

        # Leaderboard lives underneath the replay viewer again
        with open(os.path.join(web_dir, "viewer.mjs"), encoding="utf-8") as f:
            viewer_js = f.read()
        self.assertIn("mountLeaderboard", viewer_js)
        self.assertIn('id="leaderboard-section"', viewer_js)

        # Discoveries stays lightweight: no links into the Lab, supports Capability Sets tab, no unused detail fetches
        with open(os.path.join(web_dir, "discoveries.mjs"), encoding="utf-8") as f:
            disc_js = f.read()
        self.assertNotIn("/skills.html", disc_js)
        with open(os.path.join(web_dir, "models.mjs"), encoding="utf-8") as f:
            self.assertNotIn("/library.html", f.read())
        self.assertIn("/api/capsets", disc_js)
        self.assertNotIn("/api/skills/parameters", disc_js)
        self.assertNotIn("/api/skills/history", disc_js)
        self.assertNotIn("/api/skills/experiments", disc_js)

        # Skill Library loads the shared capability icon module
        with open(os.path.join(ROOT, "lab", "static", "skills.html"), encoding="utf-8") as f:
            skills_html = f.read()
        self.assertIn("/public/capability_icons.js", skills_html)

    def test_server_routes_all_three_public_pages_and_apis(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), lab_server.Handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            for path, expected_snippet in (
                ("/", 'id="viewer-root"'),
                ("/models", "<h1>Models</h1>"),
                ("/models.html", "<h1>Models</h1>"),
                ("/models.mjs", "mountPublicNav"),
                ("/discoveries", "<h1>Discoveries</h1>"),
                ("/discoveries.html", "<h1>Discoveries</h1>"),
                ("/discoveries.mjs", "createAbilityIcon"),
                ("/public/public.css", ".sf-icon-grid"),
                ("/public/nav.mjs", "PUBLIC_NAV_ITEMS"),
                ("/public/ui.mjs", "sourceCategory"),
                ("/public/highlight.mjs", "highlightPython"),
                ("/public/capability_icons.js", "SkillForgeIcons"),
                ("/public/ability_icons.mjs", "createAbilityIcon"),
                ("/skills.html", "/public/capability_icons.js"),
            ):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200, path)
                    body = resp.read().decode("utf-8")
                    self.assertIn(expected_snippet, body, path)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/skills", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("entries", data)
                self.assertGreater(data["counts"]["registered"], 0)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/capsets", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                cdata = json.loads(resp.read().decode("utf-8"))
                self.assertIn("sets", cdata)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/library", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                ldata = json.loads(resp.read().decode("utf-8"))
                self.assertIn("entries", ldata)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
