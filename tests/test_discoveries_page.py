"""Tests for the unified public SkillForge frontend:
  - Shared top navigation (SkillForge, Replays, Models, Discoveries, Lab)
  - Replay viewer default homepage (/) with leaderboard underneath
  - Dedicated Models page (/models and /models.html)
  - Persistent Discoveries page (/discoveries and /discoveries.html) with Capabilities and Capability Sets tabs
  - Shared Lucide capability icons loaded by both Discoveries and Skill Library
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import capsets as capsets_mod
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

        # Models and Discoveries also render the shared navbar directly in initial HTML (no empty #public-nav flash)
        for fname, active_key in (("models.html", "models"), ("discoveries.html", "discoveries")):
            with open(os.path.join(web_dir, fname), encoding="utf-8") as f:
                page_html = f.read()
            self.assertIn('<header class="sf-topnav" role="banner">', page_html, fname)
            self.assertIn(f'class="sf-nav-link active"', page_html, fname)
            self.assertIn(f'data-nav-key="{active_key}" aria-current="page"', page_html, fname)
            self.assertIn('SFTheme.syncButton(document.getElementById("sf-theme-toggle")', page_html, fname)

        # Leaderboard lives underneath the replay viewer again
        with open(os.path.join(web_dir, "viewer.mjs"), encoding="utf-8") as f:
            viewer_js = f.read()
        self.assertIn("mountLeaderboard", viewer_js)
        self.assertIn('id="leaderboard-section"', viewer_js)
        # Replay catalogue shows a simple Loading… placeholder until enrichment completes
        self.assertIn('el("div", "afoot", "Loading…")', viewer_js)
        self.assertIn("if (!listReady) showListLoading();", viewer_js)
        self.assertIn("if (!listReady || !listEntries.length) return;", viewer_js)
        # Legacy WASM is loaded lazily (never top-level awaited) so missing .wasm cannot brick splash/Replays init
        self.assertNotIn('const wasm = await (await fetch(new URL("pacman_core.wasm"', viewer_js)
        self.assertIn("async function loadLegacyWasm()", viewer_js)

        # Discoveries & Models gate dev-only Lab library links behind IS_PUBLIC (never rendered in --public mode)
        with open(os.path.join(web_dir, "discoveries.mjs"), encoding="utf-8") as f:
            disc_js = f.read()
        self.assertIn('const IS_PUBLIC = document.documentElement.dataset.sfPublic === "1";', disc_js)
        self.assertIn("IS_PUBLIC\n    ? null", disc_js)
        with open(os.path.join(web_dir, "models.mjs"), encoding="utf-8") as f:
            models_js = f.read()
        self.assertIn('const IS_PUBLIC = document.documentElement.dataset.sfPublic === "1";', models_js)
        self.assertIn("IS_PUBLIC\n    ? null", models_js)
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

    def test_capset_display_name_strips_hash_suffix_in_public_discoveries_only(self):
        web_dir = os.path.join(ROOT, "pacman_gym", "web")
        with open(os.path.join(web_dir, "discoveries.mjs"), encoding="utf-8") as f:
            disc_js = f.read()
        self.assertIn('el("span", { class: "sf-set-card-name" }, capsetDisplayName(s))', disc_js)
        self.assertIn('el("h2", {}, capsetDisplayName(s))', disc_js)
        self.assertIn("dataset: { setId: s.id }", disc_js)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        ui_path = os.path.join(web_dir, "public", "ui.mjs")
        live_sets = capsets_mod.CapabilitySets().listing()["sets"]
        node_script = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const { capsetDisplayName } = await import(pathToFileURL(process.argv[1]).href);
const liveSets = JSON.parse(process.argv[2]);

assert.equal(
  capsetDisplayName({
    id: "man:lib:exp_ee22ecd2.json",
    name: "qwen_nav_endgame, qwen_danger_avoid, chase_edible \u00b7 ee22ecd2",
    custom_name: false,
    manifest_hash: "ee22ecd2502a1ed3e85f209f76affe1ae8d1ee5723fe12995938e1a59d134165",
  }),
  "qwen_nav_endgame, qwen_danger_avoid, chase_edible"
);
assert.equal(
  capsetDisplayName({
    id: "man:lib:exp_b8f88bdc.json",
    name: "ra_safe_pellet_0_s1 \u00b7 b8f88bdc",
    custom_name: false,
    manifest_hash: "b8f88bdc8ec02a3b97e1f2e9e2020bc894fb7fa04996ff6e42d00a14caf88d69",
  }),
  "ra_safe_pellet_0_s1"
);
assert.equal(
  capsetDisplayName({
    name: "a, b, c +2 \u00b7 1234abcd",
    custom_name: false,
    manifest_hash: "1234abcd00000000000000000000000000000000000000000000000000000000",
  }),
  "a, b, c +2"
);
assert.equal(
  capsetDisplayName({ name: "no skills \u00b7 ?", custom_name: false, manifest_hash: null }),
  "no skills"
);
assert.equal(
  capsetDisplayName({ name: "Escape and Lure", custom_name: true, manifest_hash: "ee22ecd2".repeat(8) }),
  "Escape and Lure"
);
assert.equal(
  capsetDisplayName({ name: "Stage 3 \u00b7 v2", custom_name: true, manifest_hash: "ee22ecd2".repeat(8) }),
  "Stage 3 \u00b7 v2"
);
assert.equal(
  capsetDisplayName({ name: "Stage 3 \u00b7 v2" }),
  "Stage 3 \u00b7 v2"
);
assert.equal(
  capsetDisplayName({ id: "man:fallback:id.json" }),
  "man:fallback:id.json"
);

for (const s of liveSets) {
  const shown = capsetDisplayName(s);
  assert.ok(shown.length > 0, `empty display name for ${s.id}`);
  if (!s.custom_name && s.manifest_hash) {
    assert.ok(s.name.includes(s.manifest_hash.slice(0, 8)), `Lab/API name should retain hash for ${s.id}`);
    assert.ok(!shown.includes(s.manifest_hash.slice(0, 8)), `Public display name should strip hash for ${s.id}`);
  }
}
"""
        res = subprocess.run(
            [node, "--input-type=module", "-e", node_script, ui_path, json.dumps(live_sets)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)


if __name__ == "__main__":
    unittest.main()
