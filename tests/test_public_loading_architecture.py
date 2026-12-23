"""Architectural tests for public loading, replay metadata sidecars, build-time public catalogue,
gzip streaming, per-run cache invalidation, active Lab updates, and concurrency."""
import concurrent.futures
import collections
import gzip
import http.client
import json
import os
import shutil
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

from lab import library as library_mod
from lab import public_catalogue
from lab import server as lab_server
from skillforge import config as config_mod
from skillforge import replay_meta


def _minimal_replay(score=1230, actions=(0, 1, 2, 3), title="sample replay"):
    return {
        "format": "skillforge-replay/1",
        "engine": {"frame_skip": 4, "max_episode_steps": 1000, "collision_mode": "strict"},
        "source": {"run": "demo_run", "checkpoint": "final", "timesteps": 2048, "suite": "sto_fixed", "episode": 0},
        "title": title,
        "noop_start": 0,
        "actions": list(actions),
        "outcome": {"score": score, "levels_cleared": 0, "deaths": 1, "steps": len(actions), "game_ticks": len(actions) * 4},
    }


class ReplayMetadataSidecarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_meta_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_sidecar_roundtrip_and_legacy_fallback(self):
        path = os.path.join(self.tmp, "legacy.json")
        data = _minimal_replay(score=4200, actions=[1, 2, 3, 4, 0])
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        with open(path, "rb") as f:
            orig_bytes = f.read()

        # Legacy replay without sidecar works without modifying the original file
        self.assertIsNone(replay_meta.read_verified_sidecar(path))
        parsed_legacy = library_mod.parse_replay(path)
        self.assertEqual(parsed_legacy["n_actions"], 5)
        self.assertEqual(parsed_legacy["outcome"]["score"], 4200)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), orig_bytes)

        # Write sidecar and verify verified read matches legacy parse exactly
        sc_path = replay_meta.write_sidecar(path, data)
        self.assertTrue(os.path.isfile(sc_path))
        self.assertEqual(os.path.basename(os.path.dirname(sc_path)), replay_meta.META_DIR)
        with open(sc_path, encoding="utf-8") as f:
            sc_doc = json.load(f)
        self.assertEqual(sc_doc["schema"], replay_meta.SCHEMA)
        self.assertEqual(sc_doc["replay_size"], len(orig_bytes))
        self.assertEqual(sc_doc["replay_sha256"], config_mod.file_sha256(path))
        self.assertEqual(replay_meta.read_verified_sidecar(path), parsed_legacy)

    def test_stale_or_mismatched_sidecar_is_never_trusted(self):
        path = os.path.join(self.tmp, "game.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_minimal_replay(score=1000, actions=[0, 1]), f)
        sc_path = replay_meta.write_sidecar(path)

        # 1. Tampered metadata with wrong SHA-256 -> rejected
        with open(sc_path, encoding="utf-8") as f:
            sc = json.load(f)
        sc["replay_sha256"] = "0" * 64
        sc["metadata"]["outcome"]["score"] = 999999
        with open(sc_path, "w", encoding="utf-8") as f:
            json.dump(sc, f)
        self.assertIsNone(replay_meta.read_verified_sidecar(path))
        self.assertEqual(library_mod.parse_replay(path)["outcome"]["score"], 1000)

        # 2. Replay modified with same byte length -> SHA-256 mismatch rejects sidecar
        replay_meta.write_sidecar(path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_minimal_replay(score=2000, actions=[0, 1]), f)  # same length (1000 -> 2000)
        self.assertIsNone(replay_meta.read_verified_sidecar(path))
        self.assertEqual(library_mod.parse_replay(path)["outcome"]["score"], 2000)

        # 3. Wrong schema version -> rejected
        replay_meta.write_sidecar(path)
        with open(sc_path, encoding="utf-8") as f:
            sc = json.load(f)
        sc["schema"] = "skillforge-replay-meta/999"
        with open(sc_path, "w", encoding="utf-8") as f:
            json.dump(sc, f)
        self.assertIsNone(replay_meta.read_verified_sidecar(path))

    def test_file_sha256_is_fresh_even_with_same_mtime_and_size(self):
        path = os.path.join(self.tmp, "weights.bin")
        with open(path, "wb") as f:
            f.write(b"AAAA")
        st = os.stat(path)
        h1 = config_mod.file_sha256(path)
        with open(path, "wb") as f:
            f.write(b"BBBB")
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        h2 = config_mod.file_sha256(path)
        self.assertNotEqual(h1, h2)


class LiveMetadataFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_lab_cache_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        self.replays = os.path.join(self.tmp, "replays")
        self.examples = os.path.join(self.tmp, "examples")
        os.makedirs(self.runs)
        os.makedirs(self.replays)
        os.makedirs(self.examples)

    def _make_run(self, name, init_model=None, finished=False):
        d = os.path.join(self.runs, name)
        os.makedirs(d, exist_ok=True)
        cfg = config_mod.load_config(config_mod.DEFAULT)
        cfg["train"]["total_timesteps"] = 4096
        if init_model:
            cfg["train"]["init_model"] = init_model
        th = config_mod.training_hash(cfg)
        eh = config_mod.eval_hash(cfg)
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"training_hash": th, "eval_hash": eh, "started": "2026-01-01T00:00:00"}, f)
        with open(os.path.join(d, "progress.csv"), "w", encoding="utf-8") as f:
            f.write("time/total_timesteps,time/fps\n1024,100\n")
        if finished:
            with open(os.path.join(d, "train_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"total_timesteps": 4096, "final_eval": {}}, f)
        return d

    def test_active_training_progress_and_external_init_model_invalidation(self):
        parent = self._make_run("parent_run", finished=True)
        init_zip = os.path.join(parent, "model.zip")
        with open(init_zip, "wb") as f:
            f.write(b"PK\x03\x04v1")
        child = self._make_run("active_run", init_model=init_zip, finished=False)

        running = {"active_run"}
        lib = library_mod.Library(
            runs_dir=self.runs,
            reference_dir=os.path.join(self.tmp, "no_refs"),
            replay_dir=self.replays,
            examples_dir=self.examples,
            running=lambda: running,
        )

        e1 = lib.find("local:active_run")
        self.assertEqual(e1["status"], "running")
        self.assertEqual(e1["timesteps_done"], 1024)
        self.assertEqual(e1["config_status"]["verification"], "match")

        # Active training updates progress.csv -> immediately reflected
        with open(os.path.join(child, "progress.csv"), "a", encoding="utf-8") as f:
            f.write("2048,120\n")
        e2 = lib.find("local:active_run")
        self.assertEqual(e2["timesteps_done"], 2048)

        # External init_model changes on disk -> child run's training_hash mismatch detected immediately
        with open(init_zip, "wb") as f:
            f.write(b"PK\x03\x04v2_modified_bytes")
        e3 = lib.find("local:active_run")
        self.assertEqual(e3["config_status"]["verification"], "mismatch")


class PublicCatalogueAndStreamingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_pubcat_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache_dir = os.path.join(self.tmp, "cache")
        self.cat_path, self.cat_doc = public_catalogue.build_public_catalogue(cache_dir=self.cache_dir, verify_strict=True)

        self.patches = [
            mock.patch.object(lab_server, "PUBLIC_MODE", True),
            mock.patch.object(lab_server, "RUNS_DIR", os.path.join(self.tmp, "empty_runs")),
            mock.patch.object(lab_server, "reference_dir", lambda: library_mod.REFERENCE_DIR),
            mock.patch.object(public_catalogue, "CACHE_DIR", self.cache_dir),
            mock.patch.object(
                lab_server,
                "_public_catalogue",
                lambda: public_catalogue.load_public_catalogue(
                    reference_dir=library_mod.REFERENCE_DIR,
                    replay_dir=os.path.join(lab_server.WEB_DIR, "replays"),
                    examples_dir=library_mod.EXAMPLES_DIR,
                    cache_dir=self.cache_dir,
                ),
            ),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), lab_server.Handler)
        self.srv.daemon_threads = True
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def _get(self, path, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", path, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def test_public_model_chart_evidence_matches_saved_artifacts(self):
        lib = library_mod.Library(sources=("reference", "bundled"))
        entries = {e["id"]: e for e in lib.all()}
        # the models under test are whatever the public server publishes, not a fixed number
        status, _, body = self._get("/api/library")
        self.assertEqual(status, 200)
        self.assertEqual(set(entries), {e["id"] for e in json.loads(body)["entries"]})
        references = [eid for eid, e in entries.items() if e.get("source") == "reference"]
        self.assertTrue(references, "no reference models to compare against saved artifacts")
        compared = 0
        for eid, entry in entries.items():
            with self.subTest(model=eid):
                status, _, body = self._get(f"/api/library/{eid}")
                self.assertEqual(status, 200)
                detail = json.loads(body)
                live = lib.get(eid, entries=entries)
                for key in ("episode_history", "training_action_usage", "replay_action_usage"):
                    self.assertEqual(detail[key], live[key])
                if entry.get("source") != "reference":
                    continue            # the saved-artifact comparison below reads the reference run folder
                compared += 1
                folder = library_mod.run_folder(library_mod.REFERENCE_DIR, entry["name"])
                periodic = library_mod.read_evaluation_records(os.path.join(folder, "evals.jsonl"))
                standalone = {e["file"]: library_mod.read_json(os.path.join(folder, e["file"]))
                              for e in entry["standalone_evaluations"]}
                self.assertEqual(len(detail["episode_history"]), len(periodic) + len(standalone))
                for index, record in enumerate(detail["episode_history"]):
                    source = periodic[index] if record["source"] == "periodic" else standalone[record["file"]]
                    self.assertEqual(record["suites"], {name: body["episodes"] for name, body in source["suites"].items()})
                training = detail["training_action_usage"]
                training_path = os.path.join(folder, "hybrid_telemetry.json")
                if os.path.isfile(training_path):
                    self.assertEqual(training["actions"], library_mod.read_json(training_path)["actions"])
                else:
                    self.assertIsNone(training)
                self.assertEqual(len(detail["replay_action_usage"]), len(entry["replays"]))
                for replay in detail["replay_action_usage"]:
                    recorded = library_mod.read_json(os.path.join(folder, "replays", replay["file"]))
                    actual = collections.Counter(recorded["actions"])
                    self.assertEqual(list(replay["executed"].values()), [actual[i] for i in range(5)])
                    decisions = (recorded.get("telemetry") or {}).get("decisions")
                    if decisions is not None:
                        actual = collections.Counter(decisions)
                        self.assertEqual(list(replay["decisions"].values()), [actual[i] for i in range(8)])
                    else:
                        self.assertIsNone(replay["decisions"])
        self.assertEqual(compared, len(references))

    def test_gzip_streaming_etag_and_concurrency(self):
        # 1. /api/library with gzip
        st, hdrs, raw = self._get("/api/library", {"Accept-Encoding": "gzip"})
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("Content-Encoding"), "gzip")
        lib = json.loads(gzip.decompress(raw))
        self.assertEqual(len(lib["entries"]), 8)

        # 2. Pre-compressed streaming of the 200,000-step replay + ETag 304
        replay_url = "/api/library/replay/reference:hybrid_bc_ppo_strict_30k_50k_s1/ppo_final_det_fixed_0_max200000.json"
        st, hdrs, gz_raw = self._get(replay_url, {"Accept-Encoding": "gzip"})
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("Content-Encoding"), "gzip")
        self.assertLess(len(gz_raw), 4_000_000)  # 26.2 MB compressed to ~2.7 MB
        etag = hdrs.get("ETag")
        self.assertTrue(etag)
        st304, _, raw304 = self._get(replay_url, {"Accept-Encoding": "gzip", "If-None-Match": etag})
        self.assertEqual(st304, 304)
        self.assertEqual(raw304, b"")

        # 3. Concurrent requests across /api/library, /api/heatmaps, /api/compare
        eval_ids = [e["id"] for e in lib["entries"]]
        cmp_url = "/api/compare?runs=" + ",".join(eval_ids)
        urls = ["/api/library", "/api/heatmaps", cmp_url] * 4
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda u: self._get(u, {"Accept-Encoding": "gzip"}), urls))
        for st_c, hdrs_c, raw_c in results:
            self.assertEqual(st_c, 200)
            body = gzip.decompress(raw_c) if hdrs_c.get("Content-Encoding") == "gzip" else raw_c
            self.assertIsInstance(json.loads(body), dict)

    def test_fingerprint_mismatch_falls_back_cleanly(self):
        # Corrupt the stored fingerprint in catalogue.json -> load_public_catalogue returns None, server falls back
        with open(self.cat_path, encoding="utf-8") as f:
            doc = json.load(f)
        doc["fingerprint"]["bundled_index"] = [0, 0]
        with open(self.cat_path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        self.assertIsNone(
            public_catalogue.load_public_catalogue(
                lab_server.reference_dir(),
                os.path.join(lab_server.WEB_DIR, "replays"),
                library_mod.EXAMPLES_DIR,
                cache_dir=self.cache_dir,
            )
        )
        st, hdrs, raw = self._get("/api/library", {"Accept-Encoding": "gzip"})
        self.assertEqual(st, 200)
        lib = json.loads(gzip.decompress(raw))
        self.assertEqual(len(lib["entries"]), 8)


if __name__ == "__main__":
    unittest.main()
