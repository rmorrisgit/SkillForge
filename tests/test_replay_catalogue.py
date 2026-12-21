"""Owner-scoped recording identity, including legacy recordings and colliding basenames."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from lab.library import Library
from lab import server
from skillforge import config
from tests.test_library import make_run


class ReplayCatalogueTests(unittest.TestCase):
    def test_reference_recordings_are_independently_resolvable(self):
        root = Path(__file__).resolve().parents[1]
        lib = Library(reference_dir=str(root / 'reference_runs'))
        owners = lib.reference()
        self.assertEqual(len(owners), 8)
        self.assertTrue(all(owner['replays'] for owner in owners))
        records = [(owner, r) for owner in owners for r in owner['replays']]
        self.assertGreaterEqual(len(records), len(owners))
        self.assertEqual(len({r['recording_id'] for _, r in records}), len(records))
        self.assertLess(len({r['file'] for _, r in records}), len(records))
        for owner, r in records:
            with self.subTest(recording=r['recording_id']):
                self.assertEqual(r['owner_id'], owner['id'])
                self.assertEqual(r['recording_id'], r['fetch_url'])
                path = lib.replay_file(owner['id'], r['file'])
                data = json.loads(Path(path).read_text(encoding='utf-8'))
                outcome = data['outcome']
                keys = ('score', 'levels_cleared', 'level_clear_ticks', 'pellets_per_level', 'deaths', 'steps', 'game_ticks', 'terminated', 'truncated')
                for key in keys:
                    self.assertEqual(r['outcome'][key], outcome[key], key)
                self.assertEqual(r['outcome']['pellets_total'], sum(outcome['pellets_per_level']))
                self.assertEqual(r['episode'], data['source']['episode'])
                self.assertEqual(r['timesteps'], data['source']['timesteps'])
                self.assertEqual(r['suite'], data['source']['suite'])
                self.assertEqual(r['checkpoint'], data['source']['checkpoint'])
                self.assertEqual(r['classification'], owner['classification'])
                evals = Path(path).parent.parent / 'evals.jsonl'
                if evals.is_file():
                    evaluations = [json.loads(line) for line in evals.read_text(encoding='utf-8').splitlines() if line.strip()]
                    matches = [ev for ev in evaluations if str(ev['label']) == str(r['checkpoint']) and ev['timesteps'] == r['timesteps'] and ev['eval_hash'] == r['eval_hash']]
                    if matches and r['suite'] in matches[-1]['suites']:
                        episode = matches[-1]['suites'][r['suite']]['episodes'][r['episode']]
                        for key in keys:
                            self.assertEqual(outcome[key], episode[key], key)
                if data['outcome']['truncated']:
                    self.assertEqual(r['outcome']['termination_reason'], 'time_limit')
                elif data['outcome']['terminated']:
                    self.assertEqual(r['outcome']['termination_reason'], 'game_over')
        self.assertTrue(any(r.get('metadata_notes') for _, r in records))

    def test_run_games_and_catalogue_use_the_same_identity(self):
        root = Path(__file__).resolve().parents[1]
        lib = Library(reference_dir=str(root / 'reference_runs'))
        with mock.patch.object(server, 'PUBLIC_MODE', True):
            for owner in lib.reference():
                with self.subTest(owner=owner['id']):
                    game_ids = {r['recording_id'] for r in server.game_files(owner['name'])}
                    catalogue_ids = {r['recording_id'] for r in owner['replays']}
                    self.assertLessEqual(game_ids, catalogue_ids)
                    records = server.run_replay_records(owner['name'])
                    self.assertEqual({r['recording_id'] for r in records}, catalogue_ids)
                    self.assertEqual(len(records), len(catalogue_ids))

    def test_local_folders_with_identical_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config.load_config(None, [])
            refs = Library(reference_dir=str(Path(__file__).resolve().parents[1] / 'reference_runs'))
            example = next(r for e in refs.reference() for r in e['replays'])
            path = refs.replay_file(example['owner_id'], example['file'])
            data = Path(path).read_bytes()
            for name in ('one', 'two'):
                folder = Path(make_run(tmp, name, cfg)) / 'replays'
                folder.mkdir()
                (folder / 'same.json').write_bytes(data)
            lib = Library(runs_dir=tmp, reference_dir=str(root / 'none'), replay_dir=str(root / 'none'))
            entries = lib.local()
            self.assertEqual(len(entries), 2)
            for entry in entries:
                (r,) = entry['replays']
                self.assertEqual(r['recording_id'], f'/api/library/replay/{entry["id"]}/same.json')
                self.assertEqual(Path(lib.replay_file(entry['id'], 'same.json')).parent.parent.name, entry['name'])
                self.assertNotIn('classification', r)  # the recording hashes differ from these owners


if __name__ == '__main__':
    unittest.main()
