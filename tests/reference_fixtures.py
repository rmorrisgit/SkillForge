"""Tiny trained PPO reference policies for the tests of the PPO-relative evaluation (reference runner, option-navigation measurement).

The PPO-relative protocols compare a candidate with what a trained policy does from the same states. Their tests need real checkpoints,
not mocks, but not good ones: this module trains two very small MaskablePPO policies with skillforge.train itself (a few hundred steps each,
one evaluation game per suite), once per test process, in a temporary folder that is removed at exit. They play like a barely trained policy;
the tests check the machinery (provenance, pins, branch replay, determinism, pools), never a policy's quality.

    from tests import reference_fixtures as RF
    refs = RF.references()        # [{"name": "score_ppo", "run": <abs path>}, {"name": "speedrun_ppo", "run": <abs path>}]
"""
import atexit, json, os, shutil, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SETS = ['mask.mode="stationary"', "train.total_timesteps=256", "train.n_envs=1", "train.checkpoint_freq=128", "ppo.n_steps=128", "ppo.batch_size=64",
        "ppo.n_epochs=1", "policy.net_arch=[16, 16]", "eval.freq=100000000",
        'eval.suites=[{name = "det_fixed", deterministic = true, noop_max = 0, episodes = 1}, '
        '{name = "sto_fixed", deterministic = false, noop_max = 0, episodes = 1}, {name = "det_noop30", deterministic = true, noop_max = 30, episodes = 1}]']
POLICIES = (("score_ppo", "score"), ("speedrun_ppo", "speedrun"))
_BUILT = {}


def references():
    """The reference specs (evaluation.ppo_relative.references entries), training the two policies on first use."""
    if not _BUILT:
        from skillforge import config as C
        from skillforge.train import train
        base = tempfile.mkdtemp(prefix="sf_reference_fixture_")
        atexit.register(shutil.rmtree, base, True)
        refs = []
        for name, objective in POLICIES:
            cfg = C.load_config(None, SETS + [f'reward.objective="{objective}"', "train.seed=1"])
            d = os.path.join(base, f"{objective}_ref")
            train(cfg, d)
            refs.append({"name": name, "run": d})
        _BUILT["refs"] = refs
    return [dict(r) for r in _BUILT["refs"]]


def toml_references(refs=None):
    """The references as one --set line for a discovery configuration (evaluation.ppo_relative.references=[...])."""
    refs = refs or references()
    return "evaluation.ppo_relative.references=[" + ", ".join("{" + f"name = {json.dumps(r['name'])}, run = {json.dumps(r['run'])}" + "}" for r in refs) + "]"
