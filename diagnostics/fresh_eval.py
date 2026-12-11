"""Fresh evaluation of trained PPO runs on INDEPENDENT games (docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md, section 11).

    python -m diagnostics.fresh_eval freeze                                          # writes runs/protocol_hybrid_eval_v1.json once; refuses to overwrite
    python -m diagnostics.fresh_eval evaluate runs/exp_hybrid_A_standard_s2 runs/exp_hybrid_B_hybrid_s2 --reference controller --out runs/fresh_eval/s2
    python -m diagnostics.fresh_eval compare runs/fresh_eval/s2 [runs/fresh_eval/s3 ...] [--a A_standard --b B_hybrid]
    python -m diagnostics.fresh_eval evaluate RUN --smoke                            # 4 games on a test seed; no fresh seed is spent, nothing is written to the ledger

Why this exists. The training-time suites `det_fixed` and `det_noop30` cannot tell games apart: with `noop_max = 30` the start is only a count of no-op steps, and the game opens with an
automatic run that most actions do not change, so many counts give the identical game (docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md: the 30 `det_noop30` games of run B are 6 distinct games, 23 of them the same one).
This protocol fixes that:
  * every game starts after a seeded number (0..20) of random LEGAL primitive actions (the stationary mask), the same device as protocol 3's `start_random_steps`;
  * the start list is a function of the seed only, so every policy plays the SAME starts (paired comparison), and a start is rejected unless its post-prefix state is new, so no two games
    begin in the same state;
  * 100 deterministic games and 100 stochastic games, each from its own fresh evaluation seed (11101, 11102), never used by training, development or any earlier evaluation; the uses are
    written to a ledger (runs/hybrid_eval_ledger.json); a reserved second pair (11201, 11202) exists for a repeat that must not see the first results;
  * the run is a function of (model file, protocol, seed): the record keeps the model's sha256, the protocol hash, the manifest hash, the commit and the game-core library hash.
Analysis plan (fixed before any run): the primary quantity is the share of games that complete the first level, per run and per policy; the unit of replication is the TRAINING RUN (seeds 1 to 3),
not the game: report each run's rate with its Wilson interval, then the per-arm mean and range over runs. Paired game-level differences (bootstrap over games, exact McNemar test) are reported for
descriptive purposes within a run. Secondary: levels cleared, decisions per game, level-1 pellet share, ticks to the first clear (completers only). The identical-game share is reported for every
policy; a policy with more than 5% identical games has not been measured on independent games and says so."""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PROTOCOL = {
    "name": "hybrid_eval_v1", "version": 1,
    "games": {"deterministic": 100, "stochastic": 100},
    "seeds": {"deterministic": 11101, "stochastic": 11102},
    "reserved_second_pair": {"deterministic": 11201, "stochastic": 11202},
    "start": {"noop_max": 0, "random_prefix_max": 20, "prefix": "k in 0..20 seeded random legal primitive actions (stationary mask); post-prefix state must be new within the list",
              "rng": "numpy default_rng([seed, game_index, attempt])"},
    "policy_actions": {"deterministic": "argmax over the masked action distribution", "stochastic": "sampled; torch RNG seeded with the suite seed for the whole suite"},
    "primary": "first-level completion share per run, paired on identical starts",
    "unit_of_replication": "training run (seeds 1, 2, 3)",
    "max_identical_game_share": 0.05,
}
PROTOCOL_PATH = "runs/protocol_hybrid_eval_v1.json"
LEDGER_PATH = "runs/hybrid_eval_ledger.json"
MAX_ATTEMPTS = 500
SMOKE_SEED = 9990                      # a test seed (tests use 9990..9992); never counted as a fresh use


def protocol_hash(p=PROTOCOL):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]


# ---- statistics (no scipy) ------------------------------------------------------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3))


def mcnemar_exact(b, c):
    """Exact two-sided p of discordant pairs b (first only) and c (second only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_bootstrap(a, b, n=4000, seed=0):
    """95% interval of mean(b - a) over paired 0/1 or numeric outcomes, resampling games."""
    d = [y - x for x, y in zip(a, b)]
    if len(d) < 2:
        return (None, None)
    rng = random.Random(seed)
    m = len(d)
    xs = sorted(statistics.fmean(d[rng.randrange(m)] for _ in range(m)) for _ in range(n))
    return (round(xs[int(0.025 * n)], 3), round(xs[int(0.975 * n)], 3))


def game_key(e):
    return (e["score"], tuple(e.get("level_clear_ticks") or ()), e["game_ticks"], e["levels_cleared"], e["deaths"])


# ---- starts ---------------------------------------------------------------------------------------------------------------------------------------

def state_hash(env):
    from skillforge.envs import raw_observation
    raw = raw_observation(env)
    h = hashlib.sha256()
    for k in ("tiles", "pacman", "ghosts", "stats"):
        h.update(np.ascontiguousarray(raw[k]).tobytes())
    h.update(str(int(env.unwrapped._obs.ticks)).encode())
    return h.hexdigest()[:16]


def standard_cfg(cfg):
    """The same configuration without skills: the start list must not depend on the policy's action space."""
    import copy
    c = copy.deepcopy(cfg)
    c["hybrid"] = {"manifest": "", "library": "", "allow_non_production": False}
    return c


def make_starts(cfg, seed, n, k_max=None):
    """The start list of one evaluation seed: [{index, k, prefix (primitive actions), state_hash}] with pairwise different post-prefix states. A function of (seed, n) only."""
    from skillforge.envs import make_vec_env, raw_observation
    from skillforge.masking import action_mask
    k_max = PROTOCOL["start"]["random_prefix_max"] if k_max is None else k_max
    venv = make_vec_env(standard_cfg(cfg), 1, noop_max=0)
    env = venv.envs[0]
    seen, starts, i, attempt = set(), [], 0, 0
    try:
        while len(starts) < n:
            if attempt > MAX_ATTEMPTS:
                raise RuntimeError(f"no new start state after {MAX_ATTEMPTS} draws for game {i} (seed {seed}, prefix up to {k_max}); the protocol cannot give {n} independent starts")
            rng = np.random.default_rng([seed, i, attempt])
            venv.reset()
            prefix, ok = [], True
            for _ in range(int(rng.integers(0, k_max + 1))):
                legal = np.nonzero(action_mask(raw_observation(env), "stationary"))[0]
                a = int(legal[int(rng.integers(0, len(legal)))])
                _, _, done, _ = venv.step(np.array([a]))
                prefix.append(a)
                if done[0]:
                    ok = False
                    break
            h = state_hash(env) if ok else None
            if ok and h not in seen:
                seen.add(h)
                starts.append({"index": i, "k": len(prefix), "prefix": prefix, "state_hash": h})
                i, attempt = i + 1, 0
            else:
                attempt += 1
    finally:
        venv.close()
    return starts


# ---- playing --------------------------------------------------------------------------------------------------------------------------------------

def play_games(cfg, starts, act_factory, seed):
    """Play every start once with a policy. act_factory(venv) -> act(obs). The prefix is applied with primitive actions (hybrid index i < 5 is primitive action i)."""
    from skillforge import evaluate as ev
    from skillforge.envs import make_vec_env, raw_observation
    from skillforge.masking import stood_still
    from skillforge.metrics import EpisodeTracker
    venv = make_vec_env(cfg, 1, noop_max=0)
    env = venv.envs[0]
    out = []
    with ev.isolated_rng(seed):
        venv.seed(seed)
        act = act_factory(venv)
        for s in starts:
            obs = venv.reset()
            tracker = EpisodeTracker(ev.reset_info(venv))
            raw = raw_observation(env)
            done = False
            for a in s["prefix"]:
                obs, _, dones, infos = venv.step(np.array([a]))
                new = raw_observation(env)
                tracker.update(infos[0], stopped=False)
                raw, done = new, bool(dones[0])
                if done:
                    break
            if done:
                raise RuntimeError(f"game {s['index']} ended inside its prefix")
            while True:
                obs, _, dones, infos = venv.step(act(obs))
                new = raw_observation(env)
                tracker.update(infos[0], stopped=not dones[0] and stood_still(raw, new))
                raw = new
                if dones[0]:
                    ep = tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False))
                    break
            out.append({"index": s["index"], "k": s["k"], "state_hash": s["state_hash"], "episode": ep})
    venv.close()
    return out


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def provenance(run=None):
    prov = {"protocol": PROTOCOL["name"], "protocol_hash": protocol_hash()}
    try:
        prov["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        prov["git_commit"] = None
    import pacman_gym.env as pgenv
    prov["native_library_sha256"] = sha256_file(pgenv.LIB) if os.path.exists(pgenv.LIB) else None
    if run:
        prov["model_sha256"] = sha256_file(os.path.join(ROOT, run, "model.zip"))
        meta = json.load(open(os.path.join(ROOT, run, "meta.json"), encoding="utf-8"))
        prov["training_hash"], prov["hybrid_manifest_hash"] = meta.get("training_hash"), (meta.get("hybrid") or {}).get("manifest_hash")
    return prov


def summarize(games):
    eps = [g["episode"] for g in games]
    done = [e for e in eps if e["levels_cleared"] >= 1]
    keys = {game_key(e) for e in eps}
    clear = [e["level_clear_ticks"][0] for e in done if e["level_clear_ticks"]]
    return {"games": len(eps), "completed": len(done), "completion": len(done) / len(eps), "completion_ci": wilson(len(done), len(eps)), "levels_mean": statistics.fmean(e["levels_cleared"] for e in eps),
            "decisions_mean": statistics.fmean(e["steps"] for e in eps), "level1_pellet_share_mean": statistics.fmean(e["first_level_fraction"] for e in eps),
            "first_clear_ticks_mean": statistics.fmean(clear) if clear else None, "distinct_games": len(keys), "identical_game_share": 1 - len(keys) / len(eps)}


def ledger_record(seed, sha, stage):
    from skillforge.discovery.ledger import SeedLedger
    SeedLedger(LEDGER_PATH).record(seed, sha, PROTOCOL["name"], protocol_hash(), stage)


# ---- commands -------------------------------------------------------------------------------------------------------------------------------------

def cmd_freeze(a):
    path = os.path.join(ROOT, PROTOCOL_PATH)
    if os.path.exists(path):
        raise SystemExit(f"{PROTOCOL_PATH} exists and is never overwritten (hash {json.load(open(path))['protocol_hash']})")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"protocol_hash": protocol_hash(), "protocol": PROTOCOL}, open(path, "w", encoding="utf-8"), indent=1)
    print(f"wrote {PROTOCOL_PATH}, hash {protocol_hash()}")


def check_frozen(smoke):
    if smoke:
        return
    path = os.path.join(ROOT, PROTOCOL_PATH)
    if not os.path.exists(path):
        raise SystemExit(f"freeze the protocol first: python -m diagnostics.fresh_eval freeze ({PROTOCOL_PATH} is missing)")
    if json.load(open(path))["protocol_hash"] != protocol_hash():
        raise SystemExit("the code's protocol differs from the frozen file; a change is a new protocol version, never an edit")


def evaluate_run(run, a):
    from skillforge import evaluate as ev
    cfg = ev.run_config(run)
    ev.verify_run_manifest(run, cfg)                    # the exact manifest recorded at training
    model = ev.load_model(run, a.checkpoint)
    suites = ("deterministic", "stochastic") if a.suite == "both" else (a.suite,)
    out = {}
    for suite in suites:
        seed = SMOKE_SEED if a.smoke else PROTOCOL["seeds"][suite]
        n = 4 if a.smoke else PROTOCOL["games"][suite]
        starts = make_starts(cfg, seed, n)
        games = play_games(cfg, starts, lambda venv, d=(suite == "deterministic"): ev.policy_act(model, cfg, venv, d), seed)
        out[suite] = {"seed": seed, "summary": summarize(games), "games": games}
        if not a.smoke:
            ledger_record(seed, sha256_file(os.path.join(ROOT, run, "model.zip")), f"fresh_{suite}")
        s = out[suite]["summary"]
        print(f"{os.path.basename(run)} {suite}: completed {s['completed']}/{s['games']} {s['completion_ci']}, levels {s['levels_mean']:.2f}, identical games {s['identical_game_share']:.1%}", flush=True)
    return {"run": run, "checkpoint": a.checkpoint, "provenance": provenance(run), "smoke": a.smoke, "suites": out}


def evaluate_controller(a):
    from skillforge import evaluate as ev
    from skillforge.envs import base_env
    run = a.runs[0] if a.runs else "runs/exp_hybrid_A_standard_s1"
    cfg = ev.run_config(run)                       # the standard (non-hybrid) environment of the arms
    suites = ("deterministic",) if a.suite != "stochastic" else ("stochastic",)
    out = {}
    for suite in suites:
        seed = SMOKE_SEED if a.smoke else PROTOCOL["seeds"][suite]
        n = 4 if a.smoke else PROTOCOL["games"][suite]
        games = play_games(cfg, make_starts(cfg, seed, n), lambda venv: (lambda obs: np.array([base_env(venv).baseline_action()])), seed)
        out[suite] = {"seed": seed, "summary": summarize(games), "games": games}
        s = out[suite]["summary"]
        print(f"controller {suite}: completed {s['completed']}/{s['games']} {s['completion_ci']}, levels {s['levels_mean']:.2f}, identical games {s['identical_game_share']:.1%}", flush=True)
    return {"run": "controller", "provenance": provenance(), "smoke": a.smoke, "suites": out}


def cmd_evaluate(a):
    check_frozen(a.smoke)
    if a.native_library:
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    if a.reference == "controller":
        rec = evaluate_controller(a)
        json.dump(rec, open(os.path.join(ROOT, a.out, "fresh_controller.json"), "w", encoding="utf-8"), indent=1)
    for run in a.runs:
        rec = evaluate_run(run, a)
        label = os.path.basename(run.rstrip("/\\")) + (f"_{a.checkpoint}" if a.checkpoint else "")
        json.dump(rec, open(os.path.join(ROOT, a.out, f"fresh_{label}.json"), "w", encoding="utf-8"), indent=1)


def cmd_compare(a):
    import glob
    arms = {}
    for d in a.dirs:
        for p in sorted(glob.glob(os.path.join(ROOT, d, "fresh_*.json"))):
            rec = json.load(open(p, encoding="utf-8"))
            if rec.get("smoke"):
                continue
            name = os.path.basename(p)[len("fresh_"):-5]
            arm = "controller" if name == "controller" else ("A" if a.a in name else "B" if a.b in name else name)
            arms.setdefault(arm, {})[f"{d}:{name}"] = rec
    for suite in ("deterministic", "stochastic"):
        print(f"\n{suite}")
        for arm, runs in sorted(arms.items()):
            rates = []
            for key, rec in runs.items():
                if suite in rec["suites"]:
                    s = rec["suites"][suite]["summary"]
                    rates.append(s["completion"])
                    print(f"  {arm:10s} {key:48s} completed {s['completed']:3d}/{s['games']} {s['completion_ci']} levels {s['levels_mean']:.2f} identical {s['identical_game_share']:.1%}")
            if rates:
                print(f"  {arm:10s} per-run mean {statistics.fmean(rates):.3f} range {min(rates):.3f} to {max(rates):.3f} (runs: {len(rates)})")
        for x, y in (("A", "B"), ("controller", "B")):
            for kx, rx in arms.get(x, {}).items():
                for ky, ry in arms.get(y, {}).items():
                    if suite not in rx["suites"] or suite not in ry["suites"]:
                        continue
                    gx, gy = rx["suites"][suite]["games"], ry["suites"][suite]["games"]
                    if [g["state_hash"] for g in gx] != [g["state_hash"] for g in gy]:
                        continue                                    # only identical start lists are paired
                    cx, cy = [int(g["episode"]["levels_cleared"] >= 1) for g in gx], [int(g["episode"]["levels_cleared"] >= 1) for g in gy]
                    b, c = sum(1 for p, q in zip(cx, cy) if p and not q), sum(1 for p, q in zip(cx, cy) if q and not p)
                    print(f"  paired {y} - {x}: {kx} vs {ky}: difference {statistics.fmean(cy) - statistics.fmean(cx):+.3f} {paired_bootstrap(cx, cy)}, {x} only {b}, {y} only {c}, exact McNemar p = {mcnemar_exact(b, c):.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    e = sub.add_parser("evaluate")
    e.add_argument("runs", nargs="*")
    e.add_argument("--out", default="runs/fresh_eval/run")
    e.add_argument("--suite", choices=["both", "deterministic", "stochastic"], default="both")
    e.add_argument("--checkpoint", type=int)
    e.add_argument("--reference", choices=["controller"])
    e.add_argument("--smoke", action="store_true")
    e.add_argument("--native-library")
    c = sub.add_parser("compare")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--a", default="A_standard")
    c.add_argument("--b", default="B_hybrid")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    {"freeze": cmd_freeze, "evaluate": cmd_evaluate, "compare": cmd_compare}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
