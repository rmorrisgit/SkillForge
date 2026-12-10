"""D3/D4: counterfactuals from PPO's own states, with the frozen PPO checkpoint as the reference AND as the continuation policy.

    python -m diagnostics.counterfactual_ppo --ppo score_ppo [--games 40] [--takeover 400] [--branches 200]

Protocol S (the frozen specialist protocol) starts from controller-led exploration states, compares against the controller and lets the
controller play on after the skill. Protocol P (this diagnostic) starts from the states a PPO policy actually visits, compares against what PPO
would have done and lets PPO play on, which is what a hybrid agent does after a skill ends. Same candidates, both protocols, so the two can be
compared. Also: a controller TAKEOVER from PPO states, by situation, as an upper bound on what a perfect-controller skill could add to PPO.
Diagnostics only; no requirement, library or protocol is touched."""
import argparse
import glob
import json
import time

import numpy as np

from diagnostics.common import PPO_RUNS, load_ppo, play_episode, ppo_policy, write_json
from skillforge.discovery import mock, selective as sel
from skillforge.discovery.config import resolve
from skillforge.discovery.evaluator import SkillEvaluator
from skillforge.discovery.scenarios import StateFacts, state_key
from skillforge.discovery.stats import ci_dict
from skillforge.envs import make_env, raw_observation
from skillforge.config import mask_mode
from skillforge.skills.api import build_state
from skillforge.skills.maze import blocked_bytes, graph_for
from skillforge.skills.runtime import compile_skill
from tests.gameplay_controls import FLEE_FIXTURE, FLEE_OBJECTIVE

CHECKPOINTS = (20, 60, 120, 240)
HORIZON = 240
COMMIT = 20
PROGRESS = {"frightened_distance_gain": "ghosts_eaten", "power_pellet_distance_gain": "pills_eaten", "pellet_distance_gain": "pellets_eaten",
            "danger_distance_gain": "min_danger"}


class PpoRunner:
    """Replays a state of a PPO game and plays on with the PPO policy; an intervention may take the first `commit` actions."""

    def __init__(self, cfg, model):
        self.cfg, self.mode = cfg, mask_mode(cfg)
        self.env = make_env(cfg, noop_max=0)
        self.pe = self.env.unwrapped
        self.policy = ppo_policy(cfg, model)
        self.graph = None

    def close(self):
        self.env.close()

    def replay(self, point):
        obs, info = self.env.reset()
        for a in point["actions"]:
            obs, _, _, _, info = self.env.step(int(a))
        return obs, info, state_key(raw_observation(self.env)) == state_key(point["raw"])

    def play(self, point, intervention=None, commit=COMMIT):
        obs, info, same = self.replay(point)
        raw = raw_observation(self.env)
        graph = graph_for(blocked_bytes(raw["tiles"]))
        lives0, score0 = int(info["lives"]), int(info["score"])
        pel_prev, pill_prev = sel._counts(raw)
        modes_prev = [int(raw["ghosts"][i][3]) for i in range(4)]
        out = {"replay_ok": same, "died": False, "pellets_eaten": 0, "pills_eaten": 0, "ghosts_eaten": 0, "min_danger": sel._danger_distance(graph, raw),
               "intervened": 0}
        cps = {}
        snap = lambda: {"died": out["died"], "score": int(info["score"]) - score0, "pellets_eaten": out["pellets_eaten"], "pills_eaten": out["pills_eaten"],
                        "ghosts_eaten": out["ghosts_eaten"], "min_danger": out["min_danger"]}
        for t in range(HORIZON):
            raw = raw_observation(self.env)
            act = None
            if intervention is not None and t < commit:
                act = intervention(raw, info, self.pe, self.mode)
                out["intervened"] += act is not None
            if act is None:
                act = self.policy(obs, raw, self.pe)
            obs, _, term, trunc, info = self.env.step(int(act))
            raw = raw_observation(self.env)
            pel, pill = sel._counts(raw)
            out["pellets_eaten"] += max(pel_prev - pel, 0)
            out["pills_eaten"] += max(pill_prev - pill, 0)
            pel_prev, pill_prev = pel, pill
            modes = [int(raw["ghosts"][i][3]) for i in range(4)]
            out["ghosts_eaten"] += sum(1 for a, b in zip(modes_prev, modes) if a == 3 and b == 4)
            modes_prev = modes
            d = sel._danger_distance(graph, raw)
            if d is not None and (out["min_danger"] is None or d < out["min_danger"]):
                out["min_danger"] = d
            dead = int(info["lives"]) < lives0 or term
            if dead:
                out["died"] = True
            if t + 1 in CHECKPOINTS:
                cps[t + 1] = snap()
            if dead or trunc:
                break
        final = snap()
        for c in CHECKPOINTS:
            cps.setdefault(c, final)
        out["checkpoints"] = cps
        return out


def controller_intervention(raw, info, pe, mode):
    return int(pe.baseline_action())


def skill_intervention(skill):
    def f(raw, info, pe, mode):
        r = skill.run(build_state(raw, int(info["ticks"]), mode, timers=pe.timers()), 20000)
        return r.action if r.usable else None
    return f


def collect_points(runner, rng, games, every):
    points, g = [], 0
    for g in range(games):
        game = play_episode(runner.env, runner.policy, rng, max_steps=3000, sample_every=every)
        acts = game["actions"]
        for s in game["samples"]:
            points.append({"game": g, "actions": acts[:s["n"]], "raw": s["raw"], "ticks": s["ticks"], "timers": s["timers"],
                           "policy_action": s["policy_action"], "controller_action": s["controller_action"]})
    return points


def stats_for(pairs, key, seed=1):
    """pairs: [(game, skill_cp, ref_cp)] at the last checkpoint -> summary with game-level bootstrap."""
    lab = lambda s, r: sel.classify(s, r, key, 50, 3)
    labels = [lab(s, r) for _, s, r in pairs]
    val = {"benefit": 1.0, "neutral": 0.0, "harm": -1.0}
    games = [g for g, _, _ in pairs]
    ci = lambda v: ci_dict(v, seed, 1000, 0.95, clusters=games)
    return {"n": len(pairs), "games": len(set(games)), "better": labels.count("benefit"), "worse": labels.count("harm"), "same": labels.count("neutral"),
            "net_benefit": ci([val[x] for x in labels]), "score_delta": ci([s["score"] - r["score"] for _, s, r in pairs]),
            "death_delta": ci([float(s["died"]) - float(r["died"]) for _, s, r in pairs]),
            "ref_death_rate": float(np.mean([r["died"] for _, _, r in pairs])) if pairs else None}


def candidates():
    base = glob.glob("runs/disc_v4_chase_t05/discovery/*/candidates")[0]
    out = {"llm_chase_v1": (open(f"{base}/0_v1/skill.py").read(), {"situation": "frightened_present", "metric": "frightened_distance_gain"}),
           "llm_chase_v10": (open(f"{base}/0_v10/skill.py").read(), {"situation": "frightened_present", "metric": "frightened_distance_gain"}),
           "flee_fixture": (FLEE_FIXTURE, {"situation": FLEE_OBJECTIVE["situation"], "metric": FLEE_OBJECTIVE["metric"]}),
           "controller_clone_fixture": (mock.V4_AVOIDS_GHOSTS, {"situation": "any", "metric": "pellet_distance_gain"})}
    pp = glob.glob("runs/disc_v4_pp_t05/discovery/*/candidates/0_v1/skill.py")
    if pp:
        out["llm_power_pellet_v1"] = (open(pp[0]).read(), {"situation": "power_pellet_present", "metric": "power_pellet_distance_gain"})
    src = open(".tmp/probe_control.py").read().split("cfg = resolve")[0]
    ns = {}
    exec(src, ns)
    out["control_timer_blind (hand-written diagnostic)"] = (ns["variants"]["blind"], {"situation": "frightened_present", "metric": "frightened_distance_gain"})
    out["control_timer_aware_1.5 (hand-written diagnostic)"] = (ns["variants"]["aware_margin_1.5"], {"situation": "frightened_present", "metric": "frightened_distance_gain"})
    return out


def protocol_s(cands):
    """The frozen protocol's development counterfactual on its own pool (probe seeds, so shipped seeds stay unseen)."""
    cfg = resolve({"acceptance": {"mode": "specialist"}, "evaluation": {"specialist": {"dev_seed": 7073, "confirm_seed": 8083}}})
    ev = SkillEvaluator(cfg)
    res = {}
    last = str(max(cfg["evaluation"]["specialist"]["checkpoints"]))
    for name, (src, obj) in cands.items():
        o = {"name": name, "description": "", "weakness": "", "min_effect": 0.5, "min_coverage": 0.1, "rationale": "", "adjustments": [], **obj}
        cf = ev._counterfactual(compile_skill(src), o, "dev")["summary"]
        c = cf["cells"]["20"]["controller"][last] if cf.get("cells", {}).get("20") else None
        res[name] = None if not c else {"n": cf["branched"], "games": cf["episodes"], "better": c["benefit"], "worse": c["harm"], "same": c["neutral"],
                                        "net_benefit": c["net_benefit"], "score_delta": c["score_delta"], "death_delta": c["death_delta"]}
    ev.close()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", default="score_ppo", choices=list(PPO_RUNS))
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--takeover", type=int, default=400)
    ap.add_argument("--branches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=9200)
    ap.add_argument("--skip-skills", action="store_true")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME|PATH|SITUATION|METRIC", help="evaluate one more skill file (repeatable)")
    ap.add_argument("--only-extra", action="store_true", help="evaluate only the --extra skills")
    a = ap.parse_args(argv)
    cfg, model = load_ppo(PPO_RUNS[a.ppo])
    runner = PpoRunner(cfg, model)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    points = collect_points(runner, rng, a.games, a.every)
    print(f"{len(points)} PPO states from {a.games} games in {time.time() - t0:.0f}s", flush=True)
    order = np.random.default_rng(a.seed + 1).permutation(len(points))
    ref_cache = {}
    ref = lambda i: ref_cache.setdefault(i, runner.play(points[i]))
    out = {"ppo": a.ppo, "games": a.games, "states": len(points), "horizon": HORIZON, "commit": COMMIT, "checkpoints": list(CHECKPOINTS)}

    # --- controller takeover by situation
    facts = {}
    sits = ("any", "danger_near", "frightened_present", "power_pellet_present")
    rows = {s: [] for s in sits}
    for i in order[:a.takeover]:
        p = points[i]
        if p["policy_action"] == p["controller_action"]:
            continue
        f = facts.setdefault(i, StateFacts(p["raw"]))
        take = runner.play(p, controller_intervention)
        r = ref(i)
        assert take["replay_ok"] and r["replay_ok"]
        for s in sits:
            if f.situation(s):
                rows[s].append((p["game"], take["checkpoints"][HORIZON], r["checkpoints"][HORIZON]))
    out["controller_takeover"] = {s: stats_for(v, "pellets_eaten") for s, v in rows.items() if v}
    print("controller takeover from PPO states (net benefit vs PPO continuing, 240 steps):", flush=True)
    for s, v in out["controller_takeover"].items():
        print(f"  {s:22s} n={v['n']:3d} games={v['games']:2d} better {v['better']} worse {v['worse']} same {v['same']} net {v['net_benefit']['mean']:+.2f} [lb {v['net_benefit']['lo']}] "
              f"score {v['score_delta']['mean']:+.0f} deaths {v['death_delta']['mean']:+.2f} (PPO death rate {v['ref_death_rate']:.2f})", flush=True)

    # --- candidate skills under protocol P and protocol S
    if not a.skip_skills:
        cands = {} if a.only_extra else candidates()
        for spec in a.extra:
            name, path, sit, metric = spec.split("|")
            cands[name] = (open(path, encoding="utf-8").read(), {"situation": sit, "metric": metric})
        out["protocol_P"], out["protocol_S"] = {}, protocol_s(cands)
        for name, (src, obj) in cands.items():
            skill = compile_skill(src)
            key = PROGRESS[obj["metric"]]
            pairs, usable, same_act, n_sit = [], 0, 0, 0
            for i in order:
                p = points[i]
                f = facts.setdefault(i, StateFacts(p["raw"]))
                if not f.situation(obj["situation"]):
                    continue
                n_sit += 1
                r = skill.run(build_state(p["raw"], p["ticks"], runner.mode, timers=p["timers"]), 20000)
                if not r.usable:
                    continue
                usable += 1
                if r.action == p["policy_action"]:
                    same_act += 1
                    continue
                if len(pairs) >= a.branches:
                    break
                sk = runner.play(p, skill_intervention(skill))
                assert sk["replay_ok"]
                pairs.append((p["game"], sk["checkpoints"][HORIZON], ref(i)["checkpoints"][HORIZON]))
            res = stats_for(pairs, key) if pairs else None
            out["protocol_P"][name] = {"situation_states_seen": n_sit, "usable": usable, "same_as_ppo": same_act, **(res or {})}
            s_res = out["protocol_S"].get(name)
            f = lambda d: "n/a" if not d or d.get("net_benefit") is None else f"{d['net_benefit']['mean']:+.2f} [lb {d['net_benefit']['lo']}] n={d['n']} deaths {d['death_delta']['mean']:+.3f}"
            print(f"{name[:46]:46s} P(PPO states, PPO ref+continuation): {f(res)} | S(frozen protocol): {f(s_res)}", flush=True)
    write_json(f"counterfactual_ppo_{a.ppo}{'_extra' if a.only_extra else ''}.json", out)
    runner.close()


if __name__ == "__main__":
    main()
