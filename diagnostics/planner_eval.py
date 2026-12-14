"""Gameplay of the EXPERIMENTAL predictive planner (skillforge/planner.py), no training. Same games and metrics as diagnostics.gameplay_eval
(fresh level-one games: argmax-style det from seeded 0..30 no-op starts; the planner is deterministic, so variation comes from the no-op starts
and the evaluation seeds), plus planning cost: decisions per step, wall time and simulated steps per decision, total wall time.

    python -m diagnostics.planner_eval [--games 3] [--seeds 10000] [--variant NAME key=value ...] [--capabilities] [--curriculum] [--out FILE]
Variants (repeatable --variant): e.g. --variant adaptive --variant fixed aggregation=fixed --variant d1 depth=1 --variant step replan=step
--capabilities adds the REACTIVE LLM capabilities of runs/complementary_library as candidate proposers (labelled origin "capability").
Output: runs/planner_eval/<name>.json"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np


def parse_value(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def reactive_proposers():
    """Reactive capabilities of the complementary library as proposers raw -> action (predictive ones need the simulator view; skipped)."""
    from skillforge.skills.api import build_state
    from skillforge.skills.experimental import ExperimentalLibrary
    from skillforge.skills.runtime import compile_skill
    lib = ExperimentalLibrary("runs/complementary_library")
    out = {}
    for e in lib.skills():
        rec, src = lib.get(e["skill_id"])
        sk = compile_skill(src)
        if getattr(sk, "kind", "reactive") != "reactive":
            continue
        def fn(raw, sk=sk):
            r = sk.run(build_state(raw, 0, "stationary"))
            return r.action if r.usable else None
        out[f"{e['skill_id']}:{rec['name']}"] = fn
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10000])
    ap.add_argument("--variant", nargs="+", action="append", default=[])
    ap.add_argument("--capabilities", action="store_true")
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="override env.max_episode_steps (0 = the default 10000)")
    ap.add_argument("--out")
    a = ap.parse_args()
    from diagnostics.gameplay_eval import play, summarize
    from skillforge import config as C
    from skillforge.envs import make_vec_env
    from skillforge.planner import Planner
    sets = ['mask.mode="stationary"'] + ([f"env.max_episode_steps={a.max_steps}"] if a.max_steps else [])
    cfg = C.load_config(None, sets)
    variants = a.variant or [["adaptive"]]
    props = reactive_proposers() if a.capabilities else {}
    out = {"note": "experimental human-designed planner; no training; fresh level-one games", "games": a.games, "seeds": a.seeds, "results": {}}
    for v in variants:
        name, settings = v[0], {k: parse_value(x) for k, x in (kv.split("=", 1) for kv in v[1:])}
        res, cost = {}, {}
        for seed in a.seeds:
            venv = make_vec_env(cfg, 1, noop_max=30)
            planner = Planner(venv.envs[0].unwrapped, settings, props)
            t0 = time.time()
            games = play(venv, lambda obs: np.array([planner.decide()]), a.games, seed)
            wall = time.time() - t0
            st = planner.stats
            res[f"det@{seed}"] = summarize(games)
            cost[f"det@{seed}"] = {"wall_seconds": round(wall, 1), "steps": st["steps"], "decisions": st["decisions"],
                                   "decisions_per_step": round(st["decisions"] / max(st["steps"], 1), 3),
                                   "ms_per_decision": round(1000 * st["plan_seconds"] / max(st["decisions"], 1), 2),
                                   "sim_steps_per_decision": round(st["sim_steps"] / max(st["decisions"], 1), 1),
                                   "steps_per_second": round(st["steps"] / max(wall, 1e-9), 1), "chosen_by_origin": st["chosen"]}
            planner.close(); venv.close()
            r, c = res[f"det@{seed}"], cost[f"det@{seed}"]
            print(f"{name:<14} det@{seed} maxL {r['max_level_reached']} meanL {r['mean_levels_cleared']:.2f} byL {list(r['completion_by_level'].values())} "
                  f"death1 {r['first_death_steps']:.0f} lives {r['lives_lost']} score {r['score']:.0f} stag {r['stagnant_share']:.3f} "
                  f"rev {r['reversals_per_100']} | {c['ms_per_decision']} ms/dec, {c['decisions_per_step']} dec/step, "
                  f"{c['sim_steps_per_decision']} sim/dec, {c['wall_seconds']}s", flush=True)
        out["results"][name] = {"settings": settings, "fresh": res, "cost": cost}
    path = a.out or os.path.join("runs", "planner_eval", "_".join(v[0] for v in variants)[:100] + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
