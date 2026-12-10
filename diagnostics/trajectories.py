"""D1/D2: compare PPO gameplay with the pathfinding controller on the same kind of starts, from the games themselves.

    python -m diagnostics.trajectories [--episodes 30] [--seed 9100]

For each policy: survival, pellets, power pellets and ghosts eaten per 1000 steps, time spent close to dangerous ghosts, how often the policy
moves onto a tile the controller treats as dangerous, how often it reverses direction, agreement with the controller, and the circumstances
of every death (evaluator._death_contexts). Nothing here is an acceptance requirement."""
import argparse
import statistics

import numpy as np

from diagnostics.common import PPO_RUNS, controller_policy, graph_of, load_ppo, play_episode, ppo_policy, write_json
from skillforge.discovery import evaluator as E
from skillforge.envs import make_env


def analyse(name, games, graph):
    steps = sum(len(g["trace"]) for g in games)
    per_k = lambda x: 1000 * x / max(steps, 1)
    pills = ghosts_eaten = pellets = near = nearn = reversals = agree = n_act = 0
    deaths, safety = [], {"skill": [0, 0], "controller": [0, 0]}
    first_death, near_by_phase = [], []
    opp = {1: 2, 2: 1, 3: 4, 4: 3}
    for i, g in enumerate(games):
        tr = g["trace"]
        seg = [r[:9] for r in tr]
        prev = None
        died_first = None
        for j, r in enumerate(tr):
            lives, level, score, pac, gh, _, a, base, pel, pil = r
            if prev is not None:
                pills += max(prev[9] - pil, 0)
                if prev[1] == level:
                    pellets += max(prev[8] - pel, 0)
                ghosts_eaten += sum(1 for x, y in zip(prev[4], gh) if x[3] == 3 and y[3] == 4)
                reversals += opp.get(prev[6]) == a
                if died_first is None and lives < prev[0]:
                    died_first = j
            pt, ghs = E._tiles_of(pac, gh)
            d = E._danger_distance(graph, pt, ghs)
            nearn += 1
            near += d is not None and d <= 3
            agree += a == base
            n_act += 1
            prev = r
        first_death.append(died_first if died_first is not None else len(tr))
        E._action_safety(graph, seg, safety)
        ctx = E._death_contexts(graph, seg, i, {"terminated": g["terminated"], "noop_start": g["noop_start"]}, 8)
        for d in ctx:
            d["pills_left"] = tr[d["step"]][9]
        deaths += ctx
    has = lambda f: sum(1 for d in deaths if f(d))
    nd = max(len(deaths), 1)
    unsafe = safety["controller"]
    return {
        "policy": name, "games": len(games), "steps_total": steps, "steps_per_game": steps / len(games),
        "first_death_step_median": statistics.median(first_death), "deaths_per_1000_steps": per_k(len(deaths)),
        "pellets_per_1000_steps": per_k(pellets), "power_pellets_per_1000_steps": per_k(pills), "ghosts_eaten_per_1000_steps": per_k(ghosts_eaten),
        "share_steps_dangerous_ghost_within_3": near / max(nearn, 1), "share_actions_onto_controller_danger_tile": unsafe[0] / max(unsafe[1], 1),
        "reversal_rate": reversals / max(n_act, 1), "agreement_with_controller": agree / max(n_act, 1),
        "death_contexts": {
            "deaths": len(deaths), "median_danger_distance_at_death": statistics.median([d["danger_distance"] for d in deaths if d["danger_distance"] is not None] or [None]),
            "share_with_frightened_ghost_present": has(lambda d: d["frightened_ghosts"] > 0) / nd,
            "share_with_power_pellet_still_on_the_map": has(lambda d: d.get("pills_left", 0) > 0) / nd,
            "share_where_policy_action_differs_from_controller": has(lambda d: d["action_differs"]) / nd,
            "share_dangerous_ghost_within_2_manhattan": has(lambda d: d["dangerous_within_2_manhattan"] > 0) / nd,
            "median_pellets_left": statistics.median([d["pellets_left"] for d in deaths] or [None]),
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=9100)
    a = ap.parse_args(argv)
    results = {}
    policies = {"controller": (None, controller_policy())}
    for k, run in PPO_RUNS.items():
        cfg, model = load_ppo(run)
        policies[k] = (cfg, ppo_policy(cfg, model))
    for name, (cfg, pol) in policies.items():
        cfg = cfg or load_ppo(PPO_RUNS["score_ppo"])[0]
        env = make_env(cfg, noop_max=0)
        rng = np.random.default_rng(a.seed)                       # identical no-op starts for every policy
        games = [play_episode(env, pol, rng, max_steps=6000) for _ in range(a.episodes)]
        results[name] = analyse(name, games, graph_of(env))
        env.close()
        r = results[name]
        print(f"{name:13s} steps/game {r['steps_per_game']:6.0f} first-death median {r['first_death_step_median']:6.0f} deaths/1k {r['deaths_per_1000_steps']:5.2f} "
              f"pellets/1k {r['pellets_per_1000_steps']:5.1f} pills/1k {r['power_pellets_per_1000_steps']:4.2f} ghosts/1k {r['ghosts_eaten_per_1000_steps']:4.2f} "
              f"near-danger {r['share_steps_dangerous_ghost_within_3']:.2f} onto-danger {r['share_actions_onto_controller_danger_tile']:.3f} "
              f"reversal {r['reversal_rate']:.2f} agree {r['agreement_with_controller']:.2f}", flush=True)
        print("   deaths:", r["death_contexts"], flush=True)
    write_json("trajectories.json", results)


if __name__ == "__main__":
    main()
