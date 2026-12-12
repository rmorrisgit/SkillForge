"""PGD-1: planner-contrast evidence for planner-guided capability discovery (EXPLORATORY diagnostic; no training, no LLM, no library writes).

The handcrafted planner (skillforge/planner.py) is used as a TEACHER and an INSTRUMENT, never as the agent: from states that trained PPO policies actually
reach, it is asked what it would do, and matched counterfactual branches measure what that decision is worth when the PPO policy plays on.

    python -m diagnostics.planner_contrast pilot  [--states-per-policy 90] [--branch-cap 45] [--out runs/planner_contrast/pilot_9711]
    python -m diagnostics.planner_contrast report  runs/planner_contrast/pilot_9711     # aggregate, profiles, clusters, candidate objectives

States. For each policy: states from its own FRESH games (seeded no-op starts) and from curriculum starts (close calls, level-1 endgame, later
levels; skillforge/curriculum.py pools of controller games, then the policy plays 0-8 steps so the state is one the policy reaches). Evidence seeds are
fresh (FRESH_SEED0, CURRICULUM_SEED) and disjoint from the screening (9071) and confirmatory seeds; they are recorded in manifest.json. Objective
generation uses only this evidence; screening and final evaluation must use their own pools.

Branches (matched: every branch starts from the same wrapped snapshot, skillforge/snapshots.py; the policy plays deterministically; horizon H = 240
primitive steps, runs on after a lost life; discount 0.99). Interventions are executed for at most K steps, then the policy plays on:
    ppo              the policy alone
    planner_k{1,5,20} the planner (fixed weights, depth 2, horizon 64, event replanning) in control for K steps
    hold_k20         the planner's FIRST action held while legal (the "is it just a direction?" control)
    short_k20        a short-lookahead planner (depth 1, horizon 16): how much lookahead the gain needs
    controller_k20   the native pathfinding controller (current-state heuristic, no lookahead)
    random_k20       seeded random legal actions (trivial-behaviour reference)
    cap:<name>_k20   each existing experimental LLM capability (runs/complementary_library, exp_001..exp_004) as an OPTION (skills/options.py)
Reward components. The env records EVERY reward term (core + optional, rewards.py) by activating each optional term with weight 1e-9 (the policy's
observations and actions are unaffected; only info["reward_terms"] is filled). Each branch stores the discounted and undiscounted sum of every term, so
the branch return under ANY linear reward formulation is sum_k w_k * D_k, computed offline (report) without re-running anything.
Privileged information. A gain is tagged RNG-relevant when a frightened ghost is present at the state or during the first 64 steps of the planner or
policy branch (the ghost RNG only matters for frightened turns); otherwise the future is a deterministic function of the observable state and timers.
Nothing here rewards selecting a capability; the planner is never part of a learned agent."""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

VERSION = "pgd1-contrast-v1"
H, GAMMA, K, RNG_WINDOW = 240, 0.99, 20, 64
FRESH_SEED0, CURRICULUM_SEED, RANDOM_SEED = 9711000, 9711, 97110
RESERVED_SEEDS = {"screening_dev_seed": [9071], "confirmatory": [9471, 9472, 9571, 9572], "weakness_evidence_v1": [9400, 9401, 9407]}
TINY = 1e-9
PLANNER = {"aggregation": "fixed", "depth": 2, "horizon": 64, "replan": "events"}
SHORT_PLANNER = {"aggregation": "fixed", "depth": 1, "horizon": 16, "replan": "events"}
# role "branch": states + planner query + counterfactual branches; role "agree": states + planner query only (cheap teacher-agreement measurement)
POLICIES = [
    {"name": "speedrun_ppo", "run": "runs/speedrun_1M_maskstationary_seed2", "sha256": "9b4615ad6de84c14a1f81bc38861112414372dc92284918293fd4d6449378d42",
     "role": "branch", "kind": "standard PPO (speedrun, 1M), the pinned reward-aligned reference"},
    {"name": "scratch_ctl_200k", "run": "runs/scratch_ctl_combined_s1", "role": "branch", "kind": "standard PPO from scratch (profile_combined, 200k): matched control"},
    {"name": "bc_d1h64", "run": "runs/planner_bc/bc_d1h64", "role": "branch", "kind": "behaviour clone of the planner (no RL)"},
    {"name": "bcft_200k", "run": "runs/bcft_d1h64_combined_s1", "role": "branch", "kind": "planner-pretrained PPO, fine-tuned 200k (profile_combined)"},
    {"name": "bcft_50k", "run": "runs/bcft_d1h64_combined_s1", "checkpoint": 50000, "role": "agree", "kind": "planner-pretrained PPO, 50k"},
    {"name": "bcft_100k", "run": "runs/bcft_d1h64_combined_s1", "checkpoint": 100000, "role": "agree", "kind": "planner-pretrained PPO, 100k"},
    {"name": "bcft_150k", "run": "runs/bcft_d1h64_combined_s1", "checkpoint": 150000, "role": "agree", "kind": "planner-pretrained PPO, 150k"},
    {"name": "std_combined_1M", "run": "runs/std_profile_combined_s1", "role": "agree", "kind": "standard PPO from scratch (profile_combined, 1M)"},
]
CAPABILITIES = [("exp_001", "ra_safe_pellet"), ("exp_002", "danger_avoid"), ("exp_003", "chase_edible"), ("exp_004", "nav_endgame")]
CAP_LIB = "runs/complementary_library"
# sources: (name, share of a policy's states, curriculum stage weights or None for fresh games)
SOURCES = [("fresh", 0.34, None), ("close_calls", 0.22, {"weight_danger": 1.0}), ("level1_late", 0.22, {"weight_late": 1.0}),
           ("later_levels", 0.22, {"weight_later": 1.0})]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------- environment and policies
def all_terms_cfg(cfg):
    """The policy's run config with every optional reward term active at weight 1e-9: info["reward_terms"] then carries every term."""
    from skillforge import rewards
    c = copy.deepcopy(cfg)
    w = dict(c["reward"]["weights"])
    for t in rewards.OPTIONAL_TERMS:
        if float(w.get(t, 0.0)) == 0.0:
            w[t] = TINY
    c["reward"]["weights"] = w
    return c


def curriculum_cfg(cfg, weights):
    c = copy.deepcopy(cfg)
    base = {"enabled": True, "probability": 1.0, "seed": CURRICULUM_SEED, "pool_games": 32, "interval": 20, "start_noops": 60, "max_level": 4,
            "weight_early": 0.0, "weight_mid": 0.0, "weight_late": 0.0, "weight_later": 0.0}
    if "weight_danger" in weights:                      # close calls: only the close_calls stage is drawn
        base.update(weight_danger=1.0)
    else:
        base.update(weights)
    from skillforge import curriculum
    c["curriculum"] = curriculum.resolve(base)
    return c


class Policy:
    def __init__(self, spec):
        from skillforge.discovery.reference import provenance
        from skillforge.evaluate import load_model, run_config
        self.spec, self.name = spec, spec["name"]
        self.prov = provenance({k: spec[k] for k in ("name", "run", "checkpoint", "sha256") if spec.get(k) is not None})
        self.cfg = run_config(spec["run"])
        self.model = load_model(spec["run"], spec.get("checkpoint"))
        from skillforge.config import mask_mode
        self.mode = mask_mode(self.cfg)

    def act(self, obs, raw):
        from skillforge.masking import action_mask
        if self.mode == "none":
            return int(self.model.predict(obs, deterministic=True)[0])
        return int(self.model.predict(obs, deterministic=True, action_masks=action_mask(raw, self.mode))[0])


class Env:
    """One wrapped env (the policy's own stack, all reward terms recorded), its planners and simulator, and labels."""

    def __init__(self, cfg, source, stage_weights):
        from skillforge.envs import make_env
        from skillforge.planner import Planner
        self.source = source
        if stage_weights is None:
            self.env = make_env(all_terms_cfg(cfg), noop_max=30)
        else:
            self.env = make_env(all_terms_cfg(curriculum_cfg(cfg, stage_weights)), curriculum=True)
        self.pe = self.env.unwrapped
        self.planner = Planner(self.pe, PLANNER)
        self.short = Planner(self.pe, SHORT_PLANNER)
        self.sim = None

    def close(self):
        for p in (self.planner, self.short):
            p.close()
        if self.sim is not None:
            self.sim.close()
        self.env.close()

    def raw(self):
        from skillforge.envs import raw_observation
        return raw_observation(self.env)

    def skill_state(self, skill, info):
        from skillforge.skills.api import build_state
        sim = None
        if getattr(skill, "kind", "reactive") == "predictive":
            from skillforge.predictive.simulator import SimContext, Simulator
            if self.sim is None:
                self.sim = Simulator(mask_mode="stationary")
            sim = SimContext(self.sim, live=self.pe)
        return build_state(self.raw(), int(info["ticks"]), "stationary", timers=self.pe.timers(), sim=sim)


def fresh_query(planner):
    """Ask a reused planner for a decision at the live state as if it had just been created (forces a replan)."""
    planner.plan, planner.left, planner.prev, planner.pos = None, 0, None, 0
    return planner.decide()


def load_capabilities():
    from skillforge.skills.runtime import compile_skill
    caps = []
    for sid, short in CAPABILITIES:
        d = os.path.join(CAP_LIB, "skills", sid, "v1")
        src = open(os.path.join(d, "skill.py"), encoding="utf-8").read()
        rec = json.load(open(os.path.join(d, "record.json")))
        import hashlib
        caps.append({"id": sid, "name": short, "skill": compile_skill(src), "sha256": hashlib.sha256(src.encode()).hexdigest(),
                     "kind": getattr(compile_skill(src), "kind", "reactive"), "record_name": rec.get("name"),
                     "input_class": (rec.get("provenance") or {}).get("input_class")})
    return caps


# ---------------------------------------------------------------------------------------------------------------- labels
def labels(e, raw, info):
    from skillforge.rewards import distance_matrix, nearest_pellet_distance
    from skillforge.skills.api import DANGEROUS_MODES, ghost_tile, player_tile, scatter_chase_phase
    from skillforge.skills.maze import blocked_bytes, to_index
    tiles = np.asarray(raw["tiles"])
    D = distance_matrix(blocked_bytes(tiles))
    pac = to_index(player_tile(raw))
    dang = [int(D[pac, to_index(ghost_tile(raw, i))]) for i in range(4) if int(raw["ghosts"][i][3]) in DANGEROUS_MODES]
    dang = [d for d in dang if d >= 0]
    tm = e.pe.timers()
    left = int(np.count_nonzero((tiles == 2) | (tiles == 3)))
    near = nearest_pellet_distance(raw)
    mode, _ = scatter_chase_phase(int(tm[5]))
    dd = min(dang) if dang else 99
    return {"level": int(info["level"]) + 1, "lives": int(info["lives"]), "pellets_left": left, "pills_left": int(np.count_nonzero(tiles == 3)),
            "danger_distance": dd, "nearest_pellet": -1 if near is None else int(near), "frightened": int(sum(1 for v in tm[:4] if v > 0)),
            "phase": "scatter" if mode == 2 else "chase", "junction": bool(e.planner._junction(raw)),
            "situations": [s for s, ok in (("close_call", dd <= 3), ("danger_near", dd <= 6), ("frightened_present", any(v > 0 for v in tm[:4])),
                                           ("power_pellet_present", np.count_nonzero(tiles == 3) > 0), ("pellets_far", near is not None and near >= 8),
                                           ("endgame", left <= 60), ("later_level", int(info["level"]) >= 1)) if ok]}


def dominant(decision, policy_action, heading):
    """The planner's chosen candidate vs the candidate closest to the policy's action: which weighted component explains the preference."""
    from skillforge.planner import COMPONENTS
    cands = {c["label"]: c for c in decision["candidates"]}
    chosen = cands[decision["chosen"]]
    a = heading if policy_action == 0 else policy_action
    comp = cands.get(f"hold{a}") or cands.get("controller")
    w = decision["weights"]
    diff = {k: w[k] * (chosen["components"][k] - comp["components"][k]) for k in COMPONENTS}
    best = max(diff, key=diff.get)
    kind = "controller" if decision["chosen"] == "controller" else "compound" if ">" in decision["chosen"] else "hold"
    return (best if diff[best] > 1e-6 else "tie"), {k: round(v, 2) for k, v in diff.items()}, kind, comp["label"]


# ---------------------------------------------------------------------------------------------------------------- branches
def branch(e, pol, snap, kind, k, first=None, cap=None, rng_seed=0):
    """One matched branch from `snap`: the intervention for at most k steps, then the policy, for H steps. Returns per-term sums and outcomes."""
    from skillforge import rewards
    from skillforge import snapshots as snaps
    from skillforge.masking import action_mask
    from skillforge.skills.options import OptionExecution
    obs, info = snaps.restore(e.env, snap)
    terms = rewards.ALL_TERMS
    disc, und = {t: 0.0 for t in terms}, {t: 0.0 for t in terms}
    lives0, level0 = int(info["lives"]), int(info["level"])
    lives_prev, level_prev = lives0, level0
    out = {"kind": kind, "k": k, "died_step": None, "lives_lost": 0, "levels_cleared": 0, "steps": 0, "intervention_steps": 0, "frightened_seen": False,
           "ghosts_eaten": 0, "option": None}
    rng = np.random.default_rng([RANDOM_SEED, rng_seed])
    planner = e.planner if kind == "planner" else e.short if kind == "short" else None
    if planner is not None:
        planner.plan, planner.left, planner.prev, planner.pos = None, 0, None, 0
    option = OptionExecution(k, GAMMA) if kind == "cap" else None
    active = kind != "ppo"
    for t in range(H):
        raw = e.raw()
        if t < RNG_WINDOW and any(v > 0 for v in e.pe.timers()[:4]):
            out["frightened_seen"] = True
        a, by_intervention = None, False
        if active and t < k:
            mask = action_mask(raw, "stationary")
            if kind == "planner" or kind == "short":
                a = planner.decide()
                if not mask[a]:
                    a = None
            elif kind == "hold":
                a = first if mask[first] else None
            elif kind == "controller":
                a = int(e.pe.baseline_action())
            elif kind == "random":
                a = int(rng.choice(np.flatnonzero(mask)))
            elif kind == "cap":
                a = option.decide(cap.run(e.skill_state(cap, info), 20000)) if option.active else None
            if a is None:
                active = False                              # the intervention ended (option semantics): the policy plays on
            else:
                out["intervention_steps"] += 1
                by_intervention = True
        if a is None:
            a = pol.act(obs, raw)
        obs, reward, term, trunc, info = e.env.step(int(a))
        rt = info["reward_terms"]
        for tname in terms:
            v = float(rt.get(tname, 0.0))
            disc[tname] += (GAMMA ** t) * v
            und[tname] += v
        lost = int(info["lives"]) < lives_prev
        cleared = int(info["level"]) > level_prev
        if option is not None and by_intervention:
            option.record(reward, life_lost=lost, level_cleared=cleared, done=term or trunc)
            if not option.active:
                active = False
        elif by_intervention and (lost or cleared):          # every intervention ends at a lost life or a cleared level (option semantics)
            active = False
        lives_prev, level_prev = int(info["lives"]), int(info["level"])
        out["lives_lost"] += int(lost)
        out["levels_cleared"] += int(cleared)
        out["ghosts_eaten"] += int(rt.get("ghost", 0) or 0)
        if lost and out["died_step"] is None:
            out["died_step"] = t
        out["steps"] = t + 1
        if term or trunc:
            if out["died_step"] is None and term:
                out["died_step"] = t
            break
    out["disc"] = {t: round(v, 6) for t, v in disc.items()}
    out["sum"] = {t: round(v, 4) for t, v in und.items()}
    out["pellets"] = int(round(und["pellet"]))
    if option is not None:
        out["option"] = option.summary()
    return out


# ---------------------------------------------------------------------------------------------------------------- pilot
def collect_states(pol, envs, n, seed_base):
    """States of `pol` from fresh games and curriculum starts. Each state: wrapped snapshot + labels + the policy's action + the obs."""
    from skillforge import snapshots as snaps
    states = []
    for si, (src, share, _w) in enumerate(SOURCES):
        e = envs[src]
        want = max(1, int(round(n * share)))
        got, game = 0, 0
        while got < want and game < 60:
            obs, info = e.env.reset(seed=seed_base + 1000 * si + game)
            gid = f"{pol.name}:{src}:{game}"
            term = trunc = False
            if src == "fresh":
                steps, per_game = 0, 0
                while not (term or trunc) and got < want and per_game < 12 and steps < 3000:
                    raw = e.raw()
                    a = pol.act(obs, raw)
                    if steps >= 10 and steps % 15 == 10:
                        states.append(dict(source=src, game=gid, step=steps, obs=obs, info=info, snap=snaps.capture(e.env), raw=raw, policy_action=a))
                        got += 1
                        per_game += 1
                    obs, _, term, trunc, info = e.env.step(a)
                    steps += 1
            else:
                r = int(np.random.default_rng([seed_base, game]).integers(0, 9))
                for _i in range(r):
                    if term or trunc:
                        break
                    obs, _, term, trunc, info = e.env.step(pol.act(obs, e.raw()))
                if not (term or trunc):
                    raw = e.raw()
                    states.append(dict(source=src, game=gid, step=r, obs=obs, info=info, snap=snaps.capture(e.env), raw=raw, policy_action=pol.act(obs, raw),
                                       start=info.get("curriculum_start")))
                    got += 1
            game += 1
    return states


def pilot(a):
    from skillforge import snapshots as snaps
    from skillforge.predictive.evaluator import same_move
    from skillforge.skills.api import DIR_TO_ACTION
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "states.jsonl")):
        raise SystemExit(f"{a.out} already holds a pilot; choose a new --out (nothing is overwritten)")
    caps = load_capabilities()
    manifest = {"version": VERSION, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "horizon": H, "gamma": GAMMA, "intervention_budget": K,
                "budgets": [1, 5, 20], "planner": PLANNER, "short_planner": SHORT_PLANNER, "rng_window": RNG_WINDOW,
                "data_role": "objective generation evidence only (never screening, never final evaluation)",
                "seeds": {"fresh_game_base": FRESH_SEED0, "curriculum_pool_seed": CURRICULUM_SEED, "random_option_seed": RANDOM_SEED},
                "reserved_seeds_not_used": RESERVED_SEEDS, "sources": [s[0] for s in SOURCES], "states_per_policy": a.states_per_policy,
                "branch_cap_per_policy": a.branch_cap, "agreement_controls_per_policy": a.agree_controls,
                "capabilities": [{k: c[k] for k in ("id", "name", "sha256", "kind", "record_name", "input_class")} for c in caps],
                "reward_recording": "every optional term active at weight 1e-9 (observations and actions unchanged); per-term discounted and undiscounted sums",
                "policies": []}
    fs, fb = open(os.path.join(a.out, "states.jsonl"), "w"), open(os.path.join(a.out, "branches.jsonl"), "w")
    t0, sid = time.time(), 0
    for pi, spec in enumerate(POLICIES):
        if a.only and spec["name"] not in a.only.split(","):
            continue
        pol = Policy(spec)
        manifest["policies"].append({**{k: spec.get(k) for k in ("name", "run", "checkpoint", "role", "kind")}, "provenance": pol.prov})
        n = a.states_per_policy if spec["role"] == "branch" else a.agree_states
        envs = {src: Env(pol.cfg, src, w) for src, _, w in SOURCES}
        try:
            states = collect_states(pol, envs, n, FRESH_SEED0 + 100000 * pi)
            log(f"{pol.name}: {len(states)} states collected")
            disagree, agree = [], []
            for s in states:
                e = envs[s["source"]]
                snaps.restore(e.env, s["snap"])
                raw = s["raw"]
                pa = fresh_query(e.planner)
                dec = e.planner.last_decision
                sa = fresh_query(e.short)
                ca = int(e.pe.baseline_action())
                heading = DIR_TO_ACTION[int(raw["pacman"][2])]
                lab = labels(e, raw, s["info"])
                dom, diff, ckind, comp = dominant(dec, s["policy_action"], heading)
                cap_actions = {}
                for c in caps:
                    snaps.restore(e.env, s["snap"])
                    r = c["skill"].run(e.skill_state(c["skill"], s["info"]), 20000)
                    cap_actions[c["name"]] = int(r.action) if r.usable else None
                rec = {"id": sid, "policy": pol.name, "role": spec["role"], "source": s["source"], "game": s["game"], "step": s["step"], **lab,
                       "policy_action": s["policy_action"], "planner_action": pa, "short_planner_action": sa, "controller_action": ca, "heading": heading,
                       "agree_planner": bool(same_move(pa, s["policy_action"], raw)), "agree_short": bool(same_move(sa, s["policy_action"], raw)),
                       "agree_controller": bool(same_move(ca, s["policy_action"], raw)), "planner_vs_controller": bool(same_move(pa, ca, raw)),
                       "planner_choice": dec["chosen"], "planner_choice_kind": ckind, "comparator": comp, "dominant": dom, "component_diff": diff,
                       "capability_actions": cap_actions,
                       "capability_matches_planner": {k: (v is not None and bool(same_move(v, pa, raw))) for k, v in cap_actions.items()}}
                s["rec"] = rec
                fs.write(json.dumps(rec) + "\n")
                (agree if rec["agree_planner"] else disagree).append(s)
                sid += 1
            fs.flush()
            if spec["role"] != "branch":
                continue
            rng = np.random.default_rng([FRESH_SEED0, pi])
            pick = [disagree[i] for i in sorted(rng.permutation(len(disagree))[: a.branch_cap])]
            ctl = [agree[i] for i in sorted(rng.permutation(len(agree))[: a.agree_controls])]
            log(f"{pol.name}: {len(disagree)} disagreements ({len(disagree) / max(len(states), 1):.0%}); branching {len(pick)} + {len(ctl)} agreement controls")
            for j, s in enumerate(pick + ctl):
                e = envs[s["source"]]
                rec, plan = s["rec"], []
                plan.append(("ppo", 0, {}))
                if s in ctl:
                    plan.append(("planner", K, {}))
                else:
                    plan += [("planner", 1, {}), ("planner", 5, {}), ("planner", K, {}), ("hold", K, {"first": rec["planner_action"]}), ("short", K, {}),
                             ("controller", K, {}), ("random", K, {})]
                    plan += [("cap", K, {"cap": c}) for c in caps if rec["capability_actions"].get(c["name"]) is not None]
                for kind, k, kw in plan:
                    c = kw.get("cap")
                    out = branch(e, pol, s["snap"], kind, k, first=kw.get("first"), cap=c["skill"] if c else None, rng_seed=rec["id"])
                    out.update(state=rec["id"], policy=pol.name, control=s in ctl, name=(f"cap:{c['name']}" if c else kind) + f"_k{k}" if kind != "ppo" else "ppo")
                    fb.write(json.dumps(out) + "\n")
                fb.flush()
                if (j + 1) % 10 == 0:
                    log(f"  {pol.name}: {j + 1}/{len(pick) + len(ctl)} states branched ({time.time() - t0:.0f}s)")
        finally:
            for e in envs.values():
                e.close()
    manifest["wall_seconds"] = round(time.time() - t0, 1)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    fs.close(); fb.close()
    log(f"done in {time.time() - t0:.0f}s: {sid} states")


# ---------------------------------------------------------------------------------------------------------------- reward formulations
def formulations():
    """Linear reward formulations evaluated offline on the recorded components: the configured presets, plus EXPLORATORY new formulations
    (pgd1:*; defined here, not presets, not used for training). None rewards selecting a capability."""
    import tomllib
    from skillforge.config import DEFAULT
    pre = tomllib.load(open(DEFAULT, "rb"))["reward"]["presets"]
    keep = ("speedrun", "safe_speedrun", "survival", "profile_speedrun", "profile_survival", "profile_progress", "profile_strategic", "profile_combined")
    out = {k: dict(pre[k]) for k in keep if k in pre}
    base = {"pellet": 10.0, "level_clear": 1000.0, "step": -0.5}
    out["pgd1:life_value"] = dict(base, level_clear=2000.0, life_loss=-500.0, stagnation=-1.0, repetition=-0.5, reversal=-0.5)
    out["pgd1:escape_aware"] = dict(base, life_loss=-250.0, escape_routes=30.0, danger_margin=15.0, stagnation=-0.5)
    out["pgd1:efficient_clearing"] = dict(base, step=-1.0, life_loss=-100.0, region_clear=30.0, isolation=20.0, exploration=10.0, pellet_progress=0.5,
                                         stagnation=-2.0, repetition=-1.0, reversal=-1.0)
    out["pgd1:frightened_exploit"] = dict(base, life_loss=-100.0, ghost=40.0, pill_timing=25.0)
    out["pgd1:endgame_focus"] = dict(base, level_clear=2000.0, life_loss=-250.0, isolation=30.0, exploration=10.0, stagnation=-2.0)
    out["pgd1:RA-1"] = dict(pre["speedrun"], life_loss=-10.0, pellet_progress=0.2)
    return out


CONTEXT_RULE = (("close_call", "pgd1:escape_aware"), ("danger_near", "pgd1:escape_aware"), ("frightened_present", "pgd1:frightened_exploit"),
                ("endgame", "pgd1:endgame_focus"), (None, "pgd1:efficient_clearing"))


def context_profile(rec):
    """Context-dependent evaluation reward: the formulation is chosen by the situation of the branch state (CONTEXT_RULE, first match)."""
    for sit, prof in CONTEXT_RULE:
        if sit is None or sit in rec["situations"]:
            return prof


def ret(b, w):
    return sum(float(w.get(t, 0.0)) * b["disc"].get(t, 0.0) for t in w)


# ---------------------------------------------------------------------------------------------------------------- report
def boot(values, groups, n=1000, seed=1):
    """Mean and one-sided 95% lower/upper bounds, bootstrap over clusters (games)."""
    values = np.asarray(values, float)
    if not len(values):
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    g = np.asarray(groups)
    uniq = np.unique(g)
    idx = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        sel = np.concatenate([idx[i] for i in pick])
        means.append(values[sel].mean())
    return {"n": int(len(values)), "games": int(len(uniq)), "mean": round(float(values.mean()), 3), "lo": round(float(np.quantile(means, 0.05)), 3),
            "hi": round(float(np.quantile(means, 0.95)), 3)}


GROUP = {"survival": "escape", "escape": "escape", "navigation": "navigation", "time": "navigation", "pellets": "collection", "level": "endgame",
         "ghosts": "frightened", "power": "frightened", "tie": "unexplained"}
PRIMARY = ("close_call", "danger_near", "frightened_present", "endgame", "pellets_far", "later_level")
TEMPLATES = {"escape": "configs/objectives/catalogue_strategic/01_predictive_escape.json",
             "navigation": "configs/objectives/catalogue_navigation/01_distant_pellet_navigation.json",
             "endgame": "configs/objectives/catalogue_navigation/05_endgame_cleanup.json",
             "frightened": "configs/objectives/catalogue_strategic/04_frightened_time_management.json",
             "collection": "configs/objectives/reward_aligned/safe_pellet_collection.json"}
TEMPLATE_CONFIG = {"escape": "configs/discovery_predictive_strategic.toml", "frightened": "configs/discovery_predictive_strategic.toml",
                   "navigation": "configs/discovery_predictive_option_nav.toml", "endgame": "configs/discovery_predictive_option_nav.toml",
                   "collection": "configs/discovery_predictive_option_nav.toml"}


def primary_situation(rec):
    return next((s for s in PRIMARY if s in rec["situations"]), "other")


def report(a):
    d = a.dir
    states = {r["id"]: r for r in map(json.loads, open(os.path.join(d, "states.jsonl")))}
    branches = [json.loads(l) for l in open(os.path.join(d, "branches.jsonl"))]
    F = formulations()
    by_state = {}
    for b in branches:
        by_state.setdefault(b["state"], {})[b["name"]] = b
    out = {"version": VERSION, "dir": d, "states": len(states), "branched_states": len(by_state), "formulations": F,
           "context_rule": [list(x) for x in CONTEXT_RULE]}

    # 1. teacher agreement per policy (all states) and by source / situation
    agree = {}
    for r in states.values():
        p = agree.setdefault(r["policy"], {"n": 0, "planner": 0, "short": 0, "controller": 0, "by_source": {}, "by_situation": {}})
        p["n"] += 1
        p["planner"] += r["agree_planner"]; p["short"] += r["agree_short"]; p["controller"] += r["agree_controller"]
        p["by_source"].setdefault(r["source"], [0, 0]); p["by_source"][r["source"]][0] += 1; p["by_source"][r["source"]][1] += r["agree_planner"]
        for s in r["situations"] or ["none"]:
            p["by_situation"].setdefault(s, [0, 0]); p["by_situation"][s][0] += 1; p["by_situation"][s][1] += r["agree_planner"]
    out["teacher_agreement"] = {k: {"states": v["n"], "agree_planner": round(v["planner"] / v["n"], 3), "agree_short_planner": round(v["short"] / v["n"], 3),
                                    "agree_controller": round(v["controller"] / v["n"], 3),
                                    "by_source": {s: round(x[1] / x[0], 3) for s, x in v["by_source"].items()},
                                    "by_situation": {s: round(x[1] / x[0], 3) for s, x in v["by_situation"].items() if x[0] >= 5}} for k, v in agree.items()}
    pvc = [r["planner_vs_controller"] for r in states.values()]
    out["planner_equals_controller_share"] = round(float(np.mean(pvc)), 3)

    # 2. intervention gains (disagreement states) vs the policy alone, per formulation
    rows = [(states[sid], bs) for sid, bs in by_state.items() if not bs["ppo"]["control"] and "planner_k20" in bs]
    ctl_rows = [(states[sid], bs) for sid, bs in by_state.items() if bs["ppo"]["control"]]
    names = sorted({n for _, bs in rows for n in bs if n != "ppo"})
    gains = {}
    for fname, w in list(F.items()) + [("context", None)]:
        g = {}
        for n in names:
            v, grp = [], []
            for r, bs in rows:
                if n not in bs:
                    continue
                ww = F[context_profile(r)] if w is None else w
                v.append(ret(bs[n], ww) - ret(bs["ppo"], ww)); grp.append(r["game"])
            g[n] = boot(v, grp)
        gains[fname] = g
    out["intervention_gain"] = gains
    # outcome-level (reward-free) effects of the main interventions
    def outcome(n):
        d1, l1, p1, lv = [], [], [], []
        grp = []
        for r, bs in rows:
            if n not in bs:
                continue
            x, y = bs[n], bs["ppo"]
            d1.append(float(x["died_step"] is not None) - float(y["died_step"] is not None))
            l1.append(x["lives_lost"] - y["lives_lost"]); p1.append(x["pellets"] - y["pellets"]); lv.append(x["levels_cleared"] - y["levels_cleared"])
            grp.append(r["game"])
        return {"first_life_lost": boot(d1, grp), "lives_lost": boot(l1, grp), "pellets": boot(p1, grp), "levels_cleared": boot(lv, grp)}
    out["outcome_effect"] = {n: outcome(n) for n in names}
    out["agreement_controls"] = {"states": len(ctl_rows), "planner_k20_gain_speedrun": boot([ret(bs["planner_k20"], F["speedrun"]) - ret(bs["ppo"], F["speedrun"])
                                                                                             for r, bs in ctl_rows], [r["game"] for r, _ in ctl_rows])}

    # 3. privileged information, holding, lookahead: decomposition of the planner_k20 gain (speedrun, the reference's reward; and context)
    def share(fname):
        w = F.get(fname)
        tot, rng_part, rows_rng = 0.0, 0.0, []
        res = {}
        for r, bs in rows:
            ww = F[context_profile(r)] if w is None else w
            gp = ret(bs["planner_k20"], ww) - ret(bs["ppo"], ww)
            rng_rel = bool(r["frightened"]) or bs["planner_k20"]["frightened_seen"] or bs["ppo"]["frightened_seen"]
            rows_rng.append((r, bs, gp, rng_rel))
        pos = [x for x in rows_rng if x[2] > 0]
        tot = sum(x[2] for x in pos)
        res["positive_gain_states"] = len(pos)
        res["share_of_positive_gain_without_frightened_ghosts"] = round(sum(x[2] for x in pos if not x[3]) / tot, 3) if tot else None
        for ctrl in ("hold_k20", "short_k20", "controller_k20", "planner_k1", "planner_k5"):
            v = [ret(bs[ctrl], F[context_profile(r)] if w is None else w) - ret(bs["ppo"], F[context_profile(r)] if w is None else w) for r, bs, gp, _ in pos if ctrl in bs]
            res[f"recovered_by_{ctrl}"] = round(sum(v) / tot, 3) if tot else None
        gaps = [(gp - (ret(bs["hold_k20"], F[context_profile(r)] if w is None else w) - ret(bs["ppo"], F[context_profile(r)] if w is None else w))) for r, bs, gp, _ in rows_rng]
        res["planner_minus_hold"] = boot(gaps, [x[0]["game"] for x in rows_rng])
        caps = sorted({n for _, bs in rows for n in bs if n.startswith("cap:")})
        res["recovered_by_capabilities"] = {c: round(sum(ret(bs[c], F[context_profile(r)] if w is None else w) - ret(bs["ppo"], F[context_profile(r)] if w is None else w)
                                                       for r, bs, gp, _ in pos if c in bs) / tot, 3) if tot else None for c in caps}
        res["capability_usable_share_in_positive_states"] = {c: round(sum(1 for r, bs, gp, _ in pos if c in bs) / max(len(pos), 1), 3) for c in caps}
        return res
    out["decomposition"] = {f: share(f) for f in ("speedrun", "profile_combined", "pgd1:life_value", "context")}

    # 4. clusters: dominant planner component x primary situation, gain under every formulation
    clusters = {}
    for r, bs in rows:
        key = f"{GROUP.get(r['dominant'], r['dominant'])}|{primary_situation(r)}"
        clusters.setdefault(key, []).append((r, bs))
    cl = {}
    for key, items in clusters.items():
        g = {}
        for fname, w in list(F.items()) + [("context", None)]:
            vals = [ret(bs["planner_k20"], F[context_profile(r)] if w is None else w) - ret(bs["ppo"], F[context_profile(r)] if w is None else w) for r, bs in items]
            g[fname] = boot(vals, [r["game"] for r, _ in items])
        hold = boot([(ret(bs["planner_k20"], F["speedrun"]) - ret(bs["hold_k20"], F["speedrun"])) for r, bs in items], [r["game"] for r, _ in items])
        ctrl = boot([(ret(bs["controller_k20"], F["speedrun"]) - ret(bs["ppo"], F["speedrun"])) for r, bs in items], [r["game"] for r, _ in items])
        died = boot([float(bs["planner_k20"]["died_step"] is not None) - float(bs["ppo"]["died_step"] is not None) for r, bs in items], [r["game"] for r, _ in items])
        rngs = float(np.mean([bool(r["frightened"]) or bs["planner_k20"]["frightened_seen"] or bs["ppo"]["frightened_seen"] for r, bs in items]))
        caps = {}
        for c in sorted({n for _, bs in items for n in bs if n.startswith("cap:")}):
            sub = [(r, bs) for r, bs in items if c in bs]
            caps[c] = {"usable": len(sub), "gain_speedrun": boot([ret(bs[c], F["speedrun"]) - ret(bs["ppo"], F["speedrun"]) for r, bs in sub], [r["game"] for r, _ in sub])}
        cl[key] = {"states": len(items), "policies": sorted({r["policy"] for r, _ in items}), "sources": sorted({r["source"] for r, _ in items}),
                   "planner_choice_kinds": {k: sum(1 for r, _ in items if r["planner_choice_kind"] == k) for k in ("controller", "hold", "compound")},
                   "gain": g, "planner_minus_hold_speedrun": hold, "controller_gain_speedrun": ctrl, "first_life_lost_change": died, "rng_relevant_share": round(rngs, 3),
                   "capabilities": caps}
    out["clusters"] = dict(sorted(cl.items(), key=lambda kv: -kv[1]["states"]))
    # ranking agreement between formulations (Kendall tau over clusters with >= 5 states, by mean gain)
    keys = [k for k, v in cl.items() if v["states"] >= 5]
    def tau(f1, f2):
        x = [cl[k]["gain"][f1]["mean"] for k in keys]; y = [cl[k]["gain"][f2]["mean"] for k in keys]
        n, s = len(keys), 0
        for i in range(n):
            for j in range(i + 1, n):
                s += np.sign((x[i] - x[j]) * (y[i] - y[j]))
        return round(s / (n * (n - 1) / 2), 3) if n > 1 else None
    fnames = list(F) + ["context"]
    out["ranking_tau_vs_speedrun"] = {f: tau("speedrun", f) for f in fnames}
    out["admitted_clusters"] = {f: sorted(k for k in keys if (cl[k]["gain"][f]["lo"] or -1) > 0) for f in fnames}

    # 5. candidate objectives (proposals only: written under the pilot directory, never into configs/)
    out["objective_candidates"] = objectives(d, cl, F)
    json.dump(out, open(os.path.join(d, "report.json"), "w"), indent=1, default=str)
    log(f"report written: {os.path.join(d, 'report.json')}")


def objectives(d, cl, F):
    """Clusters with enough states, a positive lower bound under at least one formulation, and a gain that a held direction does not explain become
    candidate objective statements, by copying the matching catalogue objective (its situation/metric vocabulary) and attaching the measured evidence.
    Each candidate is validated with the discovery parser of its protocol's vocabulary."""
    from skillforge.discovery import config as dcfg
    from skillforge.discovery.schemas import parse_objective, vocabulary_for
    odir = os.path.join(d, "objectives")
    os.makedirs(odir, exist_ok=True)
    out, used = [], set()
    lo_of = lambda g: -1e9 if g.get("lo") is None else g["lo"]
    ranked = sorted(cl.items(), key=lambda kv: -max(lo_of(kv[1]["gain"][f]) for f in kv[1]["gain"]))
    for key, c in ranked:
        group, sit = key.split("|")
        if c["states"] < 6 or group not in TEMPLATES or group in used:
            continue
        best_f = max(c["gain"], key=lambda f: lo_of(c["gain"][f]))
        lo = c["gain"][best_f]["lo"]
        if lo is None or lo <= 0 or (c["planner_minus_hold_speedrun"]["mean"] or 0) <= 0:
            continue
        used.add(group)
        tpl = json.load(open(TEMPLATES[group]))
        obj = {k: tpl[k] for k in ("name", "description", "weakness", "situation", "metric", "min_effect", "min_coverage", "rationale")}
        obj["name"] = f"pgd1_{group}_{sit}"
        obj["weakness"] = (f"Planner-contrast evidence ({VERSION}): in {c['states']} states of {', '.join(c['policies'])} where the planner's decision differs from the "
                           f"policy's ({sit}), the planner in control for {K} steps then the policy changes the discounted return under {best_f} by "
                           f"{c['gain'][best_f]['mean']:+.1f} (95% lower bound {lo:+.1f}); holding the planner's first direction recovers less "
                           f"(planner minus hold {c['planner_minus_hold_speedrun']['mean']:+.1f} under speedrun); first-life-loss change "
                           f"{c['first_life_lost_change']['mean']:+.2f}; {c['rng_relevant_share']:.0%} of these states involve frightened ghosts.")
        obj["rationale"] = tpl.get("rationale", "") + " Objective generated from PGD-1 contrast evidence (the handcrafted planner as teacher); a human-designed instrument, so the input class is human-objective."
        ew = {t: v for t, v in F[best_f].items() if t not in ("score",)} if best_f != "context" else None
        obj["catalogue"] = {"id": f"PGD1-{len(out) + 1}", "title": f"planner-contrast {group} ({sit})", "statement": "objective only: what to achieve, not how",
                            "sources": [os.path.join(d, "report.json"), TEMPLATES[group]], "evaluation_reward_formulation": best_f,
                            **({"evaluation_reward": ew} if ew and group in ("navigation", "endgame", "collection") else {}),
                            "planner_contrast": {"cluster": key, "states": c["states"], "gain": c["gain"][best_f], "planner_minus_hold_speedrun": c["planner_minus_hold_speedrun"],
                                                 "controller_gain_speedrun": c["controller_gain_speedrun"], "rng_relevant_share": c["rng_relevant_share"]}}
        try:
            cfg = dcfg.load(TEMPLATE_CONFIG[group], [])
            parse_objective(json.dumps(obj), cfg["acceptance"], vocabulary_for(cfg))
            valid = True
        except Exception as e:
            valid = f"{type(e).__name__}: {e}"
        path = os.path.join(odir, f"{len(out) + 1:02d}_{obj['name']}.json")
        json.dump(obj, open(path, "w"), indent=1)
        out.append({"file": path, "cluster": key, "group": group, "formulation": best_f, "gain": c["gain"][best_f], "valid": valid, "protocol_config": TEMPLATE_CONFIG[group]})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--states-per-policy", type=int, default=90)
    p.add_argument("--agree-states", type=int, default=40)
    p.add_argument("--branch-cap", type=int, default=45)
    p.add_argument("--agree-controls", type=int, default=6)
    p.add_argument("--only", default="")
    p.add_argument("--out", default="runs/planner_contrast/pilot_9711")
    r = sub.add_parser("report")
    r.add_argument("dir")
    a = ap.parse_args()
    pilot(a) if a.cmd == "pilot" else report(a)
