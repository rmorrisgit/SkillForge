"""Predictive-capability headroom on independent development pools: how much can ONE-STEP advice improve a frozen PPO policy's next decision, and which advisers get it?

    python -m diagnostics.predictive_headroom collect --seed 9081 --states 300 --native-library PATH [--out-dir runs/diagnostics/predictive_headroom]
    python -m diagnostics.predictive_headroom analyse 9081 9091 9101 [--select-on 9081] [--out runs/diagnostics/predictive_headroom/summary.json]

A "decision" is a state the primary reference (speedrun PPO) reaches. An adviser picks the FIRST primitive action; the frozen PPO policy then plays on (with deterministic, noisy or
controller futures). For every legal first action the full outcome table is simulated once in a private native simulator restored from a snapshot, so any chooser's result is a
lookup: no chooser can be favoured by extra simulation. Choosers:
  ppo            the reference policy's own action (the baseline every other chooser is measured against)
  random_legal   the exact expectation over the legal actions
  controller / heading   the scripted controller's action / keep going
  oracle         best first action under a known future (an UPPER BOUND, not an adviser): under the same future it is scored on, and under a different one (cross-future)
  cap:*          the human-reference capabilities (diagnostics/reference_capabilities.py) run in the real skill interpreter; their action where they apply, the PPO action otherwise
  look:*         simulation-based advisers: simulate every first action for h decisions under a PLANNING continuation (heading / controller / PPO), score the facts with a
                 hand-written scoring function, recommend the best; also a bounded beam search
Evaluation futures (what actually happens after the first action): the deterministic PPO policy (primary), PPO with 15% random legal actions, and the scripted controller.
Planning with PPO as the continuation while being evaluated under deterministic PPO is the MATCHED, optimistic case that a deployed capability could not reproduce (it cannot query
the policy being trained); heading and controller planning are the realistic ones.
No threshold, qualification or gate is applied: results rank candidates. Only development pools are used; selection of the best variant is done on one pool and confirmed on the others."""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EVAL_CONTS = ("ppo", "ppo_eps", "controller")
CHECKS = {"ppo": (10, 20, 40, 60, 240), "ppo_eps": (60, 240), "controller": (10, 20, 40, 60, 240, 480), "heading": (10, 20, 40)}
PLAN_H_BY = {"heading": (10, 20, 40), "controller": (10, 20, 40, 60, 240), "ppo": (10, 20, 40, 60, 240)}      # planning horizons available in the stored tables
PLAN_CONTS = tuple(PLAN_H_BY)
ALT_RUNS = {"alt_seed1": "runs/speedrun_1M_maskstationary_seed1", "alt_seed3": "runs/speedrun_1M_maskstationary_seed3"}     # other trained policies, used only as FUTURES (never as the planning model)
EPS = 0.15
SCORE_NAMES = ("safety", "speed", "balanced", "margin_escape", "pellet_lure", "route_planner")
CAP_NAMES = ("margin_escape", "pellet_lure", "route_planner", "window_sweep", "tunnel_run")
TREE = {"controller|h20|d2w3": {"cont": "controller", "h": 20, "depth": 2, "width": 3}}


# ------------------------------------------------------------------------------------------------------------------------------------ simulation
class Ppo:
    """The reference policy as a batched chooser over raw observations of private simulators."""

    def __init__(self, model):
        from skillforge.features import features_v2
        from skillforge.masking import action_mask
        self.model, self.f2, self.mask, self.mode = model, features_v2, action_mask, "stationary"

    def batch(self, raws):
        feats = [self.f2(r) for r in raws]
        obs = {k: np.stack([f[k] for f in feats]) for k in feats[0]}
        masks = np.stack([self.mask(r, self.mode) for r in raws])
        return [int(a) for a in self.model.predict(obs, deterministic=True, action_masks=masks)[0]]

    def single(self, raw):
        return self.batch([raw])[0]


def rollout_lockstep(models, snapshot, actions, cont, checkpoints, ppo, rng_key=None, eps=0.0):
    """Facts of every first action in `actions`, each simulated in its own private model in lockstep (so the policy network is called once per step for all branches), with the
    continuation `cont` after the first action. Returns [{checkpoint: facts}] per action. A branch that ended (first life lost, game over) keeps its final facts."""
    n = len(actions)
    for m, a in zip(models, actions):
        m.load(snapshot)
        m.step(a)
    rngs = [np.random.default_rng(list(rng_key) + [int(a)]) for a in actions] if eps else None
    out = [dict() for _ in range(n)]
    last = max(checkpoints)
    for i in range(n):
        if 1 in checkpoints:
            out[i][1] = models[i].outcome()
    t = 1
    while t < last:
        alive = [i for i in range(n) if not models[i]._trace.done]
        if not alive:
            break
        if cont == "heading":
            acts = [0] * len(alive)
        elif cont == "controller":
            acts = [models[i].controller_action() for i in alive]
        else:
            raws = [models[i].observe() for i in alive]
            acts = ppo.batch(raws)
            if eps:
                for j, i in enumerate(alive):
                    if rngs[i].random() < eps:
                        legal = [int(k) for k in np.nonzero(ppo.mask(raws[j], "stationary"))[0]]
                        acts[j] = legal[int(rngs[i].integers(0, len(legal)))]
        for i, a in zip(alive, acts):
            models[i].step(a)
        t += 1
        if t in checkpoints:
            for i in range(n):
                out[i][t] = models[i].outcome()
    for i in range(n):
        for c in checkpoints:
            if c not in out[i]:
                out[i][c] = models[i].outcome()
    return out


def plain(x):
    return {k: (float(v) if not isinstance(v, (int, np.integer)) else int(v)) for k, v in x.items()}


def collect(a):
    import pacman_gym.env as pgenv
    import torch
    torch.set_num_threads(1)
    if a.native_library:
        pgenv.LIB = os.path.abspath(a.native_library)
    from diagnostics import feasibility as fz
    from diagnostics import reference_capabilities as rc
    from skillforge import forward as fw
    from skillforge.adapters.pacman_forward import PacmanForward
    from skillforge.skills.api import build_state
    from skillforge.skills.runtime import compile_skill
    cfg, ev, proto = fz.build_evaluator(None, integrity=True)
    p = cfg["evaluation"]["ppo_relative"]
    if a.seed in p["confirm_seeds"] or a.seed in cfg["evaluation"]["inspected_seeds"] or a.seed == cfg["evaluation"]["heldout_seed"]:
        raise SystemExit(f"seed {a.seed} is a confirmatory or inspected seed")
    runner = ev._reference_runners()[0]
    t0 = time.time()
    pts = runner.collect_points(a.seed, 1500, capture_snapshots=True)
    idx = sorted(set(np.linspace(0, len(pts) - 1, a.states).astype(int).tolist()))
    print(f"pool {a.seed}: {len(pts)} branch points, {len(idx)} decision states ({time.time() - t0:.0f}s)", flush=True)
    ppo = Ppo(runner.model)
    models = [PacmanForward() for _ in range(5)]
    skills = {n: compile_skill(rc.ORIGINAL[n]) for n in CAP_NAMES}
    skills["flee_within_3"] = compile_skill(fz.FLEE_WITHIN.replace("RADIUS", "3"))
    states = []
    selfcheck = 0
    for n_done, k in enumerate(idx):
        pt = pts[k]
        snap = pt["snapshot"].native
        models[0].load(snap)
        cands = models[0].candidates()
        circ = models[0].describe()
        tabs = {}
        for c, cps in CHECKS.items():
            if c == "ppo_eps":
                res = rollout_lockstep(models, snap, cands, "ppo", cps, ppo, rng_key=(a.seed, k), eps=EPS)
            else:
                res = rollout_lockstep(models, snap, cands, c if c != "heading" else "heading", cps, ppo)
            tabs[c] = {str(act): {str(T): plain(f) for T, f in r.items()} for act, r in zip(cands, res)}
        if selfcheck < 6 and n_done % 40 == 0:                   # the lockstep engine must equal the generic, tested lookahead (heading and controller)
            for c, cont in (("heading", fw.Heading()), ("controller", fw.Controller())):
                gen = fw.lookahead(models[0], snap, cont, fw.Budget(horizon=20, max_steps=1000))
                for o in gen:
                    got = tabs[c][str(o.action)]["20"]
                    want = plain(o.facts)
                    assert got == want, f"lockstep differs from lookahead at state {k} action {o.action} {c}: {got} != {want}"
            selfcheck += 1
        caps = {}
        for name, sk in skills.items():
            r = sk.run(build_state(pt["raw"], pt["ticks"], "stationary", timers=pt["timers"]), 20000)
            caps[name] = {"action": int(r.action) if r.usable else None, "steps": int(r.steps), "error": r.error_kind}
        trees = {}
        for tname, tp in TREE.items():
            for sname in ("safety", "balanced"):
                best, leaves, spent, trunc = fw.tree_search(models[0], snap, fw.Controller() if tp["cont"] == "controller" else fw.Heading(), rc.SCORES[sname], depth=tp["depth"],
                                                           width=tp["width"], budget=fw.Budget(horizon=tp["h"], max_steps=400))
                trees[f"{tname}|{sname}"] = {"action": None if best is None else int(best), "steps": int(spent), "truncated": bool(trunc)}
        states.append({"index": int(k), "episode": int(pt["episode"]), "legal": [int(c) for c in cands], "ppo_action": int(pt["policy_action"]), "controller_action": int(pt["controller_action"]),
                       "circumstance": circ, "tables": tabs, "caps": caps, "trees": trees})
        if (n_done + 1) % 50 == 0:
            print(f"  {n_done + 1}/{len(idx)} states ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.join(ROOT, a.out_dir), exist_ok=True)
    path = os.path.join(ROOT, a.out_dir, f"pool_{a.seed}.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; collected pools are never overwritten")
    import hashlib
    json.dump({"seed": a.seed, "evaluation_protocol_hash": proto, "native_library_sha256": hashlib.sha256(open(pgenv.LIB, "rb").read()).hexdigest(), "eps": EPS,
               "checks": {k: list(v) for k, v in CHECKS.items()}, "states": states, "seconds": round(time.time() - t0, 1),
               "note": "development pool; outcome tables of every legal first action under each future; no threshold applied"}, open(path, "w"))
    print(f"wrote {path} ({time.time() - t0:.0f}s)")
    for m in models:
        m.close()
    return 0


def collect_extra(a):
    """Futures played by OTHER trained policies (a different training seed), for the states already collected in pool_<seed>.json: does advice planned with one policy as the
    continuation survive when a different policy actually plays? Written to pool_<seed>_alt.json; the main file is not modified."""
    import pacman_gym.env as pgenv
    import torch
    torch.set_num_threads(1)
    if a.native_library:
        pgenv.LIB = os.path.abspath(a.native_library)
    from diagnostics import feasibility as fz
    from skillforge.adapters.pacman_forward import PacmanForward
    from skillforge.evaluate import load_model
    pool = json.load(open(os.path.join(ROOT, a.dir, f"pool_{a.seed}.json")))
    path = os.path.join(ROOT, a.dir, f"pool_{a.seed}_alt.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; collected data is never overwritten")
    cfg, ev, _ = fz.build_evaluator(None, integrity=True)
    runner = ev._reference_runners()[0]
    pts = runner.collect_points(a.seed, 1500, capture_snapshots=True)
    models = [PacmanForward() for _ in range(5)]
    alts = {name: Ppo(load_model(os.path.join(ROOT, run), None)) for name, run in ALT_RUNS.items()}
    out, t0 = {"seed": a.seed, "runs": ALT_RUNS, "states": {}}, time.time()
    for n, s in enumerate(pool["states"]):
        pt = pts[s["index"]]
        assert int(pt["policy_action"]) == s["ppo_action"], "the re-collected point differs from the stored one"
        res = {}
        for name, alt in alts.items():
            r = rollout_lockstep(models, pt["snapshot"].native, s["legal"], "ppo", (60, 240), alt)
            res[name] = {str(act): {str(T): plain(f) for T, f in rr.items()} for act, rr in zip(s["legal"], r)}
        out["states"][str(s["index"])] = res
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(pool['states'])} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open(path, "w"))
    print(f"wrote {path} ({time.time() - t0:.0f}s)")
    return 0


# ------------------------------------------------------------------------------------------------------------------------------------ analysis
def lex_key(f):
    """Oracle order: no life lost, then level cleared, then more pellets."""
    return (1 - f["died"], f["level_cleared"], f["pellets_eaten"])


def metrics(f, T):
    return {"died": float(f["died"]), "pellets": float(f["pellets_eaten"]), "cleared": float(f["level_cleared"]), "survival": float(f["steps"] if f["died"] else T),
            "ghosts": float(f["ghosts_eaten"]), "pills": float(f["power_pellets_eaten"])}


def bootstrap(diff, n=2000, seed=1):
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return [float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def bootstrap_clusters(diff, clusters, n=2000, seed=1):
    """Mean difference with a 95% interval from resampling whole GAMES (clusters) with replacement. Decision states of one game are correlated, so this is the honest interval;
    the state-level bootstrap above treats them as independent and is narrower."""
    diff, clusters = np.asarray(diff, float), np.asarray(clusters)
    if len(diff) == 0:
        return None
    ids = np.unique(clusters, return_inverse=True)[1]
    sums, counts = np.bincount(ids, weights=diff), np.bincount(ids)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), (n, len(sums)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return [float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def chooser_actions(pool):
    """{name: [action or None per state]} for every non-oracle chooser; None = the chooser does not apply (the PPO action is used)."""
    from diagnostics import reference_capabilities as rc
    from skillforge import forward as fw
    S = pool["states"]
    ch = {"ppo": [s["ppo_action"] for s in S], "controller": [s["controller_action"] if s["controller_action"] in s["legal"] else None for s in S],
          "heading": [0 if 0 in s["legal"] else None for s in S]}
    for cap in list(S[0]["caps"]):
        ch[f"cap:{cap}"] = [s["caps"][cap]["action"] for s in S]
    for key in S[0]["trees"]:
        ch[f"tree:{key}"] = [s["trees"][key]["action"] for s in S]
    for plan in PLAN_CONTS:
        for h in PLAN_H_BY[plan]:
            for sname in SCORE_NAMES:
                acts = []
                for s in S:
                    outs = [fw.Outcome(int(act), {k: v for k, v in s["tables"][plan if plan != "ppo" else "ppo"][act][str(h)].items()}, 0, False) for act in map(str, s["legal"])]
                    acts.append(fw.choose(outs, rc.SCORES[sname])[0])
                ch[f"look:{plan}|h{h}|{sname}"] = acts
    return ch


def analyse(a):
    pools = {}
    for seed in a.seeds:
        pools[seed] = json.load(open(os.path.join(ROOT, a.dir, f"pool_{seed}.json")))
    futures, checks = list(EVAL_CONTS), dict(CHECKS)
    for seed in a.seeds:                                        # futures played by other trained policies, when collected
        alt_path = os.path.join(ROOT, a.dir, f"pool_{seed}_alt.json")
        if os.path.exists(alt_path):
            alt = json.load(open(alt_path))["states"]
            for s in pools[seed]["states"]:
                for name, tab in alt[str(s["index"])].items():
                    s["tables"][name] = tab
                    if name not in futures:
                        futures.append(name)
                        checks[name] = (60, 240)
    select_on = a.select_on or a.seeds[0]
    out = {"pools": a.seeds, "select_on": select_on, "eval": {}, "notes": []}
    per_pool_choosers = {s: chooser_actions(p) for s, p in pools.items()}
    names = list(per_pool_choosers[a.seeds[0]])
    # per chooser, per eval future and horizon, per pool: arrays of metrics (and paired differences to PPO)
    results = {}
    for seed, pool in pools.items():
        S = pool["states"]
        ch = per_pool_choosers[seed]
        for cont in futures:
            for T in checks[cont]:
                if T < 60:
                    continue
                key = f"{cont}|T{T}"
                tab = [{act: s["tables"][cont][str(act)][str(T)] for act in s["legal"]} for s in S]
                oracle = [max(t, key=lambda act: (lex_key(t[act]), -act)) for t in tab]
                ppo_m = [metrics(tab[i][S[i]["ppo_action"]], T) if S[i]["ppo_action"] in tab[i] else None for i in range(len(S))]
                ok = [i for i in range(len(S)) if ppo_m[i] is not None]
                rows = {}
                for name in names + ["random_legal", "oracle_same_future", "oracle_from_ppo_future"]:
                    ms = []
                    for i in ok:
                        legal = S[i]["legal"]
                        if name == "random_legal":
                            vals = [metrics(tab[i][act], T) for act in legal]
                            ms.append({k: float(np.mean([v[k] for v in vals])) for k in vals[0]})
                        elif name == "oracle_same_future":
                            ms.append(metrics(tab[i][oracle[i]], T))
                        elif name == "oracle_from_ppo_future":
                            ptab = {act: S[i]["tables"]["ppo"][str(act)]["240"] for act in legal}
                            pick = max(ptab, key=lambda act: (lex_key(ptab[act]), -act))
                            ms.append(metrics(tab[i][pick], T))
                        else:
                            act = ch[name][i]
                            act = S[i]["ppo_action"] if act is None or act not in tab[i] else act
                            ms.append(metrics(tab[i][act], T))
                    rows[name] = ms
                results[(seed, key)] = {"ok": ok, "rows": rows, "ppo": [ppo_m[i] for i in ok], "oracle": oracle}
    # summaries
    def summarise(name, key, seeds):
        d_died, d_pel, games, mean = [], [], [], {"died": [], "pellets": [], "cleared": [], "survival": [], "ghosts": [], "pills": []}
        per_seed = {}
        for s in seeds:
            r = results[(s, key)]
            rows, base = r["rows"][name], r["ppo"]
            dd = [b["died"] - m["died"] for b, m in zip(base, rows)]
            dp = [m["pellets"] - b["pellets"] for b, m in zip(base, rows)]
            d_died += dd
            d_pel += dp
            games += [(s, pools[s]["states"][i]["episode"]) for i in r["ok"]]
            for k in mean:
                mean[k] += [m[k] for m in rows]
            per_seed[str(s)] = float(np.mean(dd)) if dd else None
        return {"n": len(d_died), "life_loss_rate": float(np.mean(mean["died"])), "pellets": float(np.mean(mean["pellets"])), "cleared": float(np.mean(mean["cleared"])),
                "survival_steps": float(np.mean(mean["survival"])), "ghosts_eaten": float(np.mean(mean["ghosts"])), "power_pellets_eaten": float(np.mean(mean["pills"])),
                "life_loss_reduction_vs_ppo": bootstrap(d_died), "life_loss_reduction_by_game": bootstrap_clusters(d_died, [f"{s}:{e}" for s, e in games]), "games": len(set(games)), "pellet_gain_vs_ppo": bootstrap(d_pel),
                "reduction_by_pool": per_seed, "pools_improving": int(sum(1 for v in per_seed.values() if v is not None and v > 0)), "pools": len(per_seed)}
    for cont in futures:
        for T in checks[cont]:
            if T < 60:
                continue
            key = f"{cont}|T{T}"
            out["eval"][key] = {name: summarise(name, key, a.seeds) for name in names + ["random_legal", "oracle_same_future", "oracle_from_ppo_future"]}
    out["futures"] = futures
    # selection on one pool, confirmation on the others (primary future: deterministic PPO, 240 steps)
    key = "ppo|T240"
    look = [n for n in names if n.startswith("look:") or n.startswith("tree:")]
    ranked = sorted(look, key=lambda n: -summarise(n, key, [select_on])["life_loss_reduction_vs_ppo"][0])
    others = [s for s in a.seeds if s != select_on]
    out["selection"] = {"selected_on": select_on, "confirmed_on": others, "top": []}
    for n in ranked[:8]:
        out["selection"]["top"].append({"chooser": n, "selection_pool": summarise(n, key, [select_on]), "confirmation_pools": summarise(n, key, others) if others else None,
                                        "confirmation_other_futures": {k: summarise(n, k, others)["life_loss_reduction_vs_ppo"] for k in ("ppo_eps|T240", "controller|T240") if others}})
    # advice quality among decisive states, deterministic PPO future, 240 steps
    adv = {}
    for name in names + ["random_legal"]:
        agree, base_rate, n_dec = [], [], 0
        for seed in a.seeds:
            S, r, ch = pools[seed]["states"], results[(seed, key)], per_pool_choosers[seed]
            for j, i in enumerate(r["ok"]):
                legal = S[i]["legal"]
                tab = {act: S[i]["tables"]["ppo"][str(act)]["240"] for act in legal}
                best = max(lex_key(f) for f in tab.values())
                opt = [act for act in legal if lex_key(tab[act]) == best]
                if len(opt) == len(legal):
                    continue                                   # not decisive: every action ties
                n_dec += 1
                base_rate.append(len(opt) / len(legal))
                if name == "random_legal":
                    agree.append(len(opt) / len(legal))
                else:
                    act = ch[name][i]
                    act = S[i]["ppo_action"] if act is None else act
                    agree.append(float(act in opt))
        adv[name] = {"decisive_states": n_dec, "optimal_rate": float(np.mean(agree)) if agree else None, "random_rate": float(np.mean(base_rate)) if base_rate else None}
    out["advice_quality"] = adv
    # availability, deviation from PPO, action diversity, cost
    prof = {}
    for name in names:
        n = dev = avail = 0
        acts = []
        cost = []
        for seed in a.seeds:
            S, ch = pools[seed]["states"], per_pool_choosers[seed]
            for i, s in enumerate(S):
                n += 1
                act = ch[name][i]
                if act is not None:
                    avail += 1
                    acts.append(act)
                    dev += act != s["ppo_action"]
                if name.startswith("cap:"):
                    cost.append(s["caps"][name[4:]]["steps"])
                if name.startswith("tree:"):
                    cost.append(s["trees"][name[5:]]["steps"])
        h = np.bincount(acts, minlength=5) / max(len(acts), 1)
        prof[name] = {"availability": avail / n, "differs_from_ppo_when_available": dev / max(avail, 1), "action_share": [round(float(x), 3) for x in h],
                      "distinct_actions": int((h > 0).sum()), "mean_cost": float(np.mean(cost)) if cost else None, "cost_unit": "interpreter steps" if name.startswith("cap:") else ("simulated steps" if name.startswith("tree:") else None)}
    out["profile"] = prof
    # behavioural deduplication of simulation-based advisers: the fingerprint is the vector of recommended actions over the pooled decision states (a lookup, no simulation)
    pooled = {n: tuple(a if a is not None else -1 for seed in a_seeds for a in per_pool_choosers[seed][n]) for n in names for a_seeds in [a.seeds]}
    look_names = [n for n in names if n.startswith("look:")]
    groups = {}
    for n in look_names:
        groups.setdefault(pooled[n], []).append(n)
    agree = []
    for i, n in enumerate(look_names):
        for m in look_names[i + 1:]:
            agree.append(float(np.mean([x == y for x, y in zip(pooled[n], pooled[m])])))
    out["deduplication"] = {"look_choosers": len(look_names), "distinct_behaviours": len(groups), "largest_group": max(len(g) for g in groups.values()),
                            "mean_pairwise_agreement": float(np.mean(agree)) if agree else None,
                            "agreement_with_ppo_action": {n: float(np.mean([x == y for x, y in zip(pooled[n], pooled["ppo"])])) for n in ("look:controller|h20|safety", "look:ppo|h40|balanced", "look:heading|h20|balanced")},
                            "examples_identical": [g[:4] for g in groups.values() if len(g) > 1][:5]}
    # strategic benefit by circumstance (threat distance at the decision), primary future
    buckets = {"no threat": lambda c: c["threat_distance"] >= 99, "within 3": lambda c: 0 <= c["threat_distance"] <= 3, "4 to 8": lambda c: 4 <= c["threat_distance"] <= 8, "9 or more": lambda c: 9 <= c["threat_distance"] < 99}
    circ = {}
    for name in ("controller", "oracle_same_future", "random_legal", "cap:margin_escape", "cap:pellet_lure", "cap:route_planner", "cap:flee_within_3", "look:controller|h20|safety",
                 "look:controller|h20|balanced", "look:heading|h20|safety", "look:ppo|h20|safety", "tree:controller|h20|d2w3|safety"):
        if name not in out["eval"][key]:
            continue
        circ[name] = {}
        for bname, f in buckets.items():
            dd = []
            for seed in a.seeds:
                S, r = pools[seed]["states"], results[(seed, key)]
                for j, i in enumerate(r["ok"]):
                    if f(S[i]["circumstance"]):
                        dd.append(r["ppo"][j]["died"] - r["rows"][name][j]["died"])
            circ[name][bname] = {"n": len(dd), "life_loss_reduction_vs_ppo": float(np.mean(dd)) if dd else None}
    out["by_threat_distance"] = circ
    out["circumstance_counts"] = {b: int(sum(1 for seed in a.seeds for s in pools[seed]["states"] if f(s["circumstance"]))) for b, f in buckets.items()}
    path = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1, sort_keys=True)
    print_tables(out)
    return 0


def print_tables(out):
    key = "ppo|T240"
    rows = out["eval"][key]
    print(f"\nPools {out['pools']}, future {key}: life-loss rate, reduction vs the PPO action (95% CI over states), pellets, pools improving")
    order = sorted(rows, key=lambda n: -rows[n]["life_loss_reduction_vs_ppo"][0])
    for n in order[:40]:
        r = rows[n]
        c = r["life_loss_reduction_vs_ppo"]
        print(f"  {n:46s} loss {r['life_loss_rate']:.3f}  reduction {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}]  pellets {r['pellets']:.1f}  pools+ {r['pools_improving']}/{r['pools']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--states", type=int, default=300)
    c.add_argument("--native-library")
    c.add_argument("--out-dir", default="runs/diagnostics/predictive_headroom")
    c.set_defaults(fn=collect)
    x = sub.add_parser("collect-extra")
    x.add_argument("--seed", type=int, required=True)
    x.add_argument("--native-library")
    x.add_argument("--dir", default="runs/diagnostics/predictive_headroom")
    x.set_defaults(fn=collect_extra)
    z = sub.add_parser("analyse")
    z.add_argument("seeds", type=int, nargs="+")
    z.add_argument("--select-on", type=int)
    z.add_argument("--dir", default="runs/diagnostics/predictive_headroom")
    z.add_argument("--out", default="runs/diagnostics/predictive_headroom/summary.json")
    z.set_defaults(fn=analyse)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
