"""Selection quality of skills under a frozen PPO policy: is a skill better than the policy's own move where it is available, and (for a hybrid policy) does the policy
give it more probability exactly there?

    # a trained HYBRID run: its own manifest skills, with the policy's selection probabilities (quality + availability + selection)
    python -m diagnostics.selection_quality --run runs/exp_hybrid_B_hybrid_s1 --different-states 30
    # any trained STANDARD masked run plus capabilities given as files or reference names (quality + availability; no selection probability exists)
    python -m diagnostics.selection_quality --run runs/speedrun_1M_maskstationary_seed1 --skill my_flee=path/to/skill.py --reference margin_escape
    python -m diagnostics.selection_quality --run runs/speedrun_1M_maskstationary_seed1 --predictive-reference margin_escape --predictive-reference route_planner

Diagnostic only: no weights change, nothing is trained; rewards, skills, manifests and the hybrid architecture are untouched. Capabilities given with --skill / --reference are
evaluated through the same HybridActionSpace the hybrid wrapper uses (reactive and predictive sources alike; a predictive capability gets its simulator from the live game exactly
as in training), but they are NOT selectable by the policy: the policy keeps its own action space.

States. The frozen policy plays games from random no-op starts (0..30) with actions SAMPLED from its own masked distribution; every `--every` decisions the state is a candidate.

Population statistics (every candidate, so the targeted sample below never misrepresents availability or agreement):
    available                   the skill applies and its action is legal (the hybrid mask bit)
    decision class              among available candidates:
        same_action             the skill's primitive equals ppo_primitive (the policy's most probable primitive, skills masked out)
        equivalent              a different action index, but the full native game state (PacmanEnv.state_hash over every snapshot region: positions, ghost modes and timers,
                                RNG, tiles, input latch) of the two branches becomes IDENTICAL within `--equivalence-steps` steps under the same continuation stream. From then on the
                                two branches are the same game, so the advantage is exactly 0. (A no-op and the current heading usually fall here.)
        different               a genuinely different decision: the game states do not reconverge within that window
    p_skill                     the policy's probability of selecting the skill (hybrid runs only; None for capabilities the policy cannot select)
reported overall and by maze distance to the nearest dangerous ghost.

Targeted counterfactual sample. Only `different` decisions are simulated (up to `--different-states` per skill, drawn at random from all different decisions), because the other
classes have advantage 0 by construction. From the native snapshot (skillforge.snapshots, wrapped restore): branch S takes the skill's primitive, branch P takes ppo_primitive, then the
SAME frozen policy continues for `--horizon` decisions with the SAME random stream in both branches (common random numbers, `--seeds` streams). advantage = outcome(S) - outcome(P).
Population-level effects are reported as share_different x mean advantage, so the sample's selection does not inflate them. The first `--check-identical` equivalent and same-action
states per skill are also simulated in full and must give exactly zero (methodology check).

Report per skill: availability (population), agreement classes (population), advantage among genuinely different decisions (quality), and for hybrid runs whether p_skill is higher
where the advantage is positive (selection: mean p_skill by sign, rank AUC, Spearman). A `suitability` block summarises, without any gate, what a skill-aware observation experiment
needs from a capability: availability, genuinely different recommendations, and heterogeneous advantage (some confidently positive AND some confidently negative states)."""
import argparse
import contextlib
import json
import os
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skillforge import snapshots                                             # noqa: E402
from skillforge.config import mask_mode                                      # noqa: E402
from skillforge.envs import make_env, raw_observation                        # noqa: E402
from skillforge.evaluate import load_model, run_config                       # noqa: E402
from skillforge.skills.api import build_state                                # noqa: E402
from skillforge.skills.hybrid_env import find_hybrid                         # noqa: E402
from skillforge.skills.maze import to_index                                  # noqa: E402

RUN = "runs/exp_hybrid_B_hybrid_s1"
N_PRIM = 5


# ---- policy ----------------------------------------------------------------------------------------------------------

def probs(model, obs, mask):
    """The policy's masked action distribution; `mask` is cut to the policy's own action space (5 for a standard run, 5 + N for a hybrid run)."""
    import torch
    n = int(model.action_space.n)
    with torch.no_grad():
        t, _ = model.policy.obs_to_tensor(obs)
        return model.policy.get_distribution(t, action_masks=np.asarray(mask[:n], dtype=bool)[None]).distribution.probs.cpu().numpy()[0].astype(np.float64)


def sample(p, rng):
    p = p / p.sum()
    return int(rng.choice(len(p), p=p))


# ---- environments ----------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def adhoc_skills(cfg, entries):
    """make_env(cfg) with a HybridActions wrapper over `entries` [(name, version, source)] instead of the run's manifest. The wrapper only resolves the skills (availability,
    action, simulator for predictive ones); the policy still acts in its own action space. Restores the module attribute afterwards."""
    from skillforge.skills import hybrid_env
    from skillforge.skills.hybrid import HybridActionSpace
    space = HybridActionSpace(entries, manifest_hash="adhoc:" + ",".join(n for n, _, _ in entries), mask_mode=mask_mode(cfg))
    original = hybrid_env.build_space
    hybrid_env.build_space = lambda _cfg: space
    # the evaluated policy is a standard 5-action run here (checked in main), so it saw no skill observation keys
    cfg = {**cfg, "hybrid": {**(cfg.get("hybrid") or {}), "manifest": "adhoc", "availability_only": False, "skill_obs": False, "skill_obs_outcomes": False}}
    try:
        yield cfg
    finally:
        hybrid_env.build_space = original


def skill_entries(specs, refs, prefs=()):
    """Capability sources: files (reactive, or predictive with CAPABILITY_KIND = "predictive"; a bare scoring function is composed), reactive references
    (diagnostics/reference_capabilities.ORIGINAL) and predictive references (skillforge/predictive/reference.SOURCES, composed with the shared skeleton)."""
    from skillforge.predictive.language import compose
    out = []
    for spec in specs:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--skill expects NAME=PATH, got {spec!r}")
        src = open(path, encoding="utf-8").read()
        if "def score(state, outcome)" in src and "def skill(" not in src:
            src = compose(src)                                # an LLM predictive candidate stored as its scoring function
        out.append((name, 1, src))
    if refs:
        from diagnostics import reference_capabilities as rc
        for r in refs:
            if r not in rc.ORIGINAL:
                raise SystemExit(f"--reference {r!r}: choose from {sorted(rc.ORIGINAL)}")
            out.append((f"ref_{r}", 1, rc.ORIGINAL[r]))
    if prefs:
        from skillforge.predictive import reference as pr
        for r in prefs:
            if r not in pr.SOURCES:
                raise SystemExit(f"--predictive-reference {r!r}: choose from {sorted(pr.SOURCES)}")
            out.append((f"pred_{r}", 1, pr.composed(r)))
    return out


# ---- circumstance --------------------------------------------------------------------------------------------------------

def circumstance(env, space):
    pe = env.unwrapped
    state = build_state(raw_observation(env), int(pe._obs.ticks), space.mask_mode, timers=pe.timers())
    ghosts = [g.get("tile") for g in state.get("ghosts") if g.get("dangerous")]
    if ghosts:
        dist, _ = state._host.graph.bfs([to_index(t) for t in ghosts])
        danger = int(dist[to_index(state.get("player").get("tile"))])
    else:
        danger = -1
    return {"danger": danger, "pellets_remaining": int(state.get("pellets_remaining")), "level_eaten_share": int(pe._obs.dots_eaten) / 244.0,
            "lives": int(state.get("stats").get("lives")), "level": int(state.get("level").get("number"))}


def danger_bin(d):
    return "none" if d < 0 else "0-3" if d <= 3 else "4-6" if d <= 6 else "7-10" if d <= 10 else "11+"


# ---- branches ------------------------------------------------------------------------------------------------------------

def rollout(env, model, snap, first_action, horizon, seed, hashes=False):
    """Restore `snap`, take `first_action` (a hybrid index: a primitive 0..4 or a skill 5+k), then let the policy play `horizon - 1` sampled decisions with stream `seed`.
    With hashes=True the full native state hash after every step is returned too (for the equivalence check)."""
    obs, info = snapshots.restore(env, snap)
    h = find_hybrid(env)
    lives0, level0 = int(info["lives"]), int(info["level"])
    rng = np.random.default_rng(seed)
    ret, pellets, steps, over = 0.0, 0, 0, False
    trace = []
    for t in range(horizon):
        if t > 0:
            a = sample(probs(model, obs, h.action_masks()), rng)
        else:
            rng.random()                                     # keep the two branches' streams aligned: every decision consumes one draw
            a = first_action
        obs, r, term, trunc, info = env.step(int(a))
        terms = info.get("reward_terms") or {}
        ret += float(r)
        pellets += int(terms.get("pellet", 0))
        steps += 1
        if hashes:
            trace.append(int(env.unwrapped.state_hash()))
        if term or trunc:
            over = bool(term)
            break
    out = {"return": ret, "pellets": pellets, "lives_lost": max(lives0 - int(info["lives"]), 0), "game_over": over, "level_cleared": int(info["level"]) > level0, "steps": steps}
    if hashes:
        out["hashes"] = trace
    return out


def equivalence(env, model, snap, a_skill, a_prim, steps, seed):
    """Step at which the two branches' full native game states become identical under one shared continuation stream (None when they do not within `steps`).
    Identical state + identical stream + a policy that sees only the state => the rest of the two games is identical."""
    S = rollout(env, model, snap, a_skill, steps, seed, hashes=True)
    P = rollout(env, model, snap, a_prim, steps, seed, hashes=True)
    for t, (x, y) in enumerate(zip(S["hashes"], P["hashes"]), 1):
        if x == y:
            return t
    return None


def paired(env, model, snap, a_skill, a_prim, horizon, seeds, base_seed):
    rows = []
    for k in range(seeds):
        s = zlib.crc32(f"{base_seed}:{k}".encode())
        rows.append({"S": rollout(env, model, snap, a_skill, horizon, s), "P": rollout(env, model, snap, a_prim, horizon, s)})
    d = lambda key: [float(r["S"][key]) - float(r["P"][key]) for r in rows]
    return {"adv_return": float(np.mean(d("return"))), "adv_return_se": float(np.std(d("return"), ddof=1) / np.sqrt(seeds)) if seeds > 1 else None,
            "adv_pellets": float(np.mean(d("pellets"))), "adv_lives_lost": float(np.mean(d("lives_lost"))), "adv_level": float(np.mean(d("level_cleared"))),
            "adv_game_over": float(np.mean(d("game_over"))),
            "p_return": float(np.mean([r["P"]["return"] for r in rows])), "p_lives_lost": float(np.mean([r["P"]["lives_lost"] for r in rows])),
            "exact_zero": all(r["S"] == r["P"] for r in rows), "per_seed": rows}


# ---- collection ------------------------------------------------------------------------------------------------------------

def collect(cfg, model, games, every, seed, max_steps):
    env = make_env(cfg, noop_max=30)
    h = find_hybrid(env)
    space = h.space
    pool = []
    rng = np.random.default_rng(seed)
    for g in range(games):
        obs, info = env.reset(seed=int(rng.integers(1 << 30)))
        for t in range(max_steps):
            m = h.action_masks().copy()
            p = probs(model, obs, m)
            if t % every == 0:
                res = h._resolution
                pool.append({"game": g, "t": t, "snap": snapshots.capture(env), "mask": m, "p": p,
                             "skill_actions": [r.action if r.usable else None for r in res.results],
                             "circ": circumstance(env, space), "controller": int(env.unwrapped.baseline_action())})
            obs, _, term, trunc, info = env.step(sample(p, rng))
            if term or trunc:
                break
    return env, space, pool


def record_for(st, k, space, n_policy):
    m, p = st["mask"], st["p"]
    i = N_PRIM + k
    prim = p[:N_PRIM] * m[:N_PRIM]
    prim = prim / prim.sum() if prim.sum() > 0 else prim
    ppo_prim = int(np.argmax(np.where(m[:N_PRIM], prim, -1)))
    sa = st["skill_actions"][k]
    selectable = i < n_policy
    return {"game": st["game"], "t": st["t"], "skill": space.action_name(i), "available": bool(m[i]), "skill_action": sa,
            "p_skill": (float(p[i]) if m[i] else 0.0) if selectable else None,
            "p_skill_relative": (float(p[i] / max(1e-12, p[i] + p[:N_PRIM].sum())) if m[i] else 0.0) if selectable else None,
            "ppo_primitive": ppo_prim, "p_ppo_primitive": float(prim[ppo_prim]),
            "p_skill_action_as_primitive": float(prim[sa]) if sa is not None else None,
            "same_action": sa is not None and sa == ppo_prim,
            "policy_argmax_is_skill": bool(selectable and m[i] and int(np.argmax(np.where(m[:n_policy], p, -1))) == i),
            "controller_action": st["controller"], **st["circ"]}


# ---- statistics --------------------------------------------------------------------------------------------------------------

def auc(pos, neg):
    """P(p_skill of a random positive-advantage state > that of a random negative one), ties count half."""
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def spearman(x, y):
    if len(x) < 5:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_mean(v, seed=1, n=2000):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else None, "lo": None, "hi": None, "n": len(v)}
    rng = np.random.default_rng(seed)
    ms = rng.choice(v, (n, len(v))).mean(axis=1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(ms, 2.5)), "hi": float(np.percentile(ms, 97.5)), "n": len(v)}


def population(rows):
    """Availability and agreement over EVERY candidate (classified rows), overall and by danger distance."""
    def block(rs):
        av = [r for r in rs if r["available"]]
        cls = lambda c: [r for r in av if r.get("decision") == c]
        n_av = max(len(av), 1)
        out = {"candidates": len(rs), "available": len(av), "available_share": len(av) / max(len(rs), 1),
               "same_action_share_of_available": len(cls("same_action")) / n_av, "equivalent_share_of_available": len(cls("equivalent")) / n_av,
               "different_share_of_available": len(cls("different")) / n_av, "different_share_of_candidates": len(cls("different")) / max(len(rs), 1)}
        if av and av[0]["p_skill"] is not None:
            out["mean_p_skill"] = {c: bootstrap_mean([r["p_skill"] for r in cls(c)]) for c in ("same_action", "equivalent", "different")}
        return out
    bins = {}
    for r in rows:
        bins.setdefault(danger_bin(r["danger"]), []).append(r)
    return {"overall": block(rows), "by_danger": {b: block(v) for b, v in sorted(bins.items())}}


def targeted(sample_rows, pop, key="adv_return"):
    """Advantage among simulated genuinely different decisions, selection statistics, and population-weighted effects."""
    diff = [r for r in sample_rows if r.get("cf")]
    out = {"simulated_different_decisions": len(diff)}
    if not diff:
        return out
    adv = [r["cf"][key] for r in diff]
    conf = lambda r: r["cf"]["adv_return_se"] is not None and abs(r["cf"][key]) > 2 * r["cf"]["adv_return_se"]
    out["advantage"] = {"return": bootstrap_mean(adv), "lives_lost": bootstrap_mean([r["cf"]["adv_lives_lost"] for r in diff]),
                        "pellets": bootstrap_mean([r["cf"]["adv_pellets"] for r in diff]),
                        "share_positive": float(np.mean([a > 0 for a in adv])), "share_negative": float(np.mean([a < 0 for a in adv])),
                        "share_zero": float(np.mean([a == 0 for a in adv])),
                        "confident_positive": sum(1 for r in diff if conf(r) and r["cf"][key] > 0), "confident_negative": sum(1 for r in diff if conf(r) and r["cf"][key] < 0)}
    share = pop["overall"]["different_share_of_candidates"]
    m = out["advantage"]["return"]["mean"]
    out["population_effect_if_always_taken"] = {"per_candidate_state": share * m, "note": "share of candidates with a genuinely different available decision x mean advantage"}
    out["oracle_gain_per_candidate_state"] = share * float(np.mean([max(a, 0.0) for a in adv]))
    if diff[0]["p_skill"] is not None:
        pos = [r["p_skill"] for r in diff if r["cf"][key] > 0]
        neg = [r["p_skill"] for r in diff if r["cf"][key] < 0]
        cpos = [r["p_skill"] for r in diff if conf(r) and r["cf"][key] > 0]
        cneg = [r["p_skill"] for r in diff if conf(r) and r["cf"][key] < 0]
        out["selection"] = {"mean_p_skill_when_skill_better": float(np.mean(pos)) if pos else None, "n_better": len(pos),
                            "mean_p_skill_when_skill_worse": float(np.mean(neg)) if neg else None, "n_worse": len(neg),
                            "auc": auc(pos, neg), "spearman_p_skill_vs_advantage": spearman([r["p_skill"] for r in diff], adv),
                            "confident": {"n_better": len(cpos), "n_worse": len(cneg), "auc": auc(cpos, cneg)},
                            "policy_gain_per_candidate_state": share * float(np.mean([r["p_skill_relative"] * r["cf"][key] for r in diff]))}
    strata = {}
    for r in diff:
        strata.setdefault(danger_bin(r["danger"]), []).append(r)
    out["by_danger"] = {b: {"n": len(v), "adv_return": float(np.mean([r["cf"][key] for r in v])), "share_skill_better": float(np.mean([r["cf"][key] > 0 for r in v])),
                            **({"mean_p_skill": float(np.mean([r["p_skill"] for r in v])),
                                "auc": auc([r["p_skill"] for r in v if r["cf"][key] > 0], [r["p_skill"] for r in v if r["cf"][key] < 0])} if v[0]["p_skill"] is not None else {})}
                        for b, v in sorted(strata.items())}
    return out


def suitability(pop, tgt):
    """What a controlled skill-aware observation experiment needs from a capability. Descriptive only; no thresholds, no gate."""
    a = tgt.get("advantage") or {}
    cp, cn = a.get("confident_positive", 0), a.get("confident_negative", 0)
    return {"available_share": pop["overall"]["available_share"], "genuinely_different_share_of_candidates": pop["overall"]["different_share_of_candidates"],
            "confident_positive": cp, "confident_negative": cn, "heterogeneous": bool(cp and cn),
            "reading": ("selection matters: the capability is better in some states and worse in others, so knowing when to use it has value" if cp and cn else
                        "uniformly better where it differs: closer to a better policy than to a choice" if cp and not cn else
                        "uniformly worse or neutral where it differs: little for a selector to gain" if a else "no genuinely different decisions simulated")}


# ---- main ----------------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=RUN, help="a trained masked run (hybrid: its manifest skills are evaluated with their selection probabilities)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--skill", action="append", default=[], metavar="NAME=PATH", help="evaluate this capability source instead of the run's manifest (repeatable)")
    ap.add_argument("--reference", action="append", default=[], help="a hand-written reference capability from diagnostics/reference_capabilities.ORIGINAL (repeatable)")
    ap.add_argument("--predictive-reference", action="append", default=[], help="a hand-written predictive capability from skillforge/predictive/reference.SOURCES (repeatable)")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--every", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--different-states", type=int, default=30, help="genuinely different decisions simulated per skill")
    ap.add_argument("--equivalence-steps", type=int, default=4, help="steps within which the two branches' full game states must reconverge to count as equivalent")
    ap.add_argument("--seeds", type=int, default=4, help="continuation streams per simulated state")
    ap.add_argument("--horizon", type=int, default=240)
    ap.add_argument("--check-identical", type=int, default=2, help="simulate this many same-action and this many equivalent states per skill in full; they must give exactly 0")
    ap.add_argument("--seed", type=int, default=7301)
    ap.add_argument("--out", default="runs/diagnostics/selection_quality")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    run = os.path.join(ROOT, a.run)
    cfg, model = run_config(run), load_model(run, a.checkpoint)
    if mask_mode(cfg) == "none":
        raise SystemExit("the run must be masked (mask.mode = stationary): skills are resolved under the stationary primitive mask")
    entries = skill_entries(a.skill, a.reference, a.predictive_reference)
    if entries and int(model.action_space.n) > N_PRIM:
        raise SystemExit("--skill / --reference / --predictive-reference need a standard (5-action) run; a hybrid run is evaluated with its own manifest")
    if not entries and not (cfg.get("hybrid") or {}).get("manifest"):
        raise SystemExit("a standard run needs capabilities: give --skill NAME=PATH, --reference NAME or --predictive-reference NAME")
    if not entries:
        from skillforge.evaluate import verify_run_manifest
        verify_run_manifest(run, cfg)                       # a hybrid run is evaluated with exactly the manifest recorded at training
    n_policy = int(model.action_space.n)
    t0 = time.time()
    ctx = adhoc_skills(cfg, entries) if entries else contextlib.nullcontext(cfg)
    with ctx as ecfg:
        env, space, pool = collect(ecfg, model, a.games, a.every, a.seed, a.max_steps)
    print(f"{len(pool)} candidate states from {a.games} games in {time.time() - t0:.0f}s; skills {[space.action_name(N_PRIM + k) for k in range(space.n_skills)]}"
          f"{'' if n_policy > N_PRIM else ' (not selectable by this policy: quality and availability only)'}", flush=True)
    rng = np.random.default_rng(a.seed + 1)
    results, timing = {}, {}
    for k in range(space.n_skills):
        name = space.action_name(N_PRIM + k)
        t1 = time.time()
        rows = [record_for(st, k, space, n_policy) for st in pool]
        # classify every available candidate (population statistics), cheapest test first
        for i, r in enumerate(rows):
            if not r["available"]:
                r["decision"] = None
            elif r["same_action"]:
                r["decision"] = "same_action"
            else:
                t_eq = equivalence(env, model, pool[i]["snap"], N_PRIM + k, r["ppo_primitive"], a.equivalence_steps, zlib.crc32(f"{a.seed}:eq:{i}:{k}".encode()))
                r["decision"], r["reconverged_after_steps"] = ("equivalent", t_eq) if t_eq is not None else ("different", None)
        t_class = time.time() - t1
        pop = population(rows)
        print(f"{name}: available {pop['overall']['available']}/{len(rows)}; same action {pop['overall']['same_action_share_of_available']:.0%}, "
              f"equivalent {pop['overall']['equivalent_share_of_available']:.0%}, genuinely different {pop['overall']['different_share_of_available']:.0%} of available "
              f"(classified in {t_class:.0f}s)", flush=True)
        checks = []
        for cls in ("same_action", "equivalent"):
            for i in [j for j, r in enumerate(rows) if r["decision"] == cls][:a.check_identical]:
                cf = paired(env, model, pool[i]["snap"], N_PRIM + k, rows[i]["ppo_primitive"], a.horizon, a.seeds, f"{a.seed}:chk:{i}:{k}")
                checks.append({"class": cls, "index": i, "adv_return": cf["adv_return"], "exact_zero": cf["exact_zero"]})
        diff_idx = [i for i, r in enumerate(rows) if r["decision"] == "different"]
        pick = [int(i) for i in rng.permutation(diff_idx)[:a.different_states]]
        t2 = time.time()
        for n, i in enumerate(pick, 1):
            cf = paired(env, model, pool[i]["snap"], N_PRIM + k, rows[i]["ppo_primitive"], a.horizon, a.seeds, f"{a.seed}:{i}:{k}")
            cf.pop("per_seed")
            rows[i]["cf"] = cf
            if n % 5 == 0 or n == len(pick):
                print(f"  {name}: {n}/{len(pick)} different decisions simulated, {time.time() - t2:.0f}s", flush=True)
        tgt = targeted([rows[i] for i in pick], pop)
        timing[name] = {"classify_seconds": round(t_class, 1), "simulate_seconds": round(time.time() - t2, 1),
                        "seconds_per_simulated_state": round((time.time() - t2) / max(len(pick), 1), 2)}
        results[name] = {"population": pop, "targeted": tgt, "suitability": suitability(pop, tgt), "identical_checks": checks,
                         "rows": [r for r in rows if r["available"]]}
        s = results[name]["suitability"]
        adv = (tgt.get("advantage") or {}).get("return") or {}
        sel = tgt.get("selection") or {}
        print(f"  {name}: mean advantage {adv.get('mean')} (95% CI {adv.get('lo')} .. {adv.get('hi')}, n {adv.get('n')}); confident +{s['confident_positive']} / -{s['confident_negative']}"
              + (f"; AUC {sel.get('auc')}, p_skill better {sel.get('mean_p_skill_when_skill_better')} vs worse {sel.get('mean_p_skill_when_skill_worse')}" if sel else "")
              + f"; checks exact zero: {all(c['exact_zero'] for c in checks) if checks else 'none'}", flush=True)
    env.close()
    os.makedirs(a.out, exist_ok=True)
    out = {"run": a.run, "checkpoint": a.checkpoint or "final", "policy_actions": n_policy, "manifest_hash": space.manifest_hash,
           "action_map": [space.action_name(i) for i in range(space.size)], "args": vars(a), "candidates": len(pool), "timing": timing,
           "sources": {space.action_name(N_PRIM + k): space.skills[k].sha256 for k in range(space.n_skills)},     # which implementation each result is for
           "reward_weights": cfg["reward"]["weights"], "results": results}
    path = os.path.join(a.out, "selection_quality.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"written {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
