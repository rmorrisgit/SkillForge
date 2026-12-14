"""EXPERIMENTAL planner-guided PPO: the predictive planner (skillforge/planner.py, human-designed) is a TEACHER; the student is the standard
MaskablePPO policy, which never uses the planner or the simulator when it plays.

    python -m diagnostics.planner_bc collect [--pairs 75000] [--segment 1000] [--explore 0.1] [--out runs/planner_bc/demos_d1h64]
    python -m diagnostics.planner_bc clone   [--data runs/planner_bc/demos_d1h64] [--epochs 12] [--out runs/planner_bc/bc_d1h64]
then fine-tune with skillforge.train --set train.init_model=runs/planner_bc/bc_d1h64/model.zip (see the commands in the report / --help).

collect   The planner (depth 1, horizon 64, fixed weights) plays training-style environments: fresh level-one games (0..30 no-op starts) and
          curriculum starts (skillforge/curriculum.py: every level-1 stage, levels 2-4, close calls; different lives and ghost arrangements),
          each trajectory cut after `segment` steps. With probability `explore` the EXECUTED action is a random legal move while the recorded
          label stays the planner's choice (DAgger-style coverage of states the student will reach). Recorded per step: the student's
          observation (the features_v2 dict the policy sees, nothing else), the stationary action mask, the planner's action, the step's
          training reward under `--objective` (for the value warm start), and the trajectory id and start stage. Train/validation split by
          whole trajectories (every 8th trajectory is validation).
clone     Builds the policy exactly as skillforge.train does (same config: features_v2 observations, MultiInputPolicy, net_arch, mask), then
          minimises the masked negative log-likelihood of the planner's actions (MaskablePPO's own masked distribution), plus a value
          regression on the trajectories' discounted returns divided by their standard deviation (the scale VecNormalize gives PPO's
          rewards; observations are not normalised in SkillForge, so there is no observation statistic to carry over). Keeps the epoch with the
          best validation NLL; writes a run-like directory (config.json, meta.json, model.zip) that skillforge.evaluate,
          diagnostics.gameplay_eval and train.init_model accept.
Future (not implemented): planner-pretrained HYBRID PPO with LLM capabilities. The hybrid action space is 5 + N; the planner's labels are primitive
(0..4), so cloning would train the primitive logits and leave the capability logits at a neutral start, after which PPO decides when a
capability beats the cloned primitive policy. Needs hybrid observations (skill_obs) in the demonstrations; only worth doing if this works."""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np

PLANNER = {"depth": 1, "horizon": 64, "aggregation": "fixed"}
SETS = ['mask.mode="stationary"']


def base_cfg(objective):
    from skillforge import config as C
    return C.load_config(None, SETS + [f'reward.objective="{objective}"'])


def collect(a):
    from skillforge import config as C
    from skillforge.envs import make_env
    from skillforge.planner import Planner
    cfg = base_cfg(a.objective)
    cur = C.load_config(None, SETS + [f'reward.objective="{a.objective}"', "curriculum.enabled=true", "curriculum.probability=1.0",
                                      "curriculum.weight_later=2", "curriculum.weight_danger=2", f"curriculum.seed={a.seed}"])
    envs = {"fresh": make_env(cfg, noop_max=30), "curriculum": make_env(cur, curriculum=True)}
    rng = np.random.default_rng(a.seed)
    keys = list(envs["fresh"].observation_space.spaces)
    buf = {k: [] for k in keys}
    act, mask, rew, traj, start, val = [], [], [], [], [], []
    t0, tid, stats = time.time(), 0, {"planner_ms": 0.0, "decisions": 0, "sim_steps": 0, "explored": 0, "lives_lost": 0, "levels": 0}
    while len(act) < a.pairs:
        kind = "fresh" if rng.random() < a.fresh else "curriculum"
        env = envs[kind]
        obs, info = env.reset(seed=int(rng.integers(1 << 30)))
        stage = info.get("curriculum_start", "fresh")
        planner = Planner(env.unwrapped, PLANNER)
        for _ in range(a.segment):
            m = env.action_masks()
            label = planner.decide()
            if not m[label]:
                label = int(np.flatnonzero(m)[0])
            do = label
            if rng.random() < a.explore:
                do = int(rng.choice(np.flatnonzero(m)))
                planner.left = 0                                         # the plan no longer matches the state: replan next step
                stats["explored"] += 1
            for k in keys:
                buf[k].append(np.asarray(obs[k]))
            act.append(label); mask.append(m.astype(bool)); traj.append(tid); start.append(stage); val.append(tid % 8 == 7)
            obs, r, term, trunc, info = env.step(do)
            rew.append(float(r))
            stats["lives_lost"] += int(info["reward_terms"]["life_loss"])
            stats["levels"] += int(info["reward_terms"]["level_clear"])
            if term or trunc or len(act) >= a.pairs:
                break
        stats["planner_ms"] += 1000 * planner.stats["plan_seconds"]; stats["decisions"] += planner.stats["decisions"]
        stats["sim_steps"] += planner.stats["sim_steps"]
        planner.close()
        tid += 1
        if tid % 10 == 0:
            print(f"  {len(act)} pairs, {tid} trajectories, {time.time() - t0:.0f}s", flush=True)
    for e in envs.values():
        e.close()
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "demos.npz"), **{f"obs_{k}": np.stack(v) for k, v in buf.items()}, action=np.array(act, np.int64),
                        mask=np.stack(mask), reward=np.array(rew, np.float32), trajectory=np.array(traj, np.int32), validation=np.array(val),
                        start=np.array(start))
    meta = {"pairs": len(act), "trajectories": tid, "validation_pairs": int(np.sum(val)), "planner": PLANNER, "objective": a.objective,
            "segment": a.segment, "explore": a.explore, "fresh_share": a.fresh, "seed": a.seed, "wall_seconds": round(time.time() - t0, 1),
            "starts": {s: int(np.sum(np.array(start) == s)) for s in sorted(set(start))},
            "action_histogram": np.bincount(np.array(act), minlength=5).tolist(), "lives_lost": stats["lives_lost"], "levels_cleared": stats["levels"],
            "explored_steps": stats["explored"], "planner_ms_per_decision": round(stats["planner_ms"] / max(stats["decisions"], 1), 2),
            "sim_steps_per_decision": round(stats["sim_steps"] / max(stats["decisions"], 1), 1),
            "observation": "features_v2 dict (the student policy's observation only)", "teacher": "skillforge.planner (human-designed, not an LLM discovery)"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


def clone(a):
    import torch
    from skillforge import config as C
    from skillforge.envs import make_vec_env
    from skillforge.evaluate import algorithm
    from skillforge.train import run_metadata
    torch.manual_seed(a.seed)
    d = np.load(os.path.join(a.data, "demos.npz"))
    dmeta = json.load(open(os.path.join(a.data, "meta.json")))
    cfg = base_cfg(dmeta["objective"])
    venv = make_vec_env(cfg, 1)
    model = algorithm(cfg)("MultiInputPolicy", venv, seed=a.seed, device="cpu", verbose=0, policy_kwargs=dict(net_arch=cfg["policy"]["net_arch"]), **cfg["ppo"])
    venv.close()
    pol = model.policy
    keys = [k[4:] for k in d.files if k.startswith("obs_")]
    obs = {k: torch.as_tensor(d[f"obs_{k}"]).float() for k in keys}
    act, mask, val = torch.as_tensor(d["action"]), torch.as_tensor(d["mask"]), d["validation"].copy()
    if not val.any():                                                  # tiny datasets: the last whole trajectory validates
        val = d["trajectory"] == d["trajectory"].max()
    # value targets: discounted returns within each trajectory, scaled by their std (the reward scale VecNormalize gives PPO)
    g, ret, traj, rew = cfg["ppo"]["gamma"], np.zeros(len(act), np.float32), d["trajectory"], d["reward"]
    run = 0.0
    for i in range(len(act) - 1, -1, -1):
        run = rew[i] + (g * run if i + 1 < len(act) and traj[i + 1] == traj[i] else 0.0)
        ret[i] = run
    scale = float(ret[~val].std() or 1.0)
    target = torch.as_tensor(ret / scale)
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    sub = lambda idx: ({k: v[idx] for k, v in obs.items()}, act[idx], mask[idx], target[idx])

    def losses(idx, train):
        o, y, m, v = sub(idx)
        values, logp, ent = pol.evaluate_actions(o, y, action_masks=m)
        return -logp.mean(), ((values.flatten() - v) ** 2).mean(), ent.mean()

    best, hist, t0 = None, [], time.time()
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        pol.train()
        for b in np.array_split(rng.permutation(tr), max(len(tr) // a.batch, 1)):
            nll, vl, ent = losses(b, True)
            loss = nll + a.value_coef * vl - a.ent_coef * ent
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        pol.eval()
        with torch.no_grad():
            nll_v, vl_v, _ = losses(va, False)
            o, y, m, _ = sub(va)
            pred = pol.get_distribution(o, action_masks=m).distribution.probs.argmax(-1)
            acc = float((pred == y).float().mean())
        hist.append({"epoch": ep + 1, "val_nll": round(float(nll_v), 4), "val_accuracy": round(acc, 4), "val_value_mse": round(float(vl_v), 4)})
        print(hist[-1], flush=True)
        if best is None or nll_v < best[0]:
            best = (float(nll_v), {k: v.clone() for k, v in pol.state_dict().items()}, ep + 1)
    pol.load_state_dict(best[1])
    os.makedirs(a.out, exist_ok=True)
    model_path = os.path.join(a.out, "model.zip")
    model.save(model_path)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    from skillforge import lineage as lineage_mod
    bc_lin = lineage_mod.for_bc_run(
        a.out, pairs=dmeta.get("pairs"), validation_pairs=dmeta.get("validation_pairs"),
        epochs=a.epochs, best_epoch=best[2], teacher=dmeta.get("teacher"),
        planner_sim_steps_per_decision=dmeta.get("sim_steps_per_decision"),
        model_sha256=lineage_mod._sha256(model_path),
    )
    meta = dict(run_metadata(cfg), experiment_type="planner_behaviour_cloning",
                lineage=bc_lin,
                behaviour_cloning={"data": a.data, "data_meta": dmeta, "epochs": a.epochs, "best_epoch": best[2], "lr": a.lr, "batch": a.batch,
                                   "value_coef": a.value_coef, "ent_coef": a.ent_coef, "return_scale": scale, "history": hist,
                                   "wall_seconds": round(time.time() - t0, 1), "note": "no PPO training; the policy plays without the planner"})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2)
    print("wrote", a.out, "best epoch", best[2], "val", hist[best[2] - 1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["collect", "clone"])
    ap.add_argument("--pairs", type=int, default=75000)
    ap.add_argument("--segment", type=int, default=1000)
    ap.add_argument("--explore", type=float, default=0.1)
    ap.add_argument("--fresh", type=float, default=0.4, help="share of trajectories from fresh level-one games (the rest: curriculum starts)")
    ap.add_argument("--objective", default="profile_combined", help="reward recorded for the value warm start (the fine-tuning reward)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default="runs/planner_bc/demos_d1h64")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or ("runs/planner_bc/demos_d1h64" if a.action == "collect" else "runs/planner_bc/bc_d1h64")
    collect(a) if a.action == "collect" else clone(a)
