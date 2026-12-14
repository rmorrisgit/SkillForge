"""Pre-training capability-selection initialization sweep for 3-capability Hybrid PPO (7 -> 8 actions).

Investigates why low-probability warm-starting (`--init-prob 0.02`, bias -0.56) caused Escape H40 (action 7)
to collapse to 0-0.33% deterministic selection, and compares:
  1. `baseline_2cap`: original 7-action model (action 7 masked out).
  2. `auto_invoke_ref`: automatic invocation of action 7 whenever available (`c|a = 100%`).
  3. Constant-bias sweep (`W[7] = 0`, `b[7] = c`) for multiple bias values `c`.
  4. Frozen-trunk linear row-7 BC (`W[7], b[7]` fitted while keeping ALL existing weights and rows 0..6 frozen):
       - `bc_row7_p80`: regresses `logit[7](s)` onto `logS(s) + logit(0.80)` on `mask[7]==True` states
         (uniform ~80% stochastic invocation, near-100% DET argmax without gradient saturation).
       - `bc_row7_p90`: regresses `logit[7](s)` onto `logS(s) + logit(0.90)` on `mask[7]==True` states.
       - `bc_row7_teacher`: selective teacher BC (`y=1` when action 7's H=40 simulated outcome strictly beats
         the 2-cap policy's action; `y=0` otherwise), fitted by weighted BCE on `W[7], b[7]` only.

Every initialization preserves ALL existing weights (`extract_features`, `mlp_extractor`, `value_net`,
`action_net` rows `0..6`) bit-identically, so masking action 7 reproduces the original 7-action policy.

Fresh disjoint seeds:
  9960 (BC dataset collection only)
  9961 (matched pre-training gameplay evaluation sweep, DET + STO)

Usage:
    python -m diagnostics.cap3_init_sweep sweep --out runs/cap3_init_sweep/s9961.json
    python -m diagnostics.cap3_init_sweep export --method bc_row7_p85 --out runs/scratch/bcft_exp001_h60_to_8act_bc_p85
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as C
from skillforge.envs import make_env, raw_observation
from skillforge.evaluate import isolated_rng, load_model
from skillforge.skills.hybrid_env import find_hybrid
from skillforge.skills.library import load_manifest
from skillforge.train import load_experiment

SRC_2CAP_RUN = "runs/bcft_exp001_safe_looping_h60_600k_200k_s1"
MANIFEST_3CAP = "runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json"
EXPERIMENT_3CAP = "bcft_3cap_abstain_escape_h40_200k"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def make_8act_cfg(max_steps=6000, manifest=None):
    m_path = manifest or MANIFEST_3CAP
    lib_dir = os.path.dirname(os.path.abspath(m_path))
    cfg = C.load_config(None, [
        'reward.objective="profile_combined"',
        'mask.mode="stationary"',
        f'hybrid.manifest="{m_path.replace(os.sep, "/")}"',
        f'hybrid.library="{lib_dir.replace(os.sep, "/")}"',
        "hybrid.allow_non_production=true",
        "hybrid.allow_experimental=true",
        "features.timers=false",
    ])
    cfg["env"]["max_episode_steps"] = int(max_steps)
    return cfg


def build_8act_model(src_model, row7_weight, row7_bias):
    """Clone `src_model` (Discrete(7)) to Discrete(8), copying ALL non-action weights and rows 0..6 bit-identically,
    and setting row 7 to `(row7_weight, row7_bias)`."""
    src_n = int(src_model.action_space.n)
    assert src_n == 7, f"expected 7-action source model, got {src_n}"

    class _Spaces(gym.Env):
        observation_space = src_model.observation_space
        action_space = spaces.Discrete(8)

        def reset(self, *, seed=None, options=None):
            return self.observation_space.sample(), {}

        def step(self, a):
            return self.observation_space.sample(), 0.0, True, False, {}

    new = type(src_model)(src_model.policy_class, _Spaces(), policy_kwargs=src_model.policy_kwargs, device="cpu")
    sd_s, sd_n = src_model.policy.state_dict(), new.policy.state_dict()
    for k, v in sd_s.items():
        if not k.startswith("action_net"):
            sd_n[k] = v.clone()
    W, b = sd_s["action_net.weight"], sd_s["action_net.bias"]
    Wn = torch.zeros(8, W.shape[1], dtype=W.dtype)
    bn = torch.zeros(8, dtype=b.dtype)
    Wn[:7] = W.clone()
    bn[:7] = b.clone()
    Wn[7] = torch.as_tensor(row7_weight, dtype=W.dtype)
    bn[7] = float(row7_bias)
    sd_n["action_net.weight"] = Wn
    sd_n["action_net.bias"] = bn
    new.policy.load_state_dict(sd_n)
    return new


def actor_latent_and_logits7(src_model, obs):
    """Return `(latent [D], logits7 [7])` as float32 numpy arrays for one observation."""
    W = src_model.policy.state_dict()["action_net.weight"]
    b = src_model.policy.state_dict()["action_net.bias"]
    with torch.no_grad():
        o = src_model.policy.obs_to_tensor(obs)[0]
        feats = src_model.policy.extract_features(o)
        lat = src_model.policy.mlp_extractor.forward_actor(feats[0] if isinstance(feats, tuple) else feats)
        logits = lat @ W.T + b
        return lat.cpu().numpy()[0].astype(np.float32), logits.cpu().numpy()[0].astype(np.float32)


def _score_h40_outcome(o):
    """Exact same H=40 scoring rule as abstain_escape_h40 (for teacher labeling without extra simulation)."""
    if o["game_over"] or o["life_lost"]:
        return -2000.0 + float(o["death_step"])
    if o["level_cleared"]:
        return 2000.0
    v = 10.0 * float(o["pellets_eaten"]) + 2.0 * float(min(o["end_safe_tiles"], 40))
    d = o["end_pellet_distance"]
    if d is not None and d >= 0:
        v -= 1.0 * float(d)
    if o["power_pellets_eaten"] > 0 and o["ghosts_eaten"] == 0 and o["dangerous_near_power_pellet"] < 1:
        v -= 40.0 * float(o["power_pellets_eaten"])
    return v


def collect_bc_dataset(src_model, seed=9960, n_games=6, max_steps=4000, manifest=None):
    """Collect `mask[7]==True` actor latents, `logS`, `max_logit`, and teacher preference labels.
    Mixes rollouts driven by the 2-cap policy (half) and by auto-invoked action 7 (half) so the dataset
    covers BOTH early-game states the 2-cap policy reaches AND later-level L3-L5 states reached when H40 is active."""
    cfg = make_8act_cfg(max_steps=max_steps, manifest=manifest)
    env = make_env(cfg, noop_max=30)
    h = find_hybrid(env)
    latents, logS_l, maxL_l, teacher_y, masks7_l, logits7_l = [], [], [], [], [], []
    obs_sample = []
    try:
        for gi in range(n_games):
            auto = (gi >= n_games // 2)
            with isolated_rng(seed + gi):
                obs, _ = env.reset(seed=seed + gi)
                for step in range(max_steps):
                    m8 = np.asarray(h.action_masks(), bool)
                    m7 = m8[:7]
                    lat, logits7 = actor_latent_and_logits7(src_model, obs)
                    leg = np.where(m7, logits7, -np.inf)
                    mx = float(leg.max())
                    ls = float(np.log(np.exp(leg - mx).sum()) + mx)
                    a_src = int(np.argmax(leg))
                    if m8[7]:
                        latents.append(lat)
                        logS_l.append(ls)
                        maxL_l.append(mx)
                        masks7_l.append(m7)
                        logits7_l.append(logits7)
                        if len(obs_sample) < 250:
                            obs_sample.append({k: np.array(v, np.float32) for k, v in obs.items()})
                        # Teacher label from already-cached (40, "controller") outcomes (zero extra sim!)
                        res = h._resolution
                        a7_prim = int(res.results[2].action)
                        a_src_prim = a_src if a_src < 5 else int(res.results[a_src - 5].action)
                        cache = getattr(h._sim, "_cache", None) or {}
                        outs40 = cache.get((40, "controller")) or ()
                        by_a = {int(o["action"]): o for o in outs40}
                        if a7_prim in by_a and a_src_prim in by_a:
                            sc7 = _score_h40_outcome(by_a[a7_prim])
                            sc_pol = _score_h40_outcome(by_a[a_src_prim])
                            # Teacher wants action 7 when H40 strictly improves the H=40 survival/progress score
                            y = 1.0 if (a7_prim != a_src_prim and sc7 > sc_pol + 1.0) else 0.0
                        else:
                            y = 1.0 if a7_prim != a_src_prim else 0.0
                        teacher_y.append(y)
                    act = 7 if (auto and m8[7]) else a_src
                    obs, _, term, trunc, _ = env.step(act)
                    if term or trunc:
                        break
    finally:
        env.close()
    return {
        "X": np.stack(latents).astype(np.float32),
        "logS": np.array(logS_l, dtype=np.float32),
        "maxL": np.array(maxL_l, dtype=np.float32),
        "y_teacher": np.array(teacher_y, dtype=np.float32),
        "masks7": np.stack(masks7_l),
        "logits7": np.stack(logits7_l).astype(np.float32),
        "obs_sample": obs_sample,
    }


def fit_row7_calibrated(data, target_prob, l2=10.0):
    """Closed-form ridge regression of `w^T h(s) + b` onto `logS(s) + logit(target_prob)`.
    Tracks the state-varying `logS(s)` scale so `p(a=7 | avail)` stays sharply concentrated near `target_prob`
    (high DET argmax accuracy AND non-saturated PPO gradients everywhere)."""
    X = data["X"].astype(np.float64)
    margin = float(np.log(target_prob / (1.0 - target_prob)))
    y = data["logS"].astype(np.float64) + margin
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(d + 1, dtype=np.float64) * float(l2)
    reg[-1, -1] = 0.0  # do not regularize bias
    theta = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return theta[:-1].astype(np.float32), float(theta[-1])


def fit_row7_teacher_bc(data, l2=1e-2, steps=600, lr=5e-2, pos_weight=1.5):
    """Frozen-trunk logistic BC on `W[7], b[7]` predicting when `abstain_escape_h40` strictly beats the 2-cap policy.
    Uses `p(a=7 | s) = sigmoid(w^T h(s) + b - logS(s))` so the exact softmax probability of action 7 matches `y_teacher`."""
    X = torch.tensor(data["X"], dtype=torch.float32)
    logS = torch.tensor(data["logS"], dtype=torch.float32)
    y = torch.tensor(data["y_teacher"], dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.tensor(float(data["logS"].mean()), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    pw = torch.tensor(float(pos_weight))
    for _ in range(steps):
        opt.zero_grad()
        z = (X @ w + b) - logS
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw) + l2 * (w @ w)
        loss.backward()
        opt.step()
    return w.detach().numpy().astype(np.float32), float(b.detach().item())


def gradient_health_stats(data, w7, b7):
    """Analytical action-7 probability distribution and PPO gradient health on `mask[7]==True` states."""
    logit7 = data["X"] @ w7 + float(b7)
    logS = data["logS"]
    maxL = data["maxL"]
    # Exact softmax prob of action 7 over legal actions: 1 / (1 + exp(logS - logit7))
    z = np.clip(logit7 - logS, -30.0, 30.0)
    p7 = 1.0 / (1.0 + np.exp(-z))
    det_win = float(np.mean(logit7 > maxL))
    return {
        "det_win_rate_a7": round(det_win, 4),
        "p7_mean": round(float(p7.mean()), 4),
        "p7_p10": round(float(np.percentile(p7, 10)), 4),
        "p7_p50": round(float(np.percentile(p7, 50)), 4),
        "p7_p90": round(float(np.percentile(p7, 90)), 4),
        "pct_saturated_gt99": round(float(np.mean(p7 > 0.99)), 4),
        "mean_grad_p1mp": round(float(np.mean(p7 * (1.0 - p7))), 4),
        "logit7_minus_logS_std": round(float(np.std(logit7 - logS)), 3),
        "w7_norm": round(float(np.linalg.norm(w7)), 3),
        "b7": round(float(b7), 3),
    }


def verify_masked_equivalence(src_model, new_model, data):
    """Verify bit-exact preservation of rows 0..6 and masked-action-7 distribution equivalence."""
    sd_s, sd_n = src_model.policy.state_dict(), new_model.policy.state_dict()
    for k, v in sd_s.items():
        if not k.startswith("action_net"):
            assert torch.equal(v, sd_n[k]), f"weight mismatch in {k}"
    assert torch.equal(sd_s["action_net.weight"], sd_n["action_net.weight"][:7])
    assert torch.equal(sd_s["action_net.bias"], sd_n["action_net.bias"][:7])

    obs_l = data["obs_sample"]
    batch = {k: np.stack([o[k] for o in obs_l]) for k in obs_l[0]}
    m7 = data["masks7"][:len(obs_l)]
    m8_off = np.concatenate([m7, np.zeros((len(m7), 1), bool)], axis=1)
    with torch.no_grad():
        o_s = src_model.policy.obs_to_tensor(batch)[0]
        o_n = new_model.policy.obs_to_tensor(batch)[0]
        p_s = src_model.policy.get_distribution(o_s, action_masks=m7).distribution.probs.cpu().numpy()
        p_n = new_model.policy.get_distribution(o_n, action_masks=m8_off).distribution.probs.cpu().numpy()
        v_s = src_model.policy.predict_values(o_s).cpu().numpy()
        v_n = new_model.policy.predict_values(o_n).cpu().numpy()
    return {
        "max_abs_diff_masked": float(np.max(np.abs(p_s - p_n[:, :7]))),
        "greedy_identical_masked": bool(np.array_equal(p_s.argmax(1), p_n[:, :7].argmax(1))),
        "value_max_abs_diff": float(np.max(np.abs(v_s - v_n))),
    }


def eval_candidate_games(model, cfg, seed, n_games, auto_invoke=False, disable_a7=False):
    """Run matched DET (noop_max=30) and STO (noop_max=0) games on the 8-action env."""
    out = {}
    for mode, det, noop_max, sbase in (("det", True, 30, seed), ("sto", False, 0, seed + 500)):
        env = make_env(cfg, noop_max=noop_max)
        h = find_hybrid(env)
        if disable_a7:
            h.disabled_actions = {7}
        games = []
        try:
            with isolated_rng(sbase):
                for gi in range(n_games):
                    obs, info = env.reset(seed=sbase + gi)
                    cur_lives, cur_level, dots_prev = int(info["lives"]), int(info["level"]), int(info["dots_eaten"])
                    since, stag, steps = 0, 0, 0
                    first_death = None
                    a7_avail, a7_sel = 0, 0
                    run_len, runs = 0, []
                    a5_sel, a6_sel = 0, 0
                    done = False
                    while not done:
                        m8 = h.action_masks()
                        if auto_invoke and m8[7]:
                            act = 7
                        else:
                            act = int(model.predict(obs, deterministic=det, action_masks=m8)[0])
                        if m8[7]:
                            a7_avail += 1
                        if act == 7:
                            a7_sel += 1
                            run_len += 1
                        else:
                            if run_len > 0:
                                runs.append(run_len)
                                run_len = 0
                        if act == 5:
                            a5_sel += 1
                        elif act == 6:
                            a6_sel += 1
                        obs, _, term, trunc, info = env.step(act)
                        done = bool(term or trunc)
                        steps += 1
                        lv, lvl, dots = int(info["lives"]), int(info["level"]), int(info["dots_eaten"])
                        if lvl > cur_level:
                            cur_level, dots_prev, since = lvl, dots, 0
                        else:
                            since = 0 if dots > dots_prev else since + 1
                            dots_prev = dots
                        if since >= 50:
                            stag += 1
                        if lv < cur_lives:
                            if first_death is None:
                                first_death = steps
                            cur_lives, since = lv, 0
                    if run_len > 0:
                        runs.append(run_len)
                    games.append({
                        "levels_cleared": int(info["level"]),
                        "score": int(info["score"]),
                        "steps": steps,
                        "first_death": first_death if first_death is not None else steps,
                        "stagnant_frac": stag / max(steps, 1),
                        "a7_avail": a7_avail,
                        "a7_sel": a7_sel,
                        "a5_sel": a5_sel,
                        "a6_sel": a6_sel,
                        "runs": runs,
                    })
        finally:
            env.close()
        tot_steps = sum(g["steps"] for g in games)
        tot_a7_av = sum(g["a7_avail"] for g in games)
        tot_a7_sel = sum(g["a7_sel"] for g in games)
        all_runs = [r for g in games for r in g["runs"]]
        lvls = [g["levels_cleared"] for g in games]
        out[mode] = {
            "games": n_games,
            "mean_levels": round(float(np.mean(lvls)), 2),
            "max_levels": int(max(lvls)),
            "L1": round(float(np.mean([x >= 1 for x in lvls])), 2),
            "L2": round(float(np.mean([x >= 2 for x in lvls])), 2),
            "L3": round(float(np.mean([x >= 3 for x in lvls])), 2),
            "L4": round(float(np.mean([x >= 4 for x in lvls])), 2),
            "L5": round(float(np.mean([x >= 5 for x in lvls])), 2),
            "score": round(float(np.mean([g["score"] for g in games])), 0),
            "first_death": round(float(np.mean([g["first_death"] for g in games])), 0),
            "stagnant": round(float(np.mean([g["stagnant_frac"] for g in games])), 3),
            "a7_avail_rate": round(tot_a7_av / max(tot_steps, 1), 4),
            "a7_sel_rate": round(tot_a7_sel / max(tot_steps, 1), 4),
            "a7_c_given_a": round(tot_a7_sel / tot_a7_av, 4) if tot_a7_av else 0.0,
            "a7_mean_run": round(float(np.mean(all_runs)), 2) if all_runs else 0.0,
            "a5_sel_rate": round(sum(g["a5_sel"] for g in games) / max(tot_steps, 1), 4),
            "a6_sel_rate": round(sum(g["a6_sel"] for g in games) / max(tot_steps, 1), 4),
            "steps_mean": round(tot_steps / n_games, 0),
        }
    return out


def cmd_sweep(args):
    t0 = time.time()
    src = load_model(SRC_2CAP_RUN)
    log(f"Collecting BC/calibration dataset on fresh seed {args.bc_seed} ({args.bc_games} games)...")
    data = collect_bc_dataset(src, seed=args.bc_seed, n_games=args.bc_games, max_steps=4000)
    log(f"Collected {len(data['X'])} mask[7]==True states (teacher positive rate={data['y_teacher'].mean():.3f}) in {time.time() - t0:.1f}s")

    cfg = make_8act_cfg(max_steps=args.max_steps)
    dim = data["X"].shape[1]
    z_w = np.zeros(dim, dtype=np.float32)

    candidates = [
        ("baseline_2cap", "reference", z_w, -0.5603, False, True),
        ("auto_invoke_ref", "reference", z_w, -0.5603, True, False),
        ("bias_c2.5", "constant_bias", z_w, 2.5, False, False),
        ("bias_c3.5", "constant_bias", z_w, 3.5, False, False),
        ("bias_c4.5", "constant_bias", z_w, 4.5, False, False),
        ("bias_c5.5", "constant_bias", z_w, 5.5, False, False),
        ("bias_c6.5", "constant_bias", z_w, 6.5, False, False),
    ]

    w_p80, b_p80 = fit_row7_calibrated(data, target_prob=0.80, l2=10.0)
    w_p90, b_p90 = fit_row7_calibrated(data, target_prob=0.90, l2=10.0)
    w_tch, b_tch = fit_row7_teacher_bc(data, l2=1e-2, steps=600, lr=5e-2, pos_weight=1.5)
    candidates.extend([
        ("bc_row7_p80", "frozen_trunk_bc", w_p80, b_p80, False, False),
        ("bc_row7_p90", "frozen_trunk_bc", w_p90, b_p90, False, False),
        ("bc_row7_teacher", "frozen_trunk_bc", w_tch, b_tch, False, False),
    ])

    results = {}
    for name, kind, w7, b7, auto, dis7 in candidates:
        tc = time.time()
        m8 = build_8act_model(src, w7, b7)
        eq = verify_masked_equivalence(src, m8, data)
        gh = gradient_health_stats(data, w7, b7) if not (auto or dis7) else None
        ev = eval_candidate_games(m8, cfg, seed=args.eval_seed, n_games=args.games, auto_invoke=auto, disable_a7=dis7)
        results[name] = {
            "kind": kind,
            "masked_equiv": eq,
            "gradient_health": gh,
            "eval": ev,
            "wall_s": round(time.time() - tc, 1),
        }
        d, s = ev["det"], ev["sto"]
        sat = f"sat99={gh['pct_saturated_gt99']:.2f} p1mp={gh['mean_grad_p1mp']:.3f}" if gh else "reference"
        log(f"{name:17s} | DET lvl={d['mean_levels']:4.2f} (L4={d['L4']:.2f}) fd={d['first_death']:4.0f} c|a={d['a7_c_given_a']:.2f} run={d['a7_mean_run']:4.1f} | "
            f"STO lvl={s['mean_levels']:4.2f} (L4={s['L4']:.2f}) fd={s['first_death']:4.0f} c|a={s['a7_c_given_a']:.2f} | {sat} ({time.time() - tc:.0f}s)")

    out = {
        "source_run": SRC_2CAP_RUN,
        "manifest": MANIFEST_3CAP,
        "bc_seed": args.bc_seed,
        "eval_seed": args.eval_seed,
        "games_per_mode": args.games,
        "max_steps": args.max_steps,
        "bc_states": int(len(data["X"])),
        "teacher_pos_rate": round(float(data["y_teacher"].mean()), 4),
        "wall_seconds": round(time.time() - t0, 1),
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    log(f"Saved sweep to {args.out} in {time.time() - t0:.1f}s")


def export_init_model(method, out_dir, bias=None, target_prob=None, bc_seed=9960, bc_games=6,
                      source_run=None, manifest_path=None):
    """Export a verified 8-action warm-start model.zip + warmstart.json for PPO fine-tuning."""
    src_run = source_run or SRC_2CAP_RUN
    man_path = manifest_path or MANIFEST_3CAP
    src = load_model(src_run)
    manifest = load_manifest(man_path)
    assert manifest["action_space_size"] == 8
    data = collect_bc_dataset(src, seed=bc_seed, n_games=bc_games, max_steps=4000, manifest=man_path)
    dim = data["X"].shape[1]

    if method == "constant_bias":
        assert bias is not None, "--bias is required for constant_bias"
        w7, b7 = np.zeros(dim, dtype=np.float32), float(bias)
        meta_extra = {"method": "constant_bias", "bias": b7}
    elif method == "bc_row7_calibrated":
        assert target_prob is not None, "--target-prob is required for bc_row7_calibrated"
        w7, b7 = fit_row7_calibrated(data, target_prob=float(target_prob), l2=10.0)
        meta_extra = {"method": "bc_row7_calibrated", "target_prob": float(target_prob), "l2": 10.0, "bc_seed": bc_seed, "bc_states": int(len(data["X"]))}
    elif method == "bc_row7_teacher":
        w7, b7 = fit_row7_teacher_bc(data, l2=1e-2, steps=600, lr=5e-2, pos_weight=1.5)
        meta_extra = {"method": "bc_row7_teacher", "bc_seed": bc_seed, "bc_states": int(len(data["X"])), "teacher_pos_rate": round(float(data["y_teacher"].mean()), 4)}
    else:
        raise ValueError(f"unknown method {method!r}")

    m8 = build_8act_model(src, w7, b7)
    eq = verify_masked_equivalence(src, m8, data)
    gh = gradient_health_stats(data, w7, b7)
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.zip")
    m8.save(model_path)
    h = hashlib.sha256()
    with open(model_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out_sha = h.hexdigest()
    from skillforge import lineage as lineage_mod
    src_model_file = os.path.join(src_run, "model.zip")
    lin = lineage_mod.for_warmstart(
        src_run, None, out_dir=out_dir, model_sha256=out_sha,
        from_actions=7, to_actions=8, method=method,
        bias=float(bias) if bias is not None else None,
        target_prob=float(target_prob) if target_prob is not None else None,
        bc_samples=int(len(data["X"])) if method != "constant_bias" else None,
        bc_seed=bc_seed if method != "constant_bias" else None,
        target_manifest=man_path,
    )
    rec = {
        "source_run": src_run,
        "source_checkpoint": None,
        "source_model_file": lineage_mod._rel(src_model_file) if os.path.isfile(src_model_file) else None,
        "source_model_sha256": lineage_mod._sha256(src_model_file) if os.path.isfile(src_model_file) else None,
        "source_action_space": "Discrete(7)",
        "new_action_space": "Discrete(8)",
        "manifest": man_path,
        "manifest_hash": manifest["manifest_hash"],
        "action_space_size": 8,
        "model_sha256": out_sha,
        "lineage": lin,
        "masked_equivalence": eq,
        "gradient_health": gh,
        **meta_extra,
    }
    with open(os.path.join(out_dir, "warmstart.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser(description="Pre-training selection-bias & frozen-trunk row-7 BC sweep for Capability 3.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sw = sub.add_parser("sweep")
    sw.add_argument("--out", default="runs/cap3_init_sweep/s9961.json")
    sw.add_argument("--bc-seed", type=int, default=9960)
    sw.add_argument("--bc-games", type=int, default=6)
    sw.add_argument("--eval-seed", type=int, default=9961)
    sw.add_argument("--games", type=int, default=4)
    sw.add_argument("--max-steps", type=int, default=6000)
    sw.set_defaults(func=cmd_sweep)

    ex = sub.add_parser("export")
    ex.add_argument("--method", choices=("constant_bias", "bc_row7_calibrated", "bc_row7_teacher"), required=True)
    ex.add_argument("--bias", type=float, default=None)
    ex.add_argument("--target-prob", type=float, default=None)
    ex.add_argument("--bc-seed", type=int, default=9960)
    ex.add_argument("--bc-games", type=int, default=6)
    ex.add_argument("--source-run", default=SRC_2CAP_RUN)
    ex.add_argument("--manifest", default=MANIFEST_3CAP)
    ex.add_argument("--out", required=True)
    ex.set_defaults(func=lambda a: export_init_model(
        a.method, a.out, bias=a.bias, target_prob=a.target_prob, bc_seed=a.bc_seed,
        bc_games=a.bc_games, source_run=a.source_run, manifest_path=a.manifest,
    ))

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
