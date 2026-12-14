"""Strict-Collision Engine (collision_mode='strict') Experiment — Step 1:
Regenerate a 15,000-sample capability-aware demonstration dataset on `collision_mode="strict"`
and rebuild the prioritized joint 8-action BC, direct calibrated 5->8 expansion, and pure
strict-engine primitive BC baseline models.

Preserves ALL legacy artifacts completely untouched; writes only to `runs/scratch/strict_v2_exp/`
with explicit `collision_mode="strict"` tags and `skillforge-lineage/1` metadata.
"""
import collections
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root (was a hard-coded absolute path)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn.functional as F

from skillforge import config as C
from skillforge import lineage as lineage_mod
from skillforge.envs import make_env, make_vec_env
from skillforge.evaluate import algorithm, load_model
from skillforge.planner import Planner
from skillforge.skills.hybrid_env import find_hybrid
from skillforge.skills.library import load_manifest
from skillforge.train import run_metadata

MANIFEST_3CAP = "runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json"
SRC_BC5_RUN = "runs/planner_bc/bc_d1h64"
SRC_PRIM_DEMOS = "runs/planner_bc/demos_d1h64/demos.npz"
OUT_ROOT = "runs/scratch/strict_v2_exp"
PLANNER_SPEC = {"depth": 1, "horizon": 64, "aggregation": "fixed"}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_strict_3cap_cfg(curriculum=False, seed=1):
    lib_dir = os.path.dirname(os.path.abspath(MANIFEST_3CAP))
    sets = [
        'env.collision_mode="strict"',
        'reward.objective="profile_combined"',
        'mask.mode="stationary"',
        f'hybrid.manifest="{MANIFEST_3CAP}"',
        f'hybrid.library="{lib_dir.replace(os.sep, "/")}"',
        "hybrid.allow_non_production=true",
        "hybrid.allow_experimental=true",
        "features.timers=false",
    ]
    if curriculum:
        sets += [
            "curriculum.enabled=true",
            "curriculum.probability=1.0",
            "curriculum.weight_later=2",
            "curriculum.weight_danger=2",
            f"curriculum.seed={seed}",
        ]
    return C.load_config(None, sets)


def make_strict_5act_cfg(seed=1):
    return C.load_config(None, [
        'env.collision_mode="strict"',
        'reward.objective="profile_combined"',
        'mask.mode="stationary"',
        "features.timers=false",
        f"train.seed={seed}",
    ])


def actor_latent_and_logits5(bc5_model, obs):
    W = bc5_model.policy.state_dict()["action_net.weight"]
    b = bc5_model.policy.state_dict()["action_net.bias"]
    with torch.no_grad():
        o = bc5_model.policy.obs_to_tensor(obs)[0]
        feats = bc5_model.policy.extract_features(o)
        lat = bc5_model.policy.mlp_extractor.forward_actor(feats[0] if isinstance(feats, tuple) else feats)
        logits = lat @ W.T + b
        return lat.cpu().numpy()[0].astype(np.float32), logits.cpu().numpy()[0].astype(np.float32)


def collect_strict_hybrid_dataset(pairs=15000, segment=1000, explore=0.10, fresh_share=0.40, seed=9980):
    data_dir = os.path.join(OUT_ROOT, "hybrid_demos_strict_15k")
    npz_path = os.path.join(data_dir, "demos.npz")
    meta_path = os.path.join(data_dir, "meta.json")
    if os.path.isfile(npz_path) and os.path.isfile(meta_path):
        log(f"Reusing existing strict dataset at {data_dir}")
        return data_dir, json.load(open(meta_path, encoding="utf-8"))

    log(f"Collecting {pairs} strict-engine 8-action hybrid demos (collision_mode='strict', seed={seed})...")
    t0 = time.time()
    bc5 = load_model(SRC_BC5_RUN)
    cfg_fresh = make_strict_3cap_cfg(curriculum=False, seed=seed)
    cfg_cur = make_strict_3cap_cfg(curriculum=True, seed=seed)
    envs = {
        "fresh": make_env(cfg_fresh, noop_max=30),
        "curriculum": make_env(cfg_cur, curriculum=True),
    }
    # Assert strict engine everywhere
    for k, e in envs.items():
        assert e.unwrapped.collision_mode == "strict", f"{k} env not strict!"

    rng = np.random.default_rng(seed)
    keys = list(envs["fresh"].observation_space.spaces)
    buf = {k: [] for k in keys}

    prim_planner_l, bc5_greedy_l, label_priority_l = [], [], []
    cap_prims_l, mask8_l, rew_l, traj_l, val_l, start_l = [], [], [], [], [], []
    lat5_l, logits5_l, logS5_l, maxL5_l = [], [], [], []

    overlap_counts = collections.Counter()
    agree_counts = collections.Counter()
    agree_denoms = collections.Counter()
    stats = {"decisions": 0, "lives_lost": 0, "levels": 0, "explored": 0, "planner_sim_steps": 0}

    tid = 0
    try:
        while len(mask8_l) < pairs:
            kind = "fresh" if rng.random() < fresh_share else "curriculum"
            use_hybrid_rollout = (tid % 2 == 0)
            env = envs[kind]
            h = find_hybrid(env)
            obs, info = env.reset(seed=int(rng.integers(1 << 30)))
            assert h.simulator is None or h.simulator.collision_mode == "strict"
            stage = info.get("curriculum_start", "fresh")
            planner = Planner(env.unwrapped, PLANNER_SPEC)

            for _ in range(segment):
                m8 = np.asarray(h.action_masks(), bool)
                m5 = m8[:5]
                res = h._resolution
                c_prims = [int(res.results[i].action) if m8[5 + i] else -1 for i in range(3)]

                p_act = int(planner.decide())
                if not m5[p_act]:
                    p_act = int(np.flatnonzero(m5)[0])

                lat5, logits5 = actor_latent_and_logits5(bc5, obs)
                leg5 = np.where(m5, logits5, -np.inf)
                mx5 = float(leg5.max())
                ls5 = float(np.log(np.exp(leg5 - mx5).sum()) + mx5)
                bc5_act = int(np.argmax(leg5))

                combo = "".join(str(5 + i) for i in range(3) if m8[5 + i]) or "none"
                overlap_counts[combo] += 1
                for i in range(3):
                    if m8[5 + i]:
                        agree_denoms[f"c{5+i}_vs_planner"] += 1
                        agree_counts[f"c{5+i}_vs_planner"] += int(c_prims[i] == p_act)
                        agree_denoms[f"c{5+i}_vs_bc5"] += 1
                        agree_counts[f"c{5+i}_vs_bc5"] += int(c_prims[i] == bc5_act)
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    if m8[5 + i] and m8[5 + j]:
                        agree_denoms[f"c{5+i}_vs_c{5+j}"] += 1
                        agree_counts[f"c{5+i}_vs_c{5+j}"] += int(c_prims[i] == c_prims[j])

                # Hierarchical priority teacher: 7 (pred_002) > 5 (exp_001) > 6 (pred_001) > strict planner
                if m8[7]:
                    lbl_prio = 7
                elif m8[5]:
                    lbl_prio = 5
                elif m8[6]:
                    lbl_prio = 6
                else:
                    lbl_prio = p_act

                do = lbl_prio if use_hybrid_rollout else p_act
                if rng.random() < explore:
                    do = int(rng.choice(np.flatnonzero(m8)))
                    planner.left = 0
                    stats["explored"] += 1
                elif do >= 5 and c_prims[do - 5] != p_act:
                    planner.left = 0

                for k in keys:
                    buf[k].append(np.asarray(obs[k]))
                mask8_l.append(m8)
                prim_planner_l.append(p_act)
                bc5_greedy_l.append(bc5_act)
                label_priority_l.append(lbl_prio)
                cap_prims_l.append(c_prims)
                traj_l.append(tid)
                val_l.append(tid % 8 == 7)
                start_l.append(stage)
                lat5_l.append(lat5)
                logits5_l.append(logits5)
                logS5_l.append(ls5)
                maxL5_l.append(mx5)

                obs, r, term, trunc, info = env.step(do)
                rew_l.append(float(r))
                stats["decisions"] += 1
                stats["lives_lost"] += int(info["reward_terms"]["life_loss"])
                stats["levels"] += int(info["reward_terms"]["level_clear"])
                if term or trunc or len(mask8_l) >= pairs:
                    break

            stats["planner_sim_steps"] += planner.stats["sim_steps"]
            planner.close()
            tid += 1
            if tid % 5 == 0 or len(mask8_l) >= pairs:
                log(f"  collected {len(mask8_l)}/{pairs} pairs ({tid} trajs, lives_lost={stats['lives_lost']}, levels={stats['levels']}) in {time.time() - t0:.1f}s")
    finally:
        for e in envs.values():
            e.close()

    os.makedirs(data_dir, exist_ok=True)
    np.savez_compressed(
        npz_path,
        **{f"obs_{k}": np.stack(v) for k, v in buf.items()},
        mask8=np.stack(mask8_l),
        prim_planner=np.array(prim_planner_l, np.int64),
        bc5_greedy=np.array(bc5_greedy_l, np.int64),
        label_priority=np.array(label_priority_l, np.int64),
        cap_prims=np.array(cap_prims_l, np.int8),
        reward=np.array(rew_l, np.float32),
        trajectory=np.array(traj_l, np.int32),
        validation=np.array(val_l, bool),
        start=np.array(start_l),
        lat5=np.stack(lat5_l),
        logits5=np.stack(logits5_l),
        logS5=np.array(logS5_l, np.float32),
        maxL5=np.array(maxL5_l, np.float32),
    )

    n = len(mask8_l)
    m8_arr = np.stack(mask8_l)
    meta = {
        "collision_mode": "strict",
        "pairs": n,
        "trajectories": tid,
        "validation_pairs": int(np.sum(val_l)),
        "seed": seed,
        "segment": segment,
        "explore": explore,
        "fresh_share": fresh_share,
        "wall_seconds": round(time.time() - t0, 1),
        "manifest": MANIFEST_3CAP,
        "manifest_hash": load_manifest(MANIFEST_3CAP)["manifest_hash"],
        "objective": "profile_combined",
        "planner": PLANNER_SPEC,
        "planner_sim_steps_per_decision": round(stats["planner_sim_steps"] / max(stats["decisions"], 1), 1),
        "lives_lost": stats["lives_lost"],
        "levels_cleared": stats["levels"],
        "starts": {s: int(np.sum(np.array(start_l) == s)) for s in sorted(set(start_l))},
        "capability_avail_rates": {str(5 + i): round(float(m8_arr[:, 5 + i].mean()), 4) for i in range(3)},
        "overlap_histogram": {k: {"count": v, "share": round(v / n, 4)} for k, v in sorted(overlap_counts.items())},
        "pairwise_agreement": {k: round(agree_counts[k] / max(agree_denoms[k], 1), 4) for k in sorted(agree_denoms)},
        "label_priority_hist": np.bincount(np.array(label_priority_l), minlength=8).tolist(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log(f"Saved strict hybrid demos to {data_dir} ({meta['wall_seconds']}s)")
    return data_dir, meta


def compute_returns(rew, traj, val, gamma=0.99):
    ret = np.zeros(len(rew), np.float32)
    run = 0.0
    for i in range(len(rew) - 1, -1, -1):
        run = rew[i] + (gamma * run if i + 1 < len(rew) and traj[i + 1] == traj[i] else 0.0)
        ret[i] = run
    scale = float(ret[~val].std() or 1.0)
    return (ret / scale).astype(np.float32), scale


def masked_label_smooth_ce(logits, targets, mask, eps=0.0):
    masked_logits = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if eps <= 0.0:
        return nll.mean()
    legal_f = mask.float()
    legal_cnt = legal_f.sum(dim=-1).clamp_min(1.0)
    uni_nll = -(log_probs * legal_f).sum(dim=-1) / legal_cnt
    return ((1.0 - eps) * nll + eps * uni_nll).mean()


def gradient_health_8act(model, obs_dict, mask8):
    pol = model.policy
    pol.eval()
    probs_l = []
    bs = 1024
    n = len(mask8)
    with torch.no_grad():
        for i in range(0, n, bs):
            o = {k: torch.as_tensor(v[i:i + bs]).float() for k, v in obs_dict.items()}
            m = torch.as_tensor(mask8[i:i + bs], dtype=torch.bool)
            p = pol.get_distribution(o, action_masks=m).distribution.probs.cpu().numpy()
            probs_l.append(p)
    P = np.concatenate(probs_l, axis=0)
    out = {}
    for ci in (5, 6, 7):
        avail = mask8[:, ci]
        if not avail.any():
            out[str(ci)] = {"avail_n": 0}
            continue
        pc = P[avail, ci]
        det_win = (P[avail].argmax(axis=1) == ci).mean()
        out[str(ci)] = {
            "avail_n": int(avail.sum()),
            "det_win_rate": round(float(det_win), 4),
            "p_mean": round(float(pc.mean()), 4),
            "p_p10": round(float(np.percentile(pc, 10)), 4),
            "p_p50": round(float(np.percentile(pc, 50)), 4),
            "p_p90": round(float(np.percentile(pc, 90)), 4),
            "pct_gt99": round(float(np.mean(pc > 0.99)), 4),
            "mean_p1mp": round(float(np.mean(pc * (1.0 - pc))), 4),
        }
    return out


def train_strict_prim_bc(name, d, dmeta, epochs=12, batch=512, lr=1e-3, seed=1):
    """Train a pure 5-action primitive BC baseline on the 15k strict-engine planner labels."""
    out_dir = os.path.join(OUT_ROOT, name)
    log(f"Training Strict Primitive 5-act BC [{name}]...")
    t0 = time.time()
    torch.manual_seed(seed)
    cfg = make_strict_5act_cfg(seed=seed)
    venv = make_vec_env(cfg, 1)
    model = algorithm(cfg)(
        "MultiInputPolicy", venv, seed=seed, device="cpu", verbose=0,
        policy_kwargs=dict(net_arch=cfg["policy"]["net_arch"]), **cfg["ppo"]
    )
    venv.close()
    pol = model.policy

    keys = [k[4:] for k in d.files if k.startswith("obs_")]
    obs_t = {k: torch.as_tensor(d[f"obs_{k}"]).float() for k in keys}
    y5 = torch.as_tensor(d["prim_planner"], dtype=torch.long)
    m5 = torch.as_tensor(d["mask8"][:, :5], dtype=torch.bool)
    val = d["validation"].copy()
    if not val.any():
        val = d["trajectory"] == d["trajectory"].max()
    ret_np, scale = compute_returns(d["reward"], d["trajectory"], val, cfg["ppo"]["gamma"])
    v_tgt = torch.as_tensor(ret_np)
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)

    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best, hist = None, []

    for ep in range(epochs):
        pol.train()
        for b in np.array_split(rng.permutation(tr_idx), max(len(tr_idx) // batch, 1)):
            o_b = {k: v[b] for k, v in obs_t.items()}
            feats = pol.extract_features(o_b)
            lat_pi, lat_vf = pol.mlp_extractor(feats)
            logits = pol.action_net(lat_pi)
            vals = pol.value_net(lat_vf).flatten()
            loss = masked_label_smooth_ce(logits, y5[b], m5[b], eps=0.0) + 0.5 * F.mse_loss(vals, v_tgt[b])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        pol.eval()
        with torch.no_grad():
            o_v = {k: v[va_idx] for k, v in obs_t.items()}
            feats = pol.extract_features(o_v)
            lat_pi, lat_vf = pol.mlp_extractor(feats)
            lg_v = pol.action_net(lat_pi)
            vl_v = pol.value_net(lat_vf).flatten()
            nll_v = float(masked_label_smooth_ce(lg_v, y5[va_idx], m5[va_idx], eps=0.0))
            acc5 = float((lg_v.masked_fill(~m5[va_idx], -1e9).argmax(-1) == y5[va_idx]).float().mean())
            vmse = float(F.mse_loss(vl_v, v_tgt[va_idx]))
        hist.append({"epoch": ep + 1, "val_nll5": round(nll_v, 4), "val_acc5": round(acc5, 4), "val_vmse": round(vmse, 4)})
        if best is None or nll_v < best[0]:
            best = (nll_v, {k: v.clone() for k, v in pol.state_dict().items()}, ep + 1)

    pol.load_state_dict(best[1])
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.zip")
    model.save(model_path)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    m_sha = sha256_file(model_path)
    bc_lin = lineage_mod.for_bc_run(
        out_dir, pairs=int(len(y5)), validation_pairs=int(val.sum()),
        epochs=epochs, best_epoch=best[2],
        teacher="strict_planner(depth=1, horizon=64)",
        planner_sim_steps_per_decision=dmeta.get("planner_sim_steps_per_decision"),
        model_sha256=m_sha,
    )
    bc_lin["stages"][-1]["collision_mode"] = "strict"
    meta = dict(
        run_metadata(cfg),
        experiment_type="planner_behaviour_cloning",
        lineage=bc_lin,
        behaviour_cloning={
            "collision_mode": "strict",
            "total_pairs": int(len(y5)),
            "epochs": epochs, "best_epoch": best[2], "best_val": hist[best[2] - 1],
            "wall_seconds": round(time.time() - t0, 1),
            "data_meta": {
                "pairs": int(len(y5)), "validation_pairs": int(val.sum()),
                "teacher": "strict_planner(depth=1, horizon=64)",
                "sim_steps_per_decision": dmeta.get("planner_sim_steps_per_decision"),
            },
        },
    )
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log(f"  [{name}] done in {meta['behaviour_cloning']['wall_seconds']}s | best_ep={best[2]} val_acc5={hist[best[2]-1]['val_acc5']}")
    return model, {
        "name": name, "approach": "Strict_Prim5_BC", "dir": out_dir,
        "collision_mode": "strict", "total_bc_samples": int(len(y5)),
        "wall_seconds": meta["behaviour_cloning"]["wall_seconds"],
        "best_val": hist[best[2] - 1], "inherited_ppo_steps": 0,
    }


def train_strict_approach2(name, d, dmeta, epochs=12, batch=512, lr=1e-3,
                           aux_prim_coef=0.5, label_smooth=0.08, mix_prim75k=False, seed=1):
    if mix_prim75k and not os.path.isfile(SRC_PRIM_DEMOS):
        # was a silent fallback (the variant then trained on the 15k hybrid pairs only, under its mixed name)
        raise FileNotFoundError(f"{name}: mix_prim75k=True needs the legacy 75k primitive demos at {SRC_PRIM_DEMOS} "
                                "(python -m diagnostics.planner_bc collect --pairs 75000 --seed 1 --out runs/planner_bc/demos_d1h64)")
    out_dir = os.path.join(OUT_ROOT, name)
    log(f"Training Strict Approach 2 [{name}] (aux_prim={aux_prim_coef}, smooth={label_smooth}, mix75k={mix_prim75k})...")
    t0 = time.time()
    torch.manual_seed(seed)
    cfg = make_strict_3cap_cfg(curriculum=False, seed=seed)
    venv = make_vec_env(cfg, 1)
    model = algorithm(cfg)(
        "MultiInputPolicy", venv, seed=seed, device="cpu", verbose=0,
        policy_kwargs=dict(net_arch=cfg["policy"]["net_arch"]), **cfg["ppo"]
    )
    venv.close()
    pol = model.policy

    n_total = len(d["mask8"])
    keys = [k[4:] for k in d.files if k.startswith("obs_")]
    obs_np = {k: d[f"obs_{k}"] for k in keys}
    obs_t = {k: torch.as_tensor(obs_np[k]).float() for k in keys}
    y_cap = torch.as_tensor(d["label_priority"], dtype=torch.long)
    y_prim = torch.as_tensor(d["prim_planner"], dtype=torch.long)
    m8 = torch.as_tensor(d["mask8"], dtype=torch.bool)
    m5 = m8[:, :5]
    val = d["validation"].copy()
    if not val.any():
        val = d["trajectory"] == d["trajectory"].max()
    ret_np, scale = compute_returns(d["reward"], d["trajectory"], val, cfg["ppo"]["gamma"])
    v_tgt = torch.as_tensor(ret_np)
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)

    prim75 = None
    prim75_pairs = 0
    if mix_prim75k:
        pd = np.load(SRC_PRIM_DEMOS)
        p_obs = {k: torch.as_tensor(pd[f"obs_{k}"]).float() for k in keys}
        p_act = torch.as_tensor(pd["action"], dtype=torch.long)
        p_m5 = torch.as_tensor(pd["mask"], dtype=torch.bool)
        p_val = pd["validation"].copy()
        p_ret, _ = compute_returns(pd["reward"], pd["trajectory"], p_val, cfg["ppo"]["gamma"])
        p_tr = np.flatnonzero(~p_val)
        prim75 = (p_obs, p_act, p_m5, torch.as_tensor(p_ret), p_tr)
        prim75_pairs = int(len(p_act))

    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best, hist = None, []

    def fwd_lv(o_b):
        feats = pol.extract_features(o_b)
        lat_pi, lat_vf = pol.mlp_extractor(feats)
        return pol.action_net(lat_pi), pol.value_net(lat_vf).flatten()

    for ep in range(epochs):
        pol.train()
        perm = rng.permutation(tr_idx)
        n_batches = max(len(tr_idx) // batch, 1)
        batches = np.array_split(perm, n_batches)
        if prim75 is not None:
            p_batches = np.array_split(rng.permutation(prim75[4]), n_batches)
        for bi, b in enumerate(batches):
            o_b = {k: v[b] for k, v in obs_t.items()}
            logits, vals = fwd_lv(o_b)
            loss = masked_label_smooth_ce(logits, y_cap[b], m8[b], eps=label_smooth) + 0.5 * F.mse_loss(vals, v_tgt[b])
            if aux_prim_coef > 0.0:
                loss = loss + aux_prim_coef * masked_label_smooth_ce(logits[:, :5], y_prim[b], m5[b], eps=0.0)
            if prim75 is not None:
                pb = p_batches[bi][:batch]
                po_b = {k: v[pb] for k, v in prim75[0].items()}
                p_lg, p_vl = fwd_lv(po_b)
                loss = loss + 0.75 * (masked_label_smooth_ce(p_lg[:, :5], prim75[1][pb], prim75[2][pb], eps=0.0) + 0.5 * F.mse_loss(p_vl, prim75[3][pb]))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()

        pol.eval()
        with torch.no_grad():
            o_v = {k: v[va_idx] for k, v in obs_t.items()}
            lg_v, vl_v = fwd_lv(o_v)
            nll_v = float(masked_label_smooth_ce(lg_v, y_cap[va_idx], m8[va_idx], eps=0.0))
            nll_p = float(masked_label_smooth_ce(lg_v[:, :5], y_prim[va_idx], m5[va_idx], eps=0.0))
            acc8 = float((lg_v.masked_fill(~m8[va_idx], -1e9).argmax(-1) == y_cap[va_idx]).float().mean())
            acc5 = float((lg_v[:, :5].masked_fill(~m5[va_idx], -1e9).argmax(-1) == y_prim[va_idx]).float().mean())
            vmse = float(F.mse_loss(vl_v, v_tgt[va_idx]))
        hist.append({"epoch": ep + 1, "val_nll8": round(nll_v, 4), "val_acc8": round(acc8, 4),
                     "val_nll5": round(nll_p, 4), "val_acc5": round(acc5, 4), "val_vmse": round(vmse, 4)})
        if best is None or nll_v < best[0]:
            best = (nll_v, {k: v.clone() for k, v in pol.state_dict().items()}, ep + 1)

    pol.load_state_dict(best[1])
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.zip")
    model.save(model_path)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    m_sha = sha256_file(model_path)
    manifest = load_manifest(MANIFEST_3CAP)
    caps_list = lineage_mod._capabilities_from_manifest(MANIFEST_3CAP)
    total_samples = n_total + prim75_pairs
    bc_lin = lineage_mod.for_bc_run(
        out_dir, pairs=total_samples, validation_pairs=int(val.sum()),
        epochs=epochs, best_epoch=best[2],
        teacher=f"strict_joint_hybrid_bc(priority, aux_prim={aux_prim_coef}, smooth={label_smooth}, mix_legacy_prim75k={mix_prim75k})",
        planner_sim_steps_per_decision=dmeta.get("planner_sim_steps_per_decision"),
        model_sha256=m_sha,
    )
    bc_lin["capabilities"] = caps_list
    bc_lin["stages"][-1]["action_space"] = 8
    bc_lin["stages"][-1]["capabilities"] = caps_list
    bc_lin["stages"][-1]["collision_mode"] = "strict"

    ghealth = gradient_health_8act(model, {k: obs_np[k][va_idx] for k in keys}, d["mask8"][va_idx])
    meta = dict(
        run_metadata(cfg),
        experiment_type="planner_behaviour_cloning",
        lineage=bc_lin,
        hybrid={
            "manifest": MANIFEST_3CAP,
            "manifest_hash": manifest["manifest_hash"],
            "action_space_size": 8,
            "predictive": True,
            "skills": caps_list,
        },
        behaviour_cloning={
            "collision_mode": "strict",
            "method": name,
            "hybrid_pairs": n_total,
            "extra_legacy_prim_pairs": prim75_pairs,
            "total_pairs": total_samples,
            "aux_prim_coef": aux_prim_coef,
            "label_smooth": label_smooth,
            "epochs": epochs, "best_epoch": best[2], "best_val": hist[best[2] - 1],
            "gradient_health_val": ghealth,
            "wall_seconds": round(time.time() - t0, 1),
            "data_meta": {
                "pairs": total_samples, "validation_pairs": int(val.sum()),
                "teacher": f"strict_joint_hybrid_bc(priority, aux={aux_prim_coef}, eps={label_smooth})",
                "sim_steps_per_decision": dmeta.get("planner_sim_steps_per_decision"),
            },
        },
    )
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    _, _, reasons = lineage_mod.for_init_model(model_path)
    log(f"  [{name}] done in {meta['behaviour_cloning']['wall_seconds']}s | best_ep={best[2]} "
        f"val_acc8={hist[best[2]-1]['val_acc8']} val_acc5={hist[best[2]-1]['val_acc5']} | lineage_reasons={reasons}")
    return {
        "name": name, "approach": "Strict_A2_joint_bc", "dir": out_dir,
        "collision_mode": "strict", "hybrid_pairs": n_total, "extra_legacy_prim_pairs": prim75_pairs,
        "total_bc_samples": total_samples, "wall_seconds": meta["behaviour_cloning"]["wall_seconds"],
        "best_val": hist[best[2] - 1], "gradient_health": ghealth,
        "lineage_ok": len(reasons) == 0, "inherited_ppo_steps": 0,
    }


def build_5to8_model(bc5_model, W_caps, b_caps):
    class _Spaces(gym.Env):
        observation_space = bc5_model.observation_space
        action_space = spaces.Discrete(8)
        def reset(self, *, seed=None, options=None):
            return self.observation_space.sample(), {}
        def step(self, a):
            return self.observation_space.sample(), 0.0, True, False, {}

    new = type(bc5_model)(bc5_model.policy_class, _Spaces(), policy_kwargs=bc5_model.policy_kwargs, device="cpu")
    sd_s, sd_n = bc5_model.policy.state_dict(), new.policy.state_dict()
    for k, v in sd_s.items():
        if not k.startswith("action_net"):
            sd_n[k] = v.clone()
    W5, b5 = sd_s["action_net.weight"], sd_s["action_net.bias"]
    Wn = torch.zeros(8, W5.shape[1], dtype=W5.dtype)
    bn = torch.zeros(8, dtype=b5.dtype)
    Wn[:5], bn[:5] = W5.clone(), b5.clone()
    Wn[5:8] = torch.as_tensor(W_caps, dtype=W5.dtype)
    bn[5:8] = torch.as_tensor(b_caps, dtype=b5.dtype)
    sd_n["action_net.weight"], sd_n["action_net.bias"] = Wn, bn
    new.policy.load_state_dict(sd_n)
    return new


def fit_ridge_row(X, logS5, target_prob, l2=10.0):
    X64 = X.astype(np.float64)
    margin = float(np.log(target_prob / (1.0 - target_prob)))
    y = logS5.astype(np.float64) + margin
    n, dim = X64.shape
    Xb = np.hstack([X64, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(dim + 1, dtype=np.float64) * float(l2)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return theta[:-1].astype(np.float32), float(theta[-1])


def extract_latents_logS5(bc5_model, d):
    keys = [k[4:] for k in d.files if k.startswith("obs_")]
    m5 = d["mask8"][:, :5]
    W = bc5_model.policy.state_dict()["action_net.weight"]
    b = bc5_model.policy.state_dict()["action_net.bias"]
    n = len(m5)
    lat_l, logS_l = [], []
    bs = 1024
    with torch.no_grad():
        for i in range(0, n, bs):
            o = {k: torch.as_tensor(d[f"obs_{k}"][i:i + bs]).float() for k in keys}
            feats = bc5_model.policy.extract_features(o)
            lat = bc5_model.policy.mlp_extractor.forward_actor(feats[0] if isinstance(feats, tuple) else feats)
            logits = (lat @ W.T + b).cpu().numpy()
            leg = np.where(m5[i:i + bs], logits, -np.inf)
            mx = leg.max(axis=1, keepdims=True)
            ls = np.log(np.exp(leg - mx).sum(axis=1)) + mx[:, 0]
            lat_l.append(lat.cpu().numpy().astype(np.float32))
            logS_l.append(ls.astype(np.float32))
    return np.concatenate(lat_l, axis=0), np.concatenate(logS_l, axis=0)


def save_strict_approach3(name, src_run, bc5_model, new_model, d, method, bc_states, extra_meta, seed=9980):
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.zip")
    new_model.save(model_path)
    cfg = make_strict_3cap_cfg(curriculum=False, seed=1)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    keys = [k[4:] for k in d.files if k.startswith("obs_")]
    val = d["validation"]
    ghealth = gradient_health_8act(new_model, {k: d[f"obs_{k}"][val] for k in keys}, d["mask8"][val])

    # Masked equivalence check
    n_chk = 256
    batch = {k: d[f"obs_{k}"][:n_chk] for k in keys}
    m5 = d["mask8"][:n_chk, :5]
    m8_off = np.concatenate([m5, np.zeros((n_chk, 3), bool)], axis=1)
    with torch.no_grad():
        o5 = bc5_model.policy.obs_to_tensor(batch)[0]
        o8 = new_model.policy.obs_to_tensor(batch)[0]
        p5 = bc5_model.policy.get_distribution(o5, action_masks=m5).distribution.probs.cpu().numpy()
        p8 = new_model.policy.get_distribution(o8, action_masks=m8_off).distribution.probs.cpu().numpy()
    equiv = {
        "max_abs_diff_masked": float(np.max(np.abs(p5 - p8[:, :5]))),
        "greedy_identical_masked": bool(np.array_equal(p5.argmax(1), p8[:, :5].argmax(1))),
    }

    src_model_file = os.path.join(src_run, "model.zip")
    out_sha = sha256_file(model_path)
    manifest = load_manifest(MANIFEST_3CAP)
    lin = lineage_mod.for_warmstart(
        src_run, None, out_dir=out_dir, model_sha256=out_sha,
        from_actions=5, to_actions=8, method=method,
        target_prob=extra_meta.get("target_prob"),
        bc_samples=bc_states, bc_seed=seed, target_manifest=MANIFEST_3CAP,
    )
    lin["stages"][-1]["collision_mode"] = "strict"
    ws_meta = {
        "tool": "strict_v2_collect_and_train.py",
        "collision_mode": "strict",
        "source_run": src_run, "source_checkpoint": None,
        "source_model_file": lineage_mod._rel(src_model_file),
        "source_model_sha256": sha256_file(src_model_file),
        "source_action_space": "Discrete(5)", "new_action_space": "Discrete(8)",
        "capabilities": 3, "existing_capabilities": 0, "added_capabilities": 3,
        "method": method, **extra_meta, "bc_states": int(bc_states), "bc_seed": int(seed),
        "model_sha256": out_sha, "target_manifest": MANIFEST_3CAP, "target_manifest_hash": manifest["manifest_hash"],
        "lineage": lin, "verification": equiv, "gradient_health_val": ghealth,
    }
    with open(os.path.join(out_dir, "warmstart.json"), "w", encoding="utf-8") as f:
        json.dump(ws_meta, f, indent=2)
    _, _, reasons = lineage_mod.for_init_model(model_path)
    return {
        "name": name, "approach": "Strict_A3_direct_5to8", "dir": out_dir,
        "source_run": src_run, "collision_mode": "strict",
        "bc_states_added": int(bc_states), "masked_equiv": equiv, "gradient_health": ghealth,
        "lineage_ok": len(reasons) == 0, "inherited_ppo_steps": lin["inherited_ppo_steps"],
    }


def main():
    t0 = time.time()
    data_dir, dmeta = collect_strict_hybrid_dataset(pairs=15000, segment=1000, explore=0.10, fresh_share=0.40, seed=9980)
    d = np.load(os.path.join(data_dir, "demos.npz"))

    # Pure strict 5-act primitive baseline
    strict_prim_model, prim_res = train_strict_prim_bc("S_prim_bc_strict_15k", d, dmeta, epochs=12, seed=1)

    # Prioritized Approach 2: joint 8-action BC on strict demos
    a2_results = [
        train_strict_approach2("S2_joint_auxprim_15k", d, dmeta, epochs=12, aux_prim_coef=0.5, label_smooth=0.08, seed=1),
        train_strict_approach2("S2_joint_priority_15k", d, dmeta, epochs=12, aux_prim_coef=0.0, label_smooth=0.08, seed=1),
        train_strict_approach2("S2_joint_auxprim_soft_15k", d, dmeta, epochs=12, aux_prim_coef=0.5, label_smooth=0.16, seed=1),
        train_strict_approach2("S2_joint_mixed_prim75k", d, dmeta, epochs=12, aux_prim_coef=0.25, label_smooth=0.08, mix_prim75k=True, seed=1),
    ]

    # Approach 3: Direct calibrated 5->8 expansion (both from legacy bc_d1h64 and from pure strict 15k prim BC!)
    bc5_leg = load_model(SRC_BC5_RUN)
    val = d["validation"]
    tr = ~val
    m8_all = d["mask8"]
    X_leg, logS_leg = d["lat5"], d["logS5"]
    D = X_leg.shape[1]
    tiered = {5: 0.75, 6: 0.60, 7: 0.80}
    a3_results = []

    for label, probs_map, mask_tr, src_run, src_m, X_src, logS_src in (
        ("S3_5to8_cal_tiered", tiered, tr, SRC_BC5_RUN, bc5_leg, X_leg, logS_leg),
        ("S3_5to8_cal_equal", {5: 0.75, 6: 0.75, 7: 0.75}, tr, SRC_BC5_RUN, bc5_leg, X_leg, logS_leg),
        ("S3_5to8_cal_tiered_2k", tiered, tr & (np.arange(len(tr)) < 2000), SRC_BC5_RUN, bc5_leg, X_leg, logS_leg),
    ):
        ts = time.time()
        W_c, b_c = np.zeros((3, D), np.float32), np.zeros(3, np.float32)
        for i, ci in enumerate((5, 6, 7)):
            idx = mask_tr & m8_all[:, ci]
            W_c[i], b_c[i] = fit_ridge_row(X_src[idx], logS_src[idx], probs_map[ci], l2=10.0)
        m_new = build_5to8_model(src_m, W_c, b_c)
        r = save_strict_approach3(label, src_run, src_m, m_new, d, f"strict_{label}", int(mask_tr.sum()),
                                  {"target_probs": probs_map, "target_prob": max(probs_map.values()), "l2": 10.0})
        r["wall_seconds"] = round(time.time() - ts, 2)
        a3_results.append(r)
        log(f"  [{label}] states={int(mask_tr.sum())} wall={r['wall_seconds']}s lineage_ok={r['lineage_ok']}")

    # Pure strict 5->8 expansion from S_prim_bc_strict_15k (100% pure strict-engine provenance!)
    ts = time.time()
    X_sp, logS_sp = extract_latents_logS5(strict_prim_model, d)
    W_sp, b_sp = np.zeros((3, X_sp.shape[1]), np.float32), np.zeros(3, np.float32)
    for i, ci in enumerate((5, 6, 7)):
        idx = tr & m8_all[:, ci]
        W_sp[i], b_sp[i] = fit_ridge_row(X_sp[idx], logS_sp[idx], tiered[ci], l2=10.0)
    m_sp = build_5to8_model(strict_prim_model, W_sp, b_sp)
    r = save_strict_approach3("S3_strictprim_5to8_cal_tiered", os.path.join(OUT_ROOT, "S_prim_bc_strict_15k"),
                              strict_prim_model, m_sp, d, "strict_prim15k_5to8_cal_tiered", int(tr.sum()),
                              {"target_probs": tiered, "target_prob": 0.80, "l2": 10.0})
    r["wall_seconds"] = round(time.time() - ts, 2)
    a3_results.append(r)
    log(f"  [S3_strictprim_5to8_cal_tiered] states={int(tr.sum())} wall={r['wall_seconds']}s lineage_ok={r['lineage_ok']}")

    summary = {
        "collision_mode": "strict",
        "dataset_meta": dmeta,
        "strict_prim_bc": prim_res,
        "approach2": a2_results,
        "approach3": a3_results,
        "total_wall_seconds": round(time.time() - t0, 1),
    }
    out_path = os.path.join(OUT_ROOT, "train_summary_strict.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"All strict-engine BC & 5->8 models built in {summary['total_wall_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
