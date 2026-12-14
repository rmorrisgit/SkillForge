"""Pretrained HYBRID PPO warm start: widen a trained policy (primitive Discrete(5) OR an existing hybrid Discrete(5 + M)) to Discrete(5 + N) (N > M)
without changing what it already does.

    python -m diagnostics.hybrid_warmstart RUN_DIR OUT_DIR --capabilities N [--checkpoint STEPS] [--manifest MANIFEST] [--init-prob 0.02 | --bias -3.0]

Why. `train.init_model` warm-starts policy and value weights by `load_state_dict`, so a hybrid run with action space 5 + N cannot load a narrower
policy (primitive Discrete(5), or an earlier hybrid Discrete(5 + M) with M < N): the action head has the wrong width. This script writes a model.zip
whose policy is the source policy with ONE change: the action head gets (N - M) extra rows appended after the existing 5 + M rows.
    existing rows (5 + M)  copied exactly (weights and bias) — preserving primitives AND any capabilities already trained — as are the feature
                           extractor, the actor MLP and the whole value network
    new rows (N - M)       weights 0, bias c: each new capability logit is a constant, independent of the state, until PPO learns otherwise
Consequences, all checked below on states the source policy actually visits:
    * whenever the newly added capabilities are masked out, the new policy's distribution over all 5 + M existing actions is IDENTICAL to the source
      (max abs difference reported)
    * when new capabilities are available each is selected with a small initial probability (--init-prob p: c is calibrated against the source's legal
      existing actions so that, on the sample, the mean probability of one newly available capability is p; or give --bias c directly). PPO can raise it
      by gradient where the capability helps, and nothing forces a selection.
    * the value network is untouched, so the critic starts consistent with the actor.
When --manifest is given, the script also checks that the target manifest has action_space_size == 5 + N and (for a hybrid source) that its first M
skills match the source run's recorded (skill_id, version, sha256) in exact action order.
Use: `--set train.init_model=OUT_DIR/model.zip` with the target hybrid manifest. The observation space must equal the source's (no hybrid.skill_obs /
features.timers unless the source used them with identical shape): checked against the source model's own observation space and reported.
No training happens here; only forward passes on sampled states."""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sample_states(model, cfg, n_steps, seed=7):
    """(obs array, mask array) from `model` playing its own games under `cfg` (primitive or hybrid)."""
    from skillforge.envs import make_env
    from skillforge.config import mask_mode
    env = make_env(cfg, noop_max=30)
    mode = mask_mode(cfg)
    src_n = int(model.action_space.n)
    obs_l, mask_l = [], []
    try:
        obs, _ = env.reset(seed=seed)
        for t in range(n_steps):
            mask = np.asarray(env.action_masks() if mode != "none" else np.ones(src_n, bool), bool)
            if len(mask) != src_n:
                raise SystemExit(f"environment mask length {len(mask)} does not match source model action space {src_n}")
            if t % 3 == 0:
                obs_l.append({k: np.array(v, np.float32) for k, v in obs.items()} if isinstance(obs, dict) else np.asarray(obs, np.float32))
                mask_l.append(mask)
            act = int(model.predict(obs, deterministic=True, **({} if mode == "none" else {"action_masks": mask}))[0])
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                obs, _ = env.reset()
    finally:
        env.close()
    batch = {k: np.stack([o[k] for o in obs_l]) for k in obs_l[0]} if isinstance(obs_l[0], dict) else np.stack(obs_l)
    return batch, np.stack(mask_l)


def to_tensor(model, obs):
    return model.policy.obs_to_tensor(obs)[0]


def n_states(obs):
    return len(next(iter(obs.values()))) if isinstance(obs, dict) else len(obs)


def probs(model, obs, masks, n_actions):
    import torch
    with torch.no_grad():
        o = to_tensor(model, obs)
        dist = model.policy.get_distribution(o, action_masks=masks)
        return dist.distribution.probs.cpu().numpy()


def _verify_manifest_alignment(target_manifest, src_n, target_n, src_hybrid):
    if target_manifest["action_space_size"] != target_n:
        raise SystemExit(f"target manifest has action_space_size={target_manifest['action_space_size']}, expected {target_n} (--capabilities {target_n - 5})")
    existing = src_n - 5
    if existing <= 0:
        return
    src_skills = (src_hybrid or {}).get("skills") or []
    if len(src_skills) != existing:
        raise SystemExit(f"source run meta.json records {len(src_skills)} hybrid skill(s), expected {existing} for Discrete({src_n})")
    tgt_skills = target_manifest["skills"]
    for i in range(existing):
        s, t = src_skills[i], tgt_skills[i]
        if (s.get("skill_id"), s.get("version"), s.get("sha256")) != (t.get("skill_id"), t.get("version"), t.get("sha256")):
            raise SystemExit(f"action index {5 + i} mismatch: source has {s.get('skill_id')}@v{s.get('version')} ({str(s.get('sha256'))[:12]}), "
                             f"target manifest has {t.get('skill_id')}@v{t.get('version')} ({str(t.get('sha256'))[:12]})")


def main(a):
    import torch
    import gymnasium as gym
    from gymnasium import spaces
    from skillforge.evaluate import load_model, run_config, verify_run_manifest
    from skillforge.skills.library import load_manifest
    cfg = run_config(a.run)
    if (cfg.get("hybrid") or {}).get("manifest"):
        verify_run_manifest(a.run, cfg)
    src = load_model(a.run, a.checkpoint)
    cls = type(src)
    src_n = int(src.action_space.n)
    n = int(a.capabilities)
    target_n = 5 + n
    if src_n < 5:
        raise SystemExit(f"source action space is Discrete({src_n}); expected at least 5 primitive actions")
    if target_n <= src_n:
        raise SystemExit(f"target action space Discrete({target_n}) (--capabilities {n}) must be wider than source Discrete({src_n})")
    added = target_n - src_n

    src_meta_path = os.path.join(a.run, "meta.json")
    if os.path.exists(src_meta_path):
        with open(src_meta_path, encoding="utf-8") as f:
            src_meta = json.load(f)
    else:
        src_meta = {}
    src_hybrid = src_meta.get("hybrid") if isinstance(src_meta, dict) else None
    target_manifest = None
    if getattr(a, "manifest", None):
        target_manifest = load_manifest(a.manifest)
        _verify_manifest_alignment(target_manifest, src_n, target_n, src_hybrid)

    class _Spaces(gym.Env):
        observation_space = src.observation_space
        action_space = spaces.Discrete(target_n)

        def reset(self, *, seed=None, options=None):
            return self.observation_space.sample(), {}

        def step(self, a):
            return self.observation_space.sample(), 0.0, True, False, {}

    new = cls(src.policy_class, _Spaces(), policy_kwargs=src.policy_kwargs, device="cpu")
    sd_s, sd_n = src.policy.state_dict(), new.policy.state_dict()
    for k, v in sd_s.items():
        if not k.startswith("action_net"):
            if sd_n[k].shape != v.shape:
                raise SystemExit(f"shape mismatch {k}: {tuple(v.shape)} vs {tuple(sd_n[k].shape)}")
            sd_n[k] = v.clone()
    W, b = sd_s["action_net.weight"], sd_s["action_net.bias"]
    Wn, bn = torch.zeros(target_n, W.shape[1]), torch.zeros(target_n)
    Wn[:src_n], bn[:src_n] = W, b

    obs, masks = sample_states(src, cfg, a.sample_steps)
    # calibrate c on the sample: p = e^c / (e^c + S), S = sum of e^(existing logit) over legal existing actions  ->  c = log(p/(1-p)) + mean log S
    with torch.no_grad():
        sd_n["action_net.weight"], sd_n["action_net.bias"] = Wn, bn
        new.policy.load_state_dict(sd_n)
        feats = new.policy.extract_features(to_tensor(new, obs))
        latent = new.policy.mlp_extractor.forward_actor(feats[0] if isinstance(feats, tuple) else feats)
        logits = (latent @ W.T + b).numpy()
    legal = np.where(masks[:, :src_n], logits, -np.inf)
    logS = np.log(np.exp(legal - legal.max(1, keepdims=True)).sum(1)) + legal.max(1)
    if a.bias is None:
        p = float(a.init_prob)
        c = float(np.log(p / (1 - p)) + logS.mean())
    else:
        c = float(a.bias)
    bn[src_n:] = c
    sd_n["action_net.weight"], sd_n["action_net.bias"] = Wn, bn
    new.policy.load_state_dict(sd_n)

    # verification: masking the newly added rows must reproduce the source policy's full src_n-action distribution identically
    m_off = np.concatenate([masks[:, :src_n], np.zeros((len(masks), added), bool)], 1)
    m_on = np.concatenate([masks[:, :src_n], np.ones((len(masks), added), bool)], 1)
    p_src = probs(src, obs, masks[:, :src_n], src_n)
    p_off = probs(new, obs, m_off, target_n)
    p_on = probs(new, obs, m_on, target_n)
    greedy_src, greedy_on = p_src.argmax(1), p_on.argmax(1)
    v_src = src.policy.predict_values(to_tensor(src, obs)).detach().numpy()
    v_new = new.policy.predict_values(to_tensor(new, obs)).detach().numpy()
    existing_shift = float(np.abs(p_on[:, :src_n] / np.maximum(p_on[:, :src_n].sum(1, keepdims=True), 1e-9) - p_src).mean())
    ver = {"states": int(n_states(obs)),
           "primitive_distribution_max_abs_diff_caps_masked": float(np.abs(p_off[:, :5] - p_src[:, :5]).max()),
           "existing_distribution_max_abs_diff_new_caps_masked": float(np.abs(p_off[:, :src_n] - p_src).max()),
           "greedy_action_identical_caps_masked": bool((p_off.argmax(1) == greedy_src).all()),
           "value_max_abs_diff": float(np.abs(v_src - v_new).max()),
           "capability_bias": c, "mean_prob_of_one_available_capability": float(p_on[:, src_n:].mean()),
           "mean_total_capability_prob": float(p_on[:, src_n:].sum(1).mean()),
           "greedy_selects_a_capability_share": float((greedy_on >= src_n).mean()),
           "primitive_distribution_mean_abs_shift_caps_available": existing_shift}
    if src_n > 5:
        ver["existing_capability_max_abs_diff_new_caps_masked"] = float(np.abs(p_off[:, 5:src_n] - p_src[:, 5:src_n]).max())
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.zip")
    new.save(path)
    from skillforge import lineage as lineage_mod
    from skillforge.evaluate import model_path
    src_model_file = model_path(a.run, a.checkpoint)
    out_sha = sha(path)
    lin = lineage_mod.for_warmstart(
        a.run, a.checkpoint, out_dir=a.out, model_sha256=out_sha,
        from_actions=src_n, to_actions=target_n,
        method="bias_init" if a.bias is not None else "init_prob",
        init_prob=None if a.bias is not None else a.init_prob,
        bias=a.bias,
        target_manifest=getattr(a, "manifest", None),
    )
    meta = {"tool": "diagnostics/hybrid_warmstart.py", "source_run": a.run, "source_checkpoint": a.checkpoint,
            "source_model_file": lineage_mod._rel(src_model_file) if os.path.isfile(src_model_file) else None,
            "source_model_sha256": sha(src_model_file) if os.path.isfile(src_model_file) else None,
            "source_action_space": f"Discrete({src_n})", "source_obs_space": str(src.observation_space),
            "new_action_space": f"Discrete({target_n})", "capabilities": n,
            "existing_capabilities": src_n - 5, "added_capabilities": added,
            "init_prob": None if a.bias is not None else a.init_prob,
            **({"bias": float(a.bias)} if a.bias is not None else {}),
            "model_sha256": out_sha,
            **({"source_hybrid": src_hybrid} if src_hybrid else {}),
            **({"target_manifest": a.manifest, "target_manifest_hash": target_manifest["manifest_hash"]} if target_manifest else {}),
            "lineage": lin,
            "verification": ver, "note": "new capability rows: weight 0, bias c; every existing row and other parameter copied from the source"}
    with open(os.path.join(a.out, "warmstart.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(ver, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--capabilities", type=int, required=True, help="total capabilities in the output policy (Discrete(5 + N); must exceed source)")
    ap.add_argument("--checkpoint", type=int, default=None)
    ap.add_argument("--manifest", default=None, help="optional target manifest to verify action_space_size and existing capability order")
    ap.add_argument("--init-prob", type=float, default=0.02)
    ap.add_argument("--bias", type=float, default=None)
    ap.add_argument("--sample-steps", type=int, default=1500)
    main(ap.parse_args())
