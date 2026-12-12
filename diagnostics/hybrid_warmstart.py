"""Pretrained HYBRID PPO warm start: widen a trained primitive-action policy to Discrete(5 + N) without changing what it does.

    python -m diagnostics.hybrid_warmstart RUN_DIR OUT_DIR --capabilities N [--checkpoint STEPS] [--init-prob 0.02 | --bias -3.0]

Why. `train.init_model` warm-starts policy and value weights by `load_state_dict`, so a hybrid run (action space 5 + N, docs/HYBRID_PILOT.md) cannot load a primitive-only
policy (planner-pretrained PPO, BC, BC fine-tuned): the action head has the wrong width (diagnostics/planner_bc.py lists this as not implemented). This script writes a
model.zip whose policy is the source policy with ONE change: the action head gets N extra rows.
    primitive rows (5)   copied exactly (weights and bias), as are the feature extractor, the actor MLP and the whole value network
    capability rows (N)  weights 0, bias c: a capability logit is a constant, independent of the state, until PPO learns otherwise
Consequences, all checked below on states the source policy actually visits:
    * whenever no capability is available (masked) the new policy's distribution over the 5 primitives is IDENTICAL to the source (max abs difference reported)
    * when capabilities are available each is selected with a small initial probability (--init-prob p: c is calibrated so that, on the sample, the mean probability of
      one available capability is p; or give --bias c directly). PPO can raise it by gradient where the capability helps, and nothing forces a selection.
    * the value network is untouched, so the critic starts consistent with the actor.
Use: `--set train.init_model=OUT_DIR/model.zip` with the hybrid manifest. The observation space must equal the source's (no hybrid.skill_obs / features.timers unless the source
used them): checked against the source model's own observation space and reported. The handcrafted planner is not used here or in the resulting agent.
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


def sample_states(run, cfg, n_steps, seed=7):
    """(obs array, mask array) from the source policy playing its own games with the primitive stack."""
    from skillforge.envs import make_env, raw_observation
    from skillforge.masking import action_mask
    from skillforge.evaluate import load_model
    from skillforge.config import mask_mode
    model = load_model(run, None)
    env = make_env(cfg, noop_max=30)
    mode = mask_mode(cfg)
    obs_l, mask_l = [], []
    obs, _ = env.reset(seed=seed)
    for t in range(n_steps):
        raw = raw_observation(env)
        mask = action_mask(raw, mode) if mode != "none" else np.ones(5, bool)
        if t % 3 == 0:
            obs_l.append({k: np.array(v, np.float32) for k, v in obs.items()} if isinstance(obs, dict) else np.asarray(obs, np.float32))
            mask_l.append(np.asarray(mask, bool))
        act = int(model.predict(obs, deterministic=True, **({} if mode == "none" else {"action_masks": mask}))[0])
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            obs, _ = env.reset()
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


def main(a):
    import torch
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3.common.save_util import load_from_zip_file
    from skillforge.evaluate import load_model, run_config
    cfg = run_config(a.run)
    src = load_model(a.run, a.checkpoint)
    cls = type(src)
    n = int(a.capabilities)
    if src.action_space.n != 5:
        raise SystemExit(f"source action space is Discrete({src.action_space.n}); expected a primitive-only policy (5)")

    class _Spaces(gym.Env):
        observation_space = src.observation_space
        action_space = spaces.Discrete(5 + n)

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
    Wn, bn = torch.zeros(5 + n, W.shape[1]), torch.zeros(5 + n)
    Wn[:5], bn[:5] = W, b

    obs, masks = sample_states(a.run, cfg, a.sample_steps)
    # calibrate c on the sample: p = e^c / (e^c + S), S = sum of e^(primitive logit) over the legal primitives  ->  c = log(p/(1-p)) + mean log S
    with torch.no_grad():
        sd_n["action_net.weight"], sd_n["action_net.bias"] = Wn, bn
        new.policy.load_state_dict(sd_n)
        feats = new.policy.extract_features(to_tensor(new, obs))
        latent = new.policy.mlp_extractor.forward_actor(feats[0] if isinstance(feats, tuple) else feats)
        logits = (latent @ W.T + b).numpy()
    legal = np.where(masks[:, :5], logits, -np.inf)
    logS = np.log(np.exp(legal - legal.max(1, keepdims=True)).sum(1)) + legal.max(1)
    if a.bias is None:
        p = float(a.init_prob)
        c = float(np.log(p / (1 - p)) + logS.mean())
    else:
        c = float(a.bias)
    bn[5:] = c
    sd_n["action_net.weight"], sd_n["action_net.bias"] = Wn, bn
    new.policy.load_state_dict(sd_n)

    # verification
    m_off = np.concatenate([masks[:, :5], np.zeros((len(masks), n), bool)], 1)       # (the extended mask is built here; masks has the 5 primitive columns)
    m_on = np.concatenate([masks[:, :5], np.ones((len(masks), n), bool)], 1)
    p_src = probs(src, obs, masks[:, :5], 5)
    p_off = probs(new, obs, m_off, 5 + n)
    p_on = probs(new, obs, m_on, 5 + n)
    greedy_src, greedy_on = p_src.argmax(1), p_on.argmax(1)
    v_src = src.policy.predict_values(to_tensor(src, obs)).detach().numpy()
    v_new = new.policy.predict_values(to_tensor(new, obs)).detach().numpy()
    ver = {"states": int(n_states(obs)),
           "primitive_distribution_max_abs_diff_caps_masked": float(np.abs(p_off[:, :5] - p_src).max()),
           "greedy_action_identical_caps_masked": bool((p_off.argmax(1) == greedy_src).all()),
           "value_max_abs_diff": float(np.abs(v_src - v_new).max()),
           "capability_bias": c, "mean_prob_of_one_available_capability": float(p_on[:, 5:].mean()),
           "mean_total_capability_prob": float(p_on[:, 5:].sum(1).mean()),
           "greedy_selects_a_capability_share": float((greedy_on >= 5).mean()),
           "primitive_distribution_mean_abs_shift_caps_available": float(np.abs(p_on[:, :5] / np.maximum(p_on[:, :5].sum(1, keepdims=True), 1e-9) - p_src).mean())}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.zip")
    new.save(path)
    meta = {"tool": "diagnostics/hybrid_warmstart.py", "source_run": a.run, "source_checkpoint": a.checkpoint, "source_obs_space": str(src.observation_space),
            "new_action_space": f"Discrete({5 + n})", "capabilities": n, "init_prob": None if a.bias is not None else a.init_prob, "model_sha256": sha(path),
            "verification": ver, "note": "capability rows: weight 0, bias c; every other parameter copied from the source"}
    json.dump(meta, open(os.path.join(a.out, "warmstart.json"), "w"), indent=1)
    print(json.dumps(ver, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--capabilities", type=int, required=True)
    ap.add_argument("--checkpoint", type=int, default=None)
    ap.add_argument("--init-prob", type=float, default=0.02)
    ap.add_argument("--bias", type=float, default=None)
    ap.add_argument("--sample-steps", type=int, default=1500)
    main(ap.parse_args())
