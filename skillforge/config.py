"""Experiment configs: one TOML file per comparison, shared settings plus small per-arm overrides.

Hashes (all 16 hex chars of SHA-256 over canonical JSON):
    shared_hash    everything except arm settings and per-run metadata (seed, overrides): identical for every
                   arm and seed of a fair comparison. Overridden values (e.g. --timesteps) are still included
                   through the effective setting they change.
    training_hash  only what affects training: env, effective PPO hyperparameters, policy, normalize, train
    eval_hash      the evaluation protocol: eval suites and seed, plus the env settings the eval envs share
PPO hyperparameters are hashed with Stable-Baselines3's defaults filled in, so an omitted key and the same key
set to its default value hash identically. Optional settings (env.policy_obs, default "raw_v1"; env.life_penalty,
default 0) are left out of the hash at their default value, so earlier runs keep their hashes."""
import copy, functools, hashlib, inspect, json, os, tomllib

# required keys per shared section ([ppo] and [policy] are passed through to Stable-Baselines3)
REQUIRED = {
    "env": {"frame_skip", "max_episode_steps", "noop_max"},
    "normalize": {"obs_keys", "reward", "clip_obs"},
    "train": {"total_timesteps", "n_envs", "seeds", "checkpoint_freq"},
    "eval": {"seed", "freq", "suites"},
}
OPTIONAL = {"env": {"policy_obs": "raw_v1", "life_penalty": 0.0}}   # optional keys and their defaults
SUITE_KEYS = {"name", "deterministic", "noop_max", "episodes"}
SECTIONS = {"name", "env", "ppo", "policy", "normalize", "train", "eval", "arms"}
ARM_KEYS = {"action_mode", "skill_library", "library_hash"}   # the only settings an arm may change
RUN_KEYS = {"seed", "overrides"}                               # per-run metadata added by skillforge.train
ACTION_MODES = {"primitive"}                                   # "hybrid" arrives in Milestone 2
# observation keys VecNormalize may normalize, per env.policy_obs (features_v1 is fixed-scale: none)
NORMALIZABLE_OBS = {"raw_v1": {"tiles", "pacman", "ghosts", "stats"}, "features_v1": set(), "features_v2": set()}
# PPO.__init__ arguments that skillforge.train sets itself or that are not hyperparameters
PPO_RESERVED = {"self", "policy", "env", "seed", "device", "policy_kwargs", "verbose", "tensorboard_log", "_init_setup_model"}
DEFAULT_NET_ARCH = [64, 64]                                    # SB3's default for PPO MultiInputPolicy


class ConfigError(ValueError):
    pass


@functools.lru_cache(maxsize=1)
def ppo_defaults():
    """Hyperparameter defaults of the installed stable_baselines3.PPO."""
    from stable_baselines3 import PPO
    params = inspect.signature(PPO.__init__).parameters
    return {k: p.default for k, p in params.items() if k not in PPO_RESERVED and p.default is not inspect.Parameter.empty}


def effective_ppo(ppo):
    """PPO hyperparameters with SB3 defaults filled in for every key the config omits."""
    return {**ppo_defaults(), **ppo}


def load_config(path, arm):
    """Return the resolved config for one arm: shared sections plus that arm's overrides, with effective PPO
    hyperparameters (SB3 defaults filled in) and the effective policy net_arch."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - SECTIONS
    missing = (SECTIONS - {"policy"}) - set(raw)
    if unknown or missing:
        raise ConfigError(f"{path}: unknown sections {sorted(unknown)}, missing {sorted(missing)}")
    for section, keys in REQUIRED.items():
        got, optional = set(raw[section]), set(OPTIONAL.get(section, {}))
        if not keys <= got or got - keys - optional:
            raise ConfigError(f"[{section}] missing {sorted(keys - got)}, unknown {sorted(got - keys - optional)}")
        for k, v in OPTIONAL.get(section, {}).items():
            raw[section].setdefault(k, v)
    arms = raw.pop("arms")
    if arm not in arms:
        raise ConfigError(f"arm {arm!r} not in {sorted(arms)}")
    bad = set(arms[arm]) - ARM_KEYS
    if bad:
        raise ConfigError(f"[arms.{arm}] may only set {sorted(ARM_KEYS)}, got {sorted(bad)}")
    cfg = copy.deepcopy(raw)
    cfg.setdefault("policy", {})
    cfg["policy"].setdefault("net_arch", list(DEFAULT_NET_ARCH))
    cfg["arm"] = arm
    cfg["action_mode"] = arms[arm].get("action_mode", "primitive")
    cfg["skill_library"] = arms[arm].get("skill_library")
    cfg["library_hash"] = arms[arm].get("library_hash")
    _check(cfg)
    cfg["ppo"] = effective_ppo(cfg["ppo"])
    return cfg


def _check(cfg):
    e, t, ev, n = cfg["env"], cfg["train"], cfg["eval"], cfg["normalize"]
    if cfg["action_mode"] not in ACTION_MODES:
        raise ConfigError(f"action_mode {cfg['action_mode']!r} is not supported yet (supported: {sorted(ACTION_MODES)})")
    if not (isinstance(e["noop_max"], int) and 0 <= e["noop_max"] <= 100):
        raise ConfigError("env.noop_max must be an integer from 0 to 100")
    if e["frame_skip"] < 1 or e["max_episode_steps"] < 1:
        raise ConfigError("env.frame_skip and env.max_episode_steps must be positive")
    if not (t["seeds"] and all(isinstance(s, int) for s in t["seeds"])):
        raise ConfigError("train.seeds must be a non-empty list of integers")
    if t["n_envs"] < 1 or t["total_timesteps"] < 1 or t["checkpoint_freq"] < 1 or ev["freq"] < 1:
        raise ConfigError("train/eval counts must be positive")
    check_suites(ev["suites"])
    lp = e["life_penalty"]
    if isinstance(lp, bool) or not isinstance(lp, (int, float)) or lp < 0:
        raise ConfigError("env.life_penalty must be a number >= 0 (reward subtracted per life lost; 0 = no shaping)")
    rep = e["policy_obs"]
    if rep not in NORMALIZABLE_OBS:
        raise ConfigError(f"env.policy_obs {rep!r} is not one of {sorted(NORMALIZABLE_OBS)}")
    if set(n["obs_keys"]) - NORMALIZABLE_OBS[rep]:
        raise ConfigError(f"normalize.obs_keys for policy_obs {rep!r} must be a subset of {sorted(NORMALIZABLE_OBS[rep])}"
                          + (f" ({rep} is fixed-scale; use obs_keys = [])" if rep != "raw_v1" else ""))
    reserved = set(cfg["ppo"]) & PPO_RESERVED
    if reserved:
        raise ConfigError(f"[ppo] must not set {sorted(reserved)}; they are set by skillforge.train")
    unknown = set(cfg["ppo"]) - set(ppo_defaults())
    if unknown:
        raise ConfigError(f"[ppo] has keys that stable_baselines3.PPO does not accept: {sorted(unknown)}")


def check_suites(suites):
    if not suites:
        raise ConfigError("eval.suites must list at least one [[eval.suites]] table")
    names = [s.get("name") for s in suites]
    if len(set(names)) != len(names):
        raise ConfigError(f"eval suite names must be unique: {names}")
    for s in suites:
        if set(s) != SUITE_KEYS:
            raise ConfigError(f"eval suite {s.get('name')!r} must set exactly {sorted(SUITE_KEYS)}")
        if not (isinstance(s["name"], str) and s["name"].isidentifier()):
            raise ConfigError(f"eval suite name {s['name']!r} must be an identifier (used as a CSV column prefix)")
        if not (isinstance(s["noop_max"], int) and 0 <= s["noop_max"] <= 100) or s["episodes"] < 1:
            raise ConfigError(f"eval suite {s['name']!r}: noop_max must be 0..100 and episodes positive")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _resolved(cfg):
    """Canonical form for hashing: SB3 defaults filled in; optional settings at their default are omitted, so
    runs created before an optional setting existed keep their hashes."""
    c = copy.deepcopy(cfg)
    c["ppo"] = effective_ppo(c.get("ppo", {}))
    c.setdefault("policy", {}).setdefault("net_arch", list(DEFAULT_NET_ARCH))
    for section, defaults in OPTIONAL.items():
        for k, v in defaults.items():
            if c.get(section, {}).get(k, v) == v:
                c.get(section, {}).pop(k, None)
    return c


def shared_hash(cfg):
    """Everything except arm-specific settings and per-run metadata: identical for all arms and seeds."""
    return _digest({k: v for k, v in _resolved(cfg).items() if k not in ARM_KEYS | {"arm"} | RUN_KEYS})


def training_hash(cfg):
    c = _resolved(cfg)
    return _digest({k: c[k] for k in ("env", "ppo", "policy", "normalize", "train")})


def eval_hash(cfg):
    """The evaluation protocol. eval.freq (when to evaluate during training) is not part of it."""
    ev = {k: v for k, v in cfg["eval"].items() if k != "freq"}
    return _digest({"eval": ev, "frame_skip": cfg["env"]["frame_skip"], "max_episode_steps": cfg["env"]["max_episode_steps"]})


def config_hash(cfg):
    return _digest(_resolved(cfg))


# ---- command line: show hashes, derive a one-factor experiment config from a base config ----------------------------

def _set_in_text(text, section, key, value_text):
    """Set `key = value` inside [section] of TOML text, keeping comments and layout; adds the key if missing."""
    lines, in_section, header = text.split("\n"), section == "", f"[{section}]"
    insert_at = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("[") and not s.startswith("[["):
            in_section = s.split("#")[0].strip() == header
            if in_section:
                insert_at = i + 1
        elif s.startswith("[["):
            in_section = False
        elif in_section and s.split("=")[0].strip() == key and "=" in s:
            comment = ""
            if "#" in line.split("=", 1)[1]:
                comment = "  #" + line.split("=", 1)[1].split("#", 1)[1]
            lines[i] = f"{key} = {value_text}{comment}"
            return "\n".join(lines)
    if insert_at is None:
        raise ConfigError(f"section [{section}] not found")
    lines.insert(insert_at, f"{key} = {value_text}")
    return "\n".join(lines)


def derive(base_path, sets, name, out_path, note=""):
    """Write a new config that differs from base_path only in the `section.key=value` settings (TOML values)."""
    text = open(base_path, encoding="utf-8").read()
    for item in sets:
        target, _, value_text = item.partition("=")
        section, _, key = target.strip().rpartition(".")
        if not section:
            raise ConfigError(f"--set needs section.key=value, got {item!r}")
        tomllib.loads(f"x = {value_text}")                      # the value must be valid TOML
        text = _set_in_text(text, section, key, value_text.strip())
    text = _set_in_text(text, "", "name", f'"{name}"')
    header = f"# Derived from {base_path.replace(chr(92), '/')} by `python -m skillforge.config derive`: " + "; ".join(sets) + "\n"
    if note:
        header += f"# {note}\n"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "x", encoding="utf-8") as f:               # never overwrite an existing config
        f.write(header + text)
    return out_path


def changed_keys(a, b):
    fa, fb = _flat(a), _flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k) and k != "name")


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m skillforge.config", description="Inspect and derive experiment configs.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="print the config hashes of a config file")
    s.add_argument("config")
    s.add_argument("--arm", default="standard")
    d = sub.add_parser("derive", help="write a config that differs from BASE only in the given settings")
    d.add_argument("base")
    d.add_argument("--set", dest="sets", action="append", required=True, metavar="section.key=value",
                   help='TOML value, e.g. --set ppo.gamma=0.995 or --set train.seeds="[1,2]"; repeatable')
    d.add_argument("--name", required=True, help="the new config's name (its run directory)")
    d.add_argument("--out", required=True, help="new config file (never overwritten)")
    d.add_argument("--note", default="")
    a = p.parse_args(argv)
    if a.cmd == "show":
        cfg = load_config(a.config, a.arm)
        print(f"{cfg['name']}  arm={a.arm}\n  shared_hash   {shared_hash(cfg)}\n  training_hash {training_hash(cfg)}\n  eval_hash     {eval_hash(cfg)}\n  config_hash   {config_hash(cfg)}")
        return 0
    derive(a.base, a.sets, a.name, a.out, a.note)
    base, new = load_config(a.base, "standard"), load_config(a.out, "standard")
    print(f"wrote {a.out}; differs from {a.base} in: {changed_keys(base, new)}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
