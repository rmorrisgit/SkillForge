"""Run configuration: configs/default.toml (or another TOML file) plus command-line overrides.

load_config() returns the resolved config that a run uses and saves as config.json. The reward section is resolved to
the chosen objective and its effective weights (all five terms), so every run records exactly what it optimized.

Two hashes identify comparable runs and results (saved in meta.json and in every evaluation record):
    training_hash  everything that affects training except the seed: env, reward (objective and weights), ppo,
                   policy, action mask, normalize, budget and n_envs. Same training_hash = same experiment settings.
                   An unmasked run (mask.mode = "none") hashes exactly as before masking existed, so older runs keep
                   their hashes and stay comparable.
    eval_hash      the evaluation protocol (suites, seed) and the env timing it depends on. Results are only
                   comparable when their eval_hash is equal."""
import copy, functools, hashlib, inspect, json, os, tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "configs", "default.toml")
OBJECTIVES = ("score", "speedrun", "balanced")
REWARD_TERMS = ("score", "pellet", "level_clear", "step", "life_loss")
MASK_MODES = ("none", "stationary")                # skillforge.masking.MODES
SECTIONS = {
    "env": {"frame_skip", "max_episode_steps", "noop_max"},
    "reward": {"objective", "presets"},
    "ppo": None,                                   # checked against stable_baselines3.PPO's arguments
    "policy": {"net_arch"},
    "mask": {"mode"},                              # skillforge.masking; optional, default "none"
    "normalize": {"reward"},
    "train": {"total_timesteps", "n_envs", "seed", "checkpoint_freq"},
    "eval": {"seed", "freq", "suites"},
}
SUITE_KEYS = {"name", "deterministic", "noop_max", "episodes"}
PPO_RESERVED = {"self", "policy", "env", "seed", "device", "policy_kwargs", "verbose", "tensorboard_log", "_init_setup_model"}


class ConfigError(ValueError):
    pass


@functools.lru_cache(maxsize=1)
def ppo_arguments():
    from stable_baselines3 import PPO
    return set(inspect.signature(PPO.__init__).parameters) - PPO_RESERVED


def parse_set(item):
    """'section.key=value' (value in TOML syntax) -> (["section", "key"], value)."""
    path, sep, text = item.partition("=")
    if not sep or not path.strip():
        raise ConfigError(f"--set expects section.key=value, got {item!r}")
    try:
        value = tomllib.loads(f"v = {text.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = text.strip()                       # bare strings, e.g. reward.objective=speedrun
    return path.strip().split("."), value


def apply_sets(raw, sets):
    for item in sets:
        keys, value = parse_set(item)
        node = raw
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                raise ConfigError(f"--set {item!r}: no section {k!r}")
            node = node[k]
        node[keys[-1]] = value
    return raw


def resolve(raw):
    """Validate a raw config dict and return the resolved config (a new dict)."""
    cfg = copy.deepcopy(raw)
    cfg.setdefault("mask", {"mode": "none"})
    unknown, missing = set(cfg) - set(SECTIONS), set(SECTIONS) - set(cfg)
    if unknown or missing:
        raise ConfigError(f"unknown sections {sorted(unknown)}, missing sections {sorted(missing)}")
    for section, keys in SECTIONS.items():
        got = set(cfg[section])
        allowed = ppo_arguments() if keys is None else keys
        if got - allowed:
            raise ConfigError(f"[{section}] unknown keys {sorted(got - allowed)}")
        if keys is not None and keys - got:
            raise ConfigError(f"[{section}] missing keys {sorted(keys - got)}")
    r = cfg["reward"]
    if r["objective"] not in OBJECTIVES or r["objective"] not in r["presets"]:
        raise ConfigError(f"reward.objective must be one of {OBJECTIVES} with a [reward.presets.<name>] table, got {r['objective']!r}")
    weights = r["presets"][r["objective"]]
    if set(weights) - set(REWARD_TERMS):
        raise ConfigError(f"reward weights: unknown terms {sorted(set(weights) - set(REWARD_TERMS))} (terms: {REWARD_TERMS})")
    cfg["reward"] = {"objective": r["objective"], "weights": {t: float(weights.get(t, 0.0)) for t in REWARD_TERMS}}
    if cfg["mask"]["mode"] not in MASK_MODES:
        raise ConfigError(f"mask.mode must be one of {MASK_MODES}, got {cfg['mask']['mode']!r}")
    if cfg["env"]["noop_max"] < 0 or cfg["train"]["total_timesteps"] < 1 or cfg["train"]["n_envs"] < 1:
        raise ConfigError("env.noop_max must be >= 0, train.total_timesteps and train.n_envs >= 1")
    suites = cfg["eval"]["suites"]
    names = [s.get("name") for s in suites]
    if not suites or len(set(names)) != len(names):
        raise ConfigError("eval.suites must be a non-empty list with unique names")
    for s in suites:
        if set(s) != SUITE_KEYS or s["episodes"] < 1 or s["noop_max"] < 0:
            raise ConfigError(f"eval suite {s.get('name')!r} needs exactly {sorted(SUITE_KEYS)}, episodes >= 1, noop_max >= 0")
    return cfg


def load_config(path=None, sets=()):
    with open(path or DEFAULT, "rb") as f:
        raw = tomllib.load(f)
    return resolve(apply_sets(raw, sets))


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def mask_mode(cfg):
    """The run's action-mask mode; configs saved before masking existed have none."""
    return cfg.get("mask", {}).get("mode", "none")


def training_hash(cfg):
    train = {k: v for k, v in cfg["train"].items() if k not in ("seed", "checkpoint_freq")}
    parts = {"env": cfg["env"], "reward": cfg["reward"], "ppo": cfg["ppo"], "policy": cfg["policy"],
             "normalize": cfg["normalize"], "train": train}
    if mask_mode(cfg) != "none":
        parts["mask"] = cfg["mask"]
    return _digest(parts)


def eval_hash(cfg):
    ev = {k: v for k, v in cfg["eval"].items() if k != "freq"}
    return _digest({"eval": ev, "frame_skip": cfg["env"]["frame_skip"], "max_episode_steps": cfg["env"]["max_episode_steps"]})
