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
BUILTIN_OBJECTIVES = ("score", "speedrun", "balanced", "safe_speedrun", "survival")   # the last two: untested candidate profiles (docs/REWARD_PROFILES.md)


def _profile_objectives():
    """Reward profiles = the [reward.presets.<name>] tables of configs/default.toml: the built-in five, then any other preset in file order, so a
    profile is added, changed or removed by editing that file (or saved as a Lab configuration), with no code change."""
    try:
        with open(DEFAULT, "rb") as f:
            presets = list(tomllib.load(f)["reward"]["presets"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        presets = []
    return BUILTIN_OBJECTIVES + tuple(p for p in presets if p not in BUILTIN_OBJECTIVES)


OBJECTIVES = _profile_objectives()
from skillforge import rewards as _rewards                # noqa: E402  (reward term definitions; numpy only)
REWARD_TERMS = _rewards.CORE_TERMS                      # ("score", "pellet", "level_clear", "step", "life_loss"): recorded by every resolved config
OPTIONAL_REWARD_TERMS = _rewards.OPTIONAL_TERMS        # ghost, fruit, power_pellet, pellet_progress: recorded only when non-zero
ALL_REWARD_TERMS = _rewards.ALL_TERMS
MASK_MODES = ("none", "stationary")                # skillforge.masking.MODES
COLLISION_MODES = ("legacy", "strict")             # pacman_gym.env.COLLISION_MODES ("legacy" = unmodified floooh/pacman.c; "strict" = post-pacman + post-ghost unconditional collision checks)
SECTIONS = {
    "env": {"frame_skip", "max_episode_steps", "noop_max"},
    "reward": {"objective", "presets"},
    "ppo": None,                                   # checked against stable_baselines3.PPO's arguments
    "policy": {"net_arch"},
    "mask": {"mode"},                              # skillforge.masking; optional, default "none"
    "normalize": {"reward"},
    "train": {"total_timesteps", "n_envs", "seed", "checkpoint_freq"},
    "eval": {"seed", "freq", "suites"},
    "hybrid": {"manifest", "library", "allow_non_production"},   # optional: a frozen skill manifest turns the run into a hybrid run (skills/hybrid_env.py)
    "features": {"timers"},                                      # optional: timers = true adds the engine timing facts to the observation (information control)
}
# Keys a config may omit (and that are not added to saved configs), so every earlier config.json and training hash is unchanged.
OPTIONAL_KEYS = {"env": {"collision_mode"},        # "legacy" (default, omitted from saved configs so earlier hashes are unchanged) or "strict" (separately versioned strict-collision engine)
                 "hybrid": {"allow_experimental", "availability_only",     # capability_v1 tier gate; availability_only = skills observed, not selectable (information control)
                            # skill_obs = each skill's availability and recommended primitive action as an observation key (skills/hybrid_env.py SKILL_OBS_*);
                            # skill_obs_outcomes = plus 4 simulated-outcome numbers of that action from the skill's own predictive cache (needs skill_obs)
                            "skill_obs", "skill_obs_outcomes",
                            # max_option_steps = K > 1: multi-step hybrid PPO, a selected capability runs as an option for up to K primitive steps
                            # (skills/hybrid_env.py, skills/options.py, trained by skills/option_ppo.py); 1 (or absent) = single-step hybrid PPO
                            "max_option_steps"},
                 # init_model = a model.zip whose policy (and value) weights warm-start training (diagnostics/planner_bc.py); hashed by file content
                 "train": {"init_model"},
                 }
MAX_OPTION_STEPS_LIMIT = 200


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
# Sections a config file may leave out, with the values they take then. A config saved before a section existed (every run before masking,
# hybrid PPO or timer features) means exactly these defaults, so readers that compare configurations use with_optional_sections().
OPTIONAL_SECTIONS = {"mask": {"mode": "none"}, "hybrid": {"manifest": "", "library": "", "allow_non_production": False}, "features": {"timers": False}}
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
        _check_set_type(item, node.get(keys[-1]), value)
        node[keys[-1]] = value
    return raw


def _check_set_type(item, old, new):
    """Reject an override whose type cannot replace the configured value (a word for a number, a number for true/false),
    so the mistake is reported here instead of as an error deep inside training. Keys with no configured value are not checked."""
    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if number(old) and not number(new):
        raise ConfigError(f"--set {item!r}: this setting must be a number, e.g. {old!r}")
    if isinstance(old, bool) and not isinstance(new, bool):
        raise ConfigError(f"--set {item!r}: this setting must be true or false")


def with_optional_sections(cfg):
    """A copy of a raw or resolved config with every optional section that it leaves out filled with its default (OPTIONAL_SECTIONS).
    The same values resolve() uses, so a configuration saved before a section existed compares equal to its resolved form."""
    out = copy.deepcopy(cfg)
    for section, default in OPTIONAL_SECTIONS.items():
        out.setdefault(section, copy.deepcopy(default))
    return out


def is_hybrid(cfg, meta=None):
    """True for a hybrid PPO run: its config names a skill manifest, or its meta.json records the skills it trained with. The
    default (empty) hybrid section of a standard run is not hybrid. The one definition every reader uses."""
    hy = (cfg or {}).get("hybrid") if isinstance(cfg, dict) else None
    return bool(isinstance(hy, dict) and hy.get("manifest")) or isinstance((meta or {}).get("hybrid"), dict)


def resolve(raw):
    """Validate a raw config dict and return the resolved config (a new dict)."""
    cfg = with_optional_sections(raw)
    # [curriculum] (skillforge/curriculum.py): training-only starts, kept only when enabled, so every other config and hash is unchanged
    from skillforge import curriculum as _curriculum
    try:
        cur = _curriculum.resolve(cfg.pop("curriculum", None))
    except _curriculum.CurriculumError as e:
        raise ConfigError(str(e))
    unknown, missing = set(cfg) - set(SECTIONS), set(SECTIONS) - set(cfg)
    if unknown or missing:
        raise ConfigError(f"unknown sections {sorted(unknown)}, missing sections {sorted(missing)}")
    for section, keys in SECTIONS.items():
        got = set(cfg[section])
        allowed = ppo_arguments() if keys is None else keys | OPTIONAL_KEYS.get(section, set())
        if got - allowed:
            raise ConfigError(f"[{section}] unknown keys {sorted(got - allowed)}")
        if keys is not None and keys - got:
            raise ConfigError(f"[{section}] missing keys {sorted(keys - got)}")
    r = cfg["reward"]
    if not isinstance(r["objective"], str) or r["objective"] not in r["presets"]:     # any profile with a [reward.presets.<name>] table
        raise ConfigError(f"reward.objective must name a [reward.presets.<name>] table ({sorted(r['presets'])}), got {r['objective']!r}")
    weights = r["presets"][r["objective"]]
    if set(weights) - set(ALL_REWARD_TERMS):
        raise ConfigError(f"reward weights: unknown terms {sorted(set(weights) - set(ALL_REWARD_TERMS))} (terms: {ALL_REWARD_TERMS})")
    for t, v in weights.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
            raise ConfigError(f"reward weight {t!r} must be a finite number, got {v!r}")
    # the five core terms always; an optional term (skillforge/rewards.py) only when non-zero, so earlier configs and training hashes are unchanged
    cfg["reward"] = {"objective": r["objective"], "weights": _rewards.resolved_weights(weights)}
    if cfg["mask"]["mode"] not in MASK_MODES:
        raise ConfigError(f"mask.mode must be one of {MASK_MODES}, got {cfg['mask']['mode']!r}")
    if cfg["hybrid"]["manifest"] and (cfg["mask"]["mode"] == "none" or not cfg["hybrid"]["library"]):
        raise ConfigError("hybrid.manifest needs hybrid.library and a masked run (mask.mode = stationary): unavailable skills must be masked")
    for k in ("skill_obs", "skill_obs_outcomes"):
        if k in cfg["hybrid"] and not isinstance(cfg["hybrid"][k], bool):
            raise ConfigError(f"hybrid.{k} must be true or false")
    if (cfg["hybrid"].get("skill_obs") or cfg["hybrid"].get("skill_obs_outcomes")) and not cfg["hybrid"]["manifest"]:
        raise ConfigError("hybrid.skill_obs needs hybrid.manifest (the skills to observe)")
    if cfg["hybrid"].get("skill_obs_outcomes") and not cfg["hybrid"].get("skill_obs"):
        raise ConfigError("hybrid.skill_obs_outcomes needs hybrid.skill_obs = true")
    if "max_option_steps" in cfg["hybrid"]:
        k = cfg["hybrid"]["max_option_steps"]
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_OPTION_STEPS_LIMIT:
            raise ConfigError(f"hybrid.max_option_steps must be an integer from 1 to {MAX_OPTION_STEPS_LIMIT}")
        if k > 1 and (not cfg["hybrid"]["manifest"] or cfg["hybrid"].get("availability_only")):
            raise ConfigError("hybrid.max_option_steps > 1 needs selectable capabilities (hybrid.manifest, not availability_only)")
    if cfg["env"]["noop_max"] < 0 or cfg["train"]["total_timesteps"] < 1 or cfg["train"]["n_envs"] < 1:
        raise ConfigError("env.noop_max must be >= 0, train.total_timesteps and train.n_envs >= 1")
    if "collision_mode" in cfg["env"]:
        cm = cfg["env"]["collision_mode"]
        if cm not in COLLISION_MODES:
            raise ConfigError(f"env.collision_mode must be one of {COLLISION_MODES}, got {cm!r}")
        if cm == "legacy":                         # default omitted so legacy configs & training/eval hashes stay bit-identical
            cfg["env"].pop("collision_mode")
    suites = cfg["eval"]["suites"]
    names = [s.get("name") for s in suites]
    if not suites or len(set(names)) != len(names):
        raise ConfigError("eval.suites must be a non-empty list with unique names")
    for s in suites:
        if set(s) != SUITE_KEYS or s["episodes"] < 1 or s["noop_max"] < 0:
            raise ConfigError(f"eval suite {s.get('name')!r} needs exactly {sorted(SUITE_KEYS)}, episodes >= 1, noop_max >= 0")
    if cur is not None:
        cfg["curriculum"] = cur
    return cfg


def cli_sets(sets=(), objective=None, timesteps=None, seed=None, noop_max=None, mask=None):
    """The --set list `python -m skillforge.train` applies: the user's --set items first, then its shortcut flags (--objective, --timesteps,
    --seed, --noop-max, --mask) as sets. The Lab's training form uses this too, so both build the same configuration."""
    out = list(sets)
    for key, value in (("reward.objective", f'"{objective}"' if objective else None), ("train.total_timesteps", timesteps),
                       ("train.seed", seed), ("env.noop_max", noop_max), ("mask.mode", f'"{mask}"' if mask else None)):
        if value is not None:
            out.append(f"{key}={value}")
    return out


def load_config(path=None, sets=()):
    with open(path or DEFAULT, "rb") as f:
        raw = tomllib.load(f)
    raw.setdefault("curriculum", {})                                  # so --set curriculum.* works; dropped by resolve() unless enabled
    return resolve(apply_sets(with_optional_sections(raw), sets))     # optional sections exist before --set reaches for them


def reward_record(cfg, defaults_path=None):
    """The training reward of a resolved config for meta.json: the objective, the effective weights, the preset they started from (configs/default.toml),
    which terms were customised, and what each recorded term means. Read only; nothing here is hashed (the training hash covers cfg["reward"])."""
    with open(defaults_path or DEFAULT, "rb") as f:
        presets = tomllib.load(f)["reward"]["presets"]
    objective, weights = cfg["reward"]["objective"], cfg["reward"]["weights"]
    preset = _rewards.resolved_weights(presets.get(objective) or {})
    changed = {t: {"preset": preset.get(t, 0.0), "value": weights.get(t, 0.0)} for t in ALL_REWARD_TERMS
               if float(weights.get(t, 0.0)) != float(preset.get(t, 0.0))}
    optional = list(_rewards.active_optional(weights))
    return {"objective": objective, "weights": dict(weights), "preset_weights": preset, "custom": bool(changed), "customized_terms": changed,
            "optional_terms": optional, "terms_version": _rewards.terms_version(weights),
            "definitions": {t: _rewards.DESCRIPTIONS[t] for t in weights},
            "per": "primitive environment step (every PPO variant; a capability option sums its primitive steps' rewards)"}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def option_steps(cfg):
    """The multi-step bound of a hybrid run (hybrid.max_option_steps); 1 = single-step hybrid PPO and every standard run."""
    hy = (cfg or {}).get("hybrid") or {}
    return int(hy.get("max_option_steps", 1)) if hy.get("manifest") else 1


def mask_mode(cfg):
    """The run's action-mask mode; configs saved before masking existed have none."""
    return cfg.get("mask", {}).get("mode", "none")


def collision_mode(cfg):
    """Engine collision mode ('legacy' default, or 'strict' when explicitly configured in env.collision_mode)."""
    return (cfg or {}).get("env", {}).get("collision_mode", "legacy")


def training_hash(cfg):
    train = {k: v for k, v in cfg["train"].items() if k not in ("seed", "checkpoint_freq")}
    if train.get("init_model"):                                       # a warm start is identified by the weights' content, not their path
        init_p = train["init_model"]
        if not os.path.exists(init_p):
            norm = str(init_p).replace("\\", "/")
            if norm.startswith("runs/"):
                ref_cand = os.path.join("reference_runs", norm[len("runs/"):])
                if os.path.exists(ref_cand):
                    init_p = ref_cand
                else:
                    ref_root = os.path.join(ROOT, "reference_runs", norm[len("runs/"):])
                    if os.path.exists(ref_root):
                        init_p = ref_root
        train["init_model"] = file_sha256(init_p)[:16]
    parts = {"env": cfg["env"], "reward": cfg["reward"], "ppo": cfg["ppo"], "policy": cfg["policy"],
             "normalize": cfg["normalize"], "train": train}
    if mask_mode(cfg) != "none":
        parts["mask"] = cfg["mask"]
    # hybrid and timer features hash only when used, so every earlier run keeps its hash
    if cfg.get("hybrid", {}).get("manifest"):
        from skillforge.skills.library import resolve_path
        mpath = cfg["hybrid"]["manifest"]
        if not os.path.exists(mpath):                  # a recorded runs/ path on a fresh checkout reads its bundled copy (capabilities/locations.json)
            mpath = resolve_path(mpath) or mpath
        with open(mpath, encoding="utf-8") as f:
            parts["hybrid"] = {"manifest_hash": json.load(f)["manifest_hash"], "allow_non_production": bool(cfg["hybrid"].get("allow_non_production"))}
        for k in sorted(OPTIONAL_KEYS["hybrid"] - {"max_option_steps"}):   # hashed only when set, so earlier hashes are unchanged
            if cfg["hybrid"].get(k):
                parts["hybrid"][k] = True
        if option_steps(cfg) > 1:                                      # multi-step hybrid PPO: its duration bound; 1 hashes as single-step
            parts["hybrid"]["max_option_steps"] = option_steps(cfg)
    if cfg.get("features", {}).get("timers"):
        parts["features"] = cfg["features"]
    if cfg.get("curriculum"):                                          # present only when enabled (skillforge/curriculum.py)
        parts["curriculum"] = cfg["curriculum"]
    return _digest(parts)


def eval_max_episode_steps(cfg, max_episode_steps=None):
    """Effective evaluation episode step limit: explicit override when given, else cfg['env']['max_episode_steps']."""
    if max_episode_steps is None:
        return int(cfg["env"]["max_episode_steps"])
    if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps < 1:
        raise ConfigError(f"max_episode_steps must be a positive integer, got {max_episode_steps!r}")
    return int(max_episode_steps)


def resolve_eval_suites(cfg, suites=None):
    """Return the selected suite dicts from cfg['eval']['suites'] in canonical config order.
    `suites` may be None (all configured suites), a comma-separated string, or an iterable of names."""
    all_suites = list((cfg.get("eval") or {}).get("suites") or [])
    if not all_suites:
        raise ConfigError("configuration has no eval.suites")
    if suites is None:
        return all_suites
    if isinstance(suites, str):
        raw_items = [suites]
    else:
        raw_items = list(suites)
    requested = []
    for item in raw_items:
        if not isinstance(item, str):
            raise ConfigError(f"suite name must be a string, got {item!r}")
        for part in item.split(","):
            name = part.strip()
            if name and name not in requested:
                requested.append(name)
    if not requested:
        raise ConfigError("select at least one evaluation suite")
    by_name = {s["name"]: s for s in all_suites}
    unknown = [n for n in requested if n not in by_name]
    if unknown:
        raise ConfigError(f"unknown evaluation suite(s) {', '.join(unknown)} (configured: {', '.join(by_name)})")
    wanted = set(requested)
    return [s for s in all_suites if s["name"] in wanted]


def suite_eval_hash(cfg, suite_name, max_episode_steps=None):
    """Protocol hash for a single evaluation suite, ensuring per-suite comparability across partial and full evaluations."""
    suite = next((s for s in cfg["eval"]["suites"] if s["name"] == suite_name), None)
    if suite is None:
        raise ConfigError(f"unknown evaluation suite {suite_name!r}")
    body = {
        "seed": cfg["eval"]["seed"],
        "suite": suite,
        "frame_skip": cfg["env"]["frame_skip"],
        "max_episode_steps": eval_max_episode_steps(cfg, max_episode_steps),
    }
    if collision_mode(cfg) != "legacy":
        body["collision_mode"] = collision_mode(cfg)
    return _digest(body)


def eval_hash(cfg, max_episode_steps=None):
    ev = {k: v for k, v in cfg["eval"].items() if k != "freq"}
    body = {"eval": ev, "frame_skip": cfg["env"]["frame_skip"],
            "max_episode_steps": eval_max_episode_steps(cfg, max_episode_steps)}
    if collision_mode(cfg) != "legacy":
        body["collision_mode"] = collision_mode(cfg)
    return _digest(body)
