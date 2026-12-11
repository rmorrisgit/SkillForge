"""Model classification shared by the Model Library, Overview leaderboard, Training, Runs, Compare and Replay.

Read only. Everything is derived from the resolved training config (config.json), the model metadata (meta.json)
and the capability manifest recorded there. Run names are never consulted. The result is a plain dict
(`CLASS_VERSION`), so a new learning algorithm or environment only adds a value, never a code path.

The four policy variants (VARIANTS), by what PPO can do and see:

    variant              action space                   capability observations   capability execution
    standard             primitive                      no                        none
    skill_aware          primitive                      yes (availability)        none        information-only control
    hybrid_single_step   primitive + capability actions optional                  single-step
    hybrid_multi_step    primitive + capability actions optional                  multi-step

A hybrid policy is never reclassified as skill-aware because it also receives capability observations
(hybrid.skill_obs): the skill-aware variant is exactly "capabilities observed, never selectable"
(hybrid.availability_only), so that the benefit of the extra information can be told apart from the benefit of
executing capabilities.

Returned fields:
  variant     one of VARIANTS ids
  policy      "standard" | "skill_aware" | "hybrid"
  execution   "none" | "single_step" | "multi_step"
  max_option_steps   int | None            selectable capabilities only
  action_space  "primitive" | "primitive+capabilities"
  observations  {"capabilities": bool, "level": "none" | "availability" | "skill" | "outcomes"}
  capability_set     {manifest_hash, manifest, skills} | None   also set when capabilities are only observed
  algorithm   {name, family}   name as trained (meta.algorithm); family groups variants ("MaskablePPO" -> "PPO")
  label       e.g. "Standard PPO", "Skill-aware PPO", "Single-step Hybrid PPO", "Multi-step Hybrid PPO"
"""
CLASS_VERSION = "model-class-v1"

# id, policy, execution, short description. Labels carry the algorithm family (see label()).
VARIANTS = (
    {"id": "standard", "policy": "standard", "execution": "none", "action_space": "primitive", "observes": False,
     "title": "Primitive actions and ordinary observations. No capabilities."},
    {"id": "skill_aware", "policy": "skill_aware", "execution": "none", "action_space": "primitive", "observes": True,
     "title": "Primitive actions plus capability observations. Capabilities are observed, never selected or executed (information-only control)."},
    {"id": "hybrid_single_step", "policy": "hybrid", "execution": "single_step", "action_space": "primitive+capabilities", "observes": None,
     "title": "Primitive actions and selectable single-step capabilities (one primitive step per selection)."},
    {"id": "hybrid_multi_step", "policy": "hybrid", "execution": "multi_step", "action_space": "primitive+capabilities", "observes": None,
     "title": "Primitive actions and selectable multi-step capabilities (a selected capability keeps control for up to K steps)."},
)
VARIANT_IDS = tuple(v["id"] for v in VARIANTS)


def _d(v):
    return v if isinstance(v, dict) else {}


def _family(name):
    if not isinstance(name, str) or not name:
        return None
    return "PPO" if "PPO" in name.upper() else name


def variant_label(variant, family="PPO"):
    base = family or "model"
    return {"standard": f"Standard {base}" if family else "Standard", "skill_aware": f"Skill-aware {base}",
            "hybrid_single_step": f"Single-step Hybrid {base}", "hybrid_multi_step": f"Multi-step Hybrid {base}"}[variant]


def classify(cfg, meta, algorithm=None):
    """Classify one model from its config and meta (either may be None). `algorithm` is the library's
    already-resolved algorithm name, used only when meta does not record one."""
    cfg, meta = _d(cfg), _d(meta)
    hy, hm = _d(cfg.get("hybrid")), _d(meta.get("hybrid"))
    saf = _d(meta.get("skill_availability_features"))        # train.py writes this for an availability-only run (no meta.hybrid)
    opts = _d(hm.get("options"))
    manifest = hy.get("manifest") or saf.get("manifest") or None
    manifest_hash = hm.get("manifest_hash") or None
    has_caps = bool(manifest or manifest_hash or hm)
    observed_only = bool(has_caps and (hy.get("availability_only") or saf) and not hm)
    selectable = has_caps and not observed_only
    name = meta.get("algorithm") or algorithm
    if not name and cfg:       # a SkillForge training config with no recorded algorithm: PPO, MaskablePPO with a stationary mask
        from skillforge import config as config_mod
        name = "MaskablePPO" if isinstance(cfg.get("mask"), dict) and config_mod.mask_mode(cfg) == "stationary" else "PPO"
    fam = _family(name)

    steps = None
    if selectable:
        for v in (hy.get("max_option_steps"), opts.get("max_option_steps")):
            if isinstance(v, int) and not isinstance(v, bool) and v >= 1:
                steps = v
                break
        if steps is None and hm.get("steps_per_selection") == "variable":
            steps = 2                                   # variable-length options; the exact cap was not recorded
        if steps is None:
            steps = 1
    execution = "none" if not selectable else ("multi_step" if steps > 1 else "single_step")
    variant = "hybrid_multi_step" if execution == "multi_step" else "hybrid_single_step" if selectable else "skill_aware" if observed_only else "standard"
    policy = next(v["policy"] for v in VARIANTS if v["id"] == variant)

    # what the policy observes about capabilities, as configured (skill_obs / skill_obs_outcomes) or as the checkpoint recorded it
    so = _d(meta.get("skill_obs"))
    outcomes = bool(hy.get("skill_obs_outcomes") or so.get("outcomes"))
    rich = bool(hy.get("skill_obs") or so)
    # (a plain hybrid policy sees only the state features: its capabilities are actions, and their availability is the mask)
    level = ("outcomes" if outcomes else "skill" if rich else "availability" if observed_only else "none") if has_caps else "none"

    skills = [s.get("skill_id") for s in (hm.get("skills") or []) if isinstance(s, dict) and s.get("skill_id")][:50]
    capset = {"manifest_hash": manifest_hash, "manifest": manifest, "skills": skills} if has_caps else None
    derived = [k for k, v in (("config.json", cfg), ("meta.json", meta)) if v]
    return {"version": CLASS_VERSION, "variant": variant, "algorithm": {"name": name, "family": fam}, "policy": policy,
            "execution": execution, "max_option_steps": steps if selectable else None,
            "action_space": "primitive+capabilities" if selectable else "primitive",
            "observations": {"capabilities": level != "none", "level": level},
            "capability_set": capset, "skills_observed": observed_only, "label": variant_label(variant, fam),
            "derived_from": derived}
