"""Hybrid action space contract: 5 primitive actions followed by N frozen skills (action index 5 + i for skill i).

Nothing here trains a policy. It fixes what a future hybrid PPO needs, and tests pin it:

    space = HybridActionSpace.from_manifest(manifest, library)         # skills come from a frozen manifest
    res = space.resolve(raw_obs, ticks)                                 # evaluates every skill ONCE for this state
    res.mask                                                            # bool[5 + N] for MaskablePPO
    r = res.resolve(action_index)                                       # ResolvedAction: the primitive env action

Consistency: availability and the action a skill takes come from the same single evaluation. A skill is available only
when it applies (returns an action) AND that action is allowed by the primitive action mask of the run
(skillforge.masking). resolve() reads the stored result; it never re-runs a skill, so the mask and the executed action
cannot disagree. Selecting an unavailable action raises ValueError (the policy must be masked, as MaskablePPO does).
The primitive part of the mask is exactly masking.action_mask, so primitive behaviour matches standard PPO.

Cost: one state build and one interpreter run per skill per environment step (about 0.1 to 1 ms each); Resolution
reports the interpreter steps used so overhead can be tracked. No LLM is involved at any point.
Wrapper placement for a later integration: between RewardObjective and FeaturesV2 in skillforge.envs.make_env, where
actions are still primitive and observations are raw; the wrapper maps the policy's action index through resolve()."""
from dataclasses import dataclass

import numpy as np

from skillforge.skills.api import ACTION_NAMES, API_VERSION, N_PRIMITIVE, build_state
from skillforge.skills.library import EXPERIMENTAL_ORIGIN, SKILL_INFORMATION, MixedLibrary

# One policy decision is one primitive environment step, whether it picks a primitive action or a skill. Matched primitive-step budgets
# between standard and hybrid PPO follow from this; multi-step evaluation of a skill (specialist.py `commit`) is never an action semantics.
STEPS_PER_SELECTION = 1
from skillforge.skills.lang import DEFAULT_STEP_BUDGET
from skillforge.skills.runtime import compile_skill


@dataclass(frozen=True)
class ResolvedAction:
    index: int                 # hybrid action index chosen by the policy
    kind: str                  # "primitive" or "skill"
    primitive_action: int      # the one primitive environment action to execute (0..4)
    skill_id: object = None
    version: object = None


class Resolution:
    """The outcome of evaluating every skill on one state."""

    def __init__(self, space, primitive_mask, results):
        self.space, self.primitive_mask, self.results = space, primitive_mask, results
        self.mask = np.concatenate([primitive_mask, np.array([r.usable for r in results], dtype=bool)])
        self.interpreter_steps = sum(r.steps for r in results)

    def reasons(self):
        """Why each unavailable skill is unavailable (index -> reason); useful in replays and debugging."""
        out = {}
        for i, r in enumerate(self.results):
            if r.error_kind:
                out[N_PRIMITIVE + i] = f"error:{r.error_kind}"
            elif r.action is None:
                out[N_PRIMITIVE + i] = "not_applicable"
            elif r.masked:
                out[N_PRIMITIVE + i] = "primitive_action_masked"
        return out

    def resolve(self, index):
        index = int(index)
        if not 0 <= index < len(self.mask):
            raise ValueError(f"action index {index} outside the hybrid action space of size {len(self.mask)}")
        if not self.mask[index]:
            raise ValueError(f"hybrid action {index} is masked out in this state ({self.reasons().get(index, 'primitive mask')})")
        if index < N_PRIMITIVE:
            return ResolvedAction(index, "primitive", index)
        sid, version = self.space.skill_ids[index - N_PRIMITIVE]
        return ResolvedAction(index, "skill", self.results[index - N_PRIMITIVE].action, sid, version)

    def replay_step(self, index, probs=None, value=None):
        """JSON-ready record of one decision, for hybrid replays (what was chosen, what was available, the policy)."""
        r = self.resolve(index)
        return {"selected": {"index": r.index, "kind": r.kind, "skill_id": r.skill_id, "version": r.version},
                "primitive_action": r.primitive_action, "primitive_action_name": ACTION_NAMES[r.primitive_action],
                "available": [bool(m) for m in self.mask],
                "unavailable_reasons": {str(k): v for k, v in self.reasons().items()},
                "probs": None if probs is None else [float(p) for p in probs],
                "value": None if value is None else float(value),
                "manifest_hash": self.space.manifest_hash}


class SelectionTelemetry:
    """Counts what a hybrid policy did, for the standard-versus-hybrid comparison. record() takes the Resolution of a state and the
    chosen action index. Pure bookkeeping: it never influences resolution."""

    RUN_BINS = ((1, 1), (2, 4), (5, 9), (10, 19), (20, None))        # run-length histogram bins (inclusive)

    def __init__(self, space):
        self.space = space
        self.steps = 0
        self.episodes = 0
        self.chosen = np.zeros(space.size, dtype=np.int64)
        self.available = np.zeros(space.size, dtype=np.int64)
        self.interpreter_steps = 0
        self.skill_primitive_actions = np.zeros(N_PRIMITIVE, dtype=np.int64)
        # commitment: nothing in the action semantics keeps a skill running (one selection = one primitive step); these count how often the policy chooses to
        # keep selecting the same skill, which is what the 20-step evaluation assumes it will do
        self.runs = {}                                     # (skill action index, run length) -> number of finished runs
        self.reselect_opportunities = np.zeros(space.size, dtype=np.int64)   # steps where the previously selected skill was available again
        self.reselected = np.zeros(space.size, dtype=np.int64)               # ... and the policy selected it again
        self._run_index, self._run_len = None, 0

    def _close_run(self):
        if self._run_index is not None:
            key = (self._run_index, self._run_len)
            self.runs[key] = self.runs.get(key, 0) + 1
        self._run_index, self._run_len = None, 0

    def _runs_snapshot(self):
        """Finished runs plus the run in progress, without changing anything."""
        runs = dict(self.runs)
        if self._run_index is not None:
            key = (self._run_index, self._run_len)
            runs[key] = runs.get(key, 0) + 1
        return runs

    def new_episode(self):
        self._close_run()
        self.episodes += 1

    def record(self, resolution, index):
        resolved = resolution.resolve(index)               # raises when the policy picked a masked action
        index = int(index)
        if self._run_index is not None and resolution.mask[self._run_index]:
            self.reselect_opportunities[self._run_index] += 1
            self.reselected[self._run_index] += index == self._run_index
        if resolved.kind == "skill" and index == self._run_index:
            self._run_len += 1
        else:
            self._close_run()
            if resolved.kind == "skill":
                self._run_index, self._run_len = index, 1
        self.steps += 1
        self.chosen[index] += 1
        self.available += resolution.mask.astype(np.int64)
        self.interpreter_steps += resolution.interpreter_steps
        if resolved.kind == "skill":
            self.skill_primitive_actions[resolved.primitive_action] += 1
        return resolved

    @classmethod
    def merged(cls, telemetries):
        """One telemetry summing several (the environments of a vector env). Open runs are closed first."""
        first = telemetries[0]
        out = cls(first.space)
        for t in telemetries:
            out.steps += t.steps
            out.episodes += t.episodes
            out.chosen += t.chosen
            out.available += t.available
            out.interpreter_steps += t.interpreter_steps
            out.skill_primitive_actions += t.skill_primitive_actions
            out.reselect_opportunities += t.reselect_opportunities
            out.reselected += t.reselected
            for k, v in t._runs_snapshot().items():
                out.runs[k] = out.runs.get(k, 0) + v
        return out

    def commitment(self):
        """Run lengths of consecutive selections of the same skill, overall and per skill, and the re-selection rate when the skill is still available."""
        runs = self._runs_snapshot()
        lengths = [(k[1], v) for k, v in runs.items()]
        n_runs = sum(v for _, v in lengths)
        total = sum(length * v for length, v in lengths)
        hist = {}
        for lo, hi in self.RUN_BINS:
            name = f"{lo}" if lo == hi else (f"{lo}+" if hi is None else f"{lo}-{hi}")
            hist[name] = sum(v for length, v in lengths if length >= lo and (hi is None or length <= hi))
        per_skill = {}
        for i in range(N_PRIMITIVE, self.space.size):
            rs = [(k[1], v) for k, v in runs.items() if k[0] == i]
            cnt = sum(v for _, v in rs)
            per_skill[self.space.action_name(i)] = {"runs": cnt, "mean_run_length": (sum(a * b for a, b in rs) / cnt) if cnt else None, "max_run_length": max((a for a, _ in rs), default=0),
                                                    "reselect_rate_when_available": (self.reselected[i] / self.reselect_opportunities[i]) if self.reselect_opportunities[i] else None}
        return {"skill_runs": n_runs, "skill_steps": total, "mean_run_length": (total / n_runs) if n_runs else None,
                "max_run_length": max((a for a, _ in lengths), default=0), "run_length_histogram": hist,
                "reselect_rate_when_available": (float(self.reselected[N_PRIMITIVE:].sum()) / float(self.reselect_opportunities[N_PRIMITIVE:].sum()))
                if self.reselect_opportunities[N_PRIMITIVE:].sum() else None, "per_skill": per_skill}

    def summary(self):
        n = max(self.steps, 1)
        return {"steps": self.steps, "episodes": self.episodes, "primitive_steps_spent": self.steps * STEPS_PER_SELECTION, "commitment": self.commitment(),
                "actions": [{"name": self.space.action_name(i), "chosen": int(self.chosen[i]), "chosen_rate": self.chosen[i] / n,
                             "available_rate": self.available[i] / n,
                             "chosen_when_available": (self.chosen[i] / self.available[i]) if self.available[i] else None}
                            for i in range(self.space.size)],
                "skill_selection_rate": float(self.chosen[N_PRIMITIVE:].sum() / n),
                "never_chosen_skills": [self.space.action_name(i) for i in range(N_PRIMITIVE, self.space.size) if self.chosen[i] == 0],
                "mean_interpreter_steps": self.interpreter_steps / n, "manifest_hash": self.space.manifest_hash}


class HybridActionSpace:
    def __init__(self, entries, manifest_hash=None, mask_mode="stationary", step_budget=DEFAULT_STEP_BUDGET):
        """entries: [(skill_id, version, source)] in action order."""
        self.skill_ids = [(sid, v) for sid, v, _ in entries]
        self.skills = [compile_skill(src) for _, _, src in entries]
        self.manifest_hash, self.mask_mode, self.step_budget = manifest_hash, mask_mode, step_budget
        self.n_primitive, self.n_skills = N_PRIMITIVE, len(entries)
        self.size = N_PRIMITIVE + self.n_skills
        self.tier = None
        self.skill_provenance = None
        # Precompute predictive simulation plan so overlapping horizons (e.g. H=20, H=40, H=60 on "controller")
        # and tie-abstain-v2 prefix traces are captured in ONE fused rollout pass per continuation without ever
        # simulating horizons whose skill's applies() returned False.
        self._planned_horizons = {}
        self._planned_groups = {}
        pred_items = []
        reactive_indices = []
        if any(getattr(s, "kind", "reactive") == "predictive" for s in self.skills):
            from skillforge.predictive import ties as ties_mod
            horizons_by_cont = {}
            groups_by_cont = {}
            for i, s in enumerate(self.skills):
                if getattr(s, "kind", "reactive") == "predictive":
                    st = getattr(s, "settings", None) or {}
                    h = st.get("horizon")
                    c = st.get("continuation")
                    if isinstance(h, int) and isinstance(c, str):
                        horizons_by_cont.setdefault(c, set()).add(h)
                        if ties_mod.policy_of(s.source) == "abstain_v2":
                            groups_by_cont.setdefault(c, set()).add(h)
                        pred_items.append((i, h))
                    else:
                        pred_items.append((i, 0))
                else:
                    reactive_indices.append(i)
            self._planned_horizons = {c: tuple(sorted(hs)) for c, hs in horizons_by_cont.items()}
            self._planned_groups = {c: frozenset(hs) for c, hs in groups_by_cont.items()}
            # Evaluate longest-horizon predictive skills first: if they apply, one rollout up to H_max caches
            # all shorter applicable horizons; if applies() is False, zero rollouts run for that horizon.
            pred_items.sort(key=lambda item: (-item[1], item[0]))
            self._eval_order = tuple(reactive_indices + [i for i, _ in pred_items])
        else:
            self._eval_order = tuple(range(self.n_skills))

    @classmethod
    def from_manifest(cls, manifest, library=None, mask_mode="stationary", step_budget=DEFAULT_STEP_BUDGET, allow_non_production=False, allow_experimental=False):
        """Only production manifests (every skill discovered by a real LLM run) load, unless a test opts in.
        An experimental (capability_v1) manifest needs BOTH flags: it is non-production and it is a different tier.
        A mixed-tier manifest is always non-production, and also needs allow_experimental whenever it includes experimental skills."""
        tier = manifest.get("tier")
        has_experimental = tier == "experimental" or (tier == "mixed" and any(r.get("origin") == EXPERIMENTAL_ORIGIN for r in manifest.get("skills", [])))
        if has_experimental and not (allow_experimental and allow_non_production):
            raise ValueError("experimental (or mixed experimental) manifest: needs allow_experimental AND allow_non_production; it is not a production manifest")
        if not has_experimental and allow_experimental:
            raise ValueError("allow_experimental was set but the manifest is not an experimental one")
        if not manifest.get("production") and not allow_non_production:
            raise ValueError("manifest contains mock or fixture skills (production = false); it cannot be used for training")
        if tier == "mixed" and library is None:
            library = MixedLibrary()
        space = cls(library.load_sources(manifest), manifest["manifest_hash"], mask_mode, step_budget)
        space.tier = tier                                    # None for production/diagnostic/predictive; "experimental" or "mixed" when tiered
        if tier == "mixed":
            keys = ("name", "origin", "tier", "acceptance_mode", "evidence_level", "library", "library_id", "ref")
            space.skill_provenance = [{k: r[k] for k in keys if k in r} for r in manifest["skills"]]
        return space

    def action_name(self, index):
        if index < N_PRIMITIVE:
            return ACTION_NAMES[index]
        sid, v = self.skill_ids[index - N_PRIMITIVE]
        return f"{sid}@v{v}"

    @property
    def needs_simulation(self):
        """True when some skill is a predictive capability (skillforge.predictive): resolve() then needs a SimContext of the live state."""
        return any(getattr(s, "kind", "reactive") == "predictive" for s in self.skills)

    def resolve(self, raw, ticks=0, timers=None, sim=None):
        """`timers` = PacmanEnv.timers() of the same moment (see skillforge.skills.api.build_state). `sim` = the SimContext of this moment, shared by
        every predictive skill of the space (without it a predictive skill is unavailable: error no_simulator)."""
        if sim is not None and self._planned_horizons and hasattr(sim, "set_plan"):
            sim.set_plan(self._planned_horizons, self._planned_groups)
        state = build_state(raw, ticks, self.mask_mode, timers=timers, sim=sim)
        if len(self._eval_order) == self.n_skills and self._eval_order != tuple(range(self.n_skills)):
            ordered = [None] * self.n_skills
            for i in self._eval_order:
                ordered[i] = self.skills[i].run(state, self.step_budget)
            results = tuple(ordered)
        else:
            results = tuple(s.run(state, self.step_budget) for s in self.skills)
        mask = np.zeros(N_PRIMITIVE, dtype=bool)
        mask[list(state.get("legal_actions"))] = True
        return Resolution(self, mask, results)

    def training_metadata(self):
        """What a future PPO checkpoint should store to be tied to the exact skills and action mapping it trained with."""
        skills_meta = [{"skill_id": s, "version": v, "sha256": k.sha256, **(self.skill_provenance[i] if self.skill_provenance else {})}
                       for i, ((s, v), k) in enumerate(zip(self.skill_ids, self.skills))]
        meta = {"manifest_hash": self.manifest_hash, "action_space_size": self.size, "n_primitive": self.n_primitive,
                "mask_mode": self.mask_mode, "api_version": API_VERSION, "steps_per_selection": STEPS_PER_SELECTION,
                "skill_information": SKILL_INFORMATION,
                "action_map": [self.action_name(i) for i in range(self.size)],
                "skills": skills_meta}
        if self.tier:                                        # only experimental runs carry the key: earlier metadata is unchanged
            meta["tier"] = self.tier
        if self.needs_simulation:                            # only runs with predictive capabilities carry the key
            from skillforge.predictive import simulator as sim_mod
            meta["predictive"] = {"skills": [{"skill_id": s, "version": v, **k.settings} for (s, v), k in zip(self.skill_ids, self.skills)
                                             if getattr(k, "kind", "") == "predictive"],
                                  "max_sim_steps_per_decision": sim_mod.DEFAULT_MAX_SIM_STEPS, "simulator": "native snapshot of the live env, private env copy"}
        return meta
