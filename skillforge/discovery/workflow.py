"""The discovery loop. Deterministic Python owns control flow; the three LLM agents only produce text.

    curriculum agent  -> Objective (validated, thresholds clamped to config floors, duplicates re-asked)
    programmer agent  -> candidate source + metadata        (unreadable replies get bounded, targeted repair requests)
    validator + evaluator (skillforge.discovery.evaluator)  -> structured report; ONLY this decides acceptance
    critic agent      -> revision instructions from the report (advisory; cannot accept, reject or change criteria)
    programmer agent  -> revision, until accepted or the budgets below are spent
    library           -> register() re-checks the acceptance evidence; the attempt is logged either way

Refinement rounds: round 0 plus `max_revisions` revision rounds. Each round asks for `proposals_per_revision` independent
proposals (own seeds). A proposal whose code fingerprint (syntax tree without formatting, comments, docstrings) equals an
already evaluated candidate is NOT evaluated again; it is recorded as `duplicate` and re-asked up to `duplicate_retries`
times with a notice naming the version it repeats. After each round the critic reviews the round's best candidate. The best
candidate so far (evaluator ranking: accepted, furthest stage, development requirements met, gameplay survival, effect) is the
code the next revision starts from; a worse latest revision never replaces it. Every agent prompt carries a version table.
Seeds: generation_seed(seed, revision, proposal, duplicate retry, format attempt), recorded in run.json and per call.

Run directory (<library>/discovery/<run_id>/), all plain JSON/text:
    run.json            resolved config, effective per-agent LLM settings, provider/backend, evaluator version
    context.json        what the curriculum agent saw (baseline measurements, library history, research inputs)
    events.jsonl        time-ordered log of every step with durations
    llm_calls.json      every model call: role, model, digest, settings, the exact messages sent, the raw reply, the effective seed,
                        finish reason, timing, token counts, and how the reply parsed (parse.ok / problems / parsed)
    objectives/<n>/{objective.json, curriculum_response<k>.txt}
    candidates/<n>_v<k>/{candidate.json, skill.py, proposal.json, evaluation.json, critique.json, *_response<k>.txt}
                        one directory per programmer proposal; candidate.json has revision, proposal, outcome (rejected, accepted,
                        duplicate with duplicate_of, malformed_response), best_so_far; duplicates and unreadable replies have no
                        evaluation.json; critique.json is written for the reviewed candidate of each round, accepted or rejected
    result.json         outcome, termination reason, best candidate and the comparison metrics (malformed and duplicate proposals
                        are reported separately from structurally invalid code; formatting retries separately from revisions)

Hard limits: programmer calls <= (1 + max_revisions) * proposals_per_revision * (1 + duplicate_retries) * (1 + format_retries),
and <= max_programmer_calls when that is set. An unreadable reply never overwrites the evaluator or critic feedback.
Termination: accepted | rejected_budget_exhausted | rejected_abandoned (critic advised stopping) | rejected_malformed_responses
(no reply of a round could be read after the formatting retries) | no_valid_objective | aborted_llm_unavailable.
No path accepts a candidate without an accepted evaluator report."""
import dataclasses
import datetime
import hashlib
import json
import os
import time

import numpy as np

from skillforge.discovery import agents as agent_mod
from skillforge.discovery.config import ROOT, ROLES, DiscoveryConfigError, agent_settings, config_hash
from skillforge.discovery import knowledge as knowledge_mod
from skillforge.discovery import weakness
from skillforge.discovery.evaluator import EVALUATOR_VERSION, rank_key, summary_metrics
from skillforge.discovery.llm import LLMUnavailable, origin_for, public_settings
from skillforge.discovery.schemas import (NO_SOURCE, OUTPUT_SCHEMAS, SOURCE_ONLY_SCHEMA, SchemaError, extract_json, parse_critique,
                                          parse_objective, parse_proposal, strategic_objective_schema, vocabulary_for)
from skillforge import adapters
from skillforge.capability_kind import source_kind
from skillforge.skills.library import RegistrationError
from skillforge.skills.runtime import code_fingerprint, source_hash


class BackendError(RuntimeError):
    """The agent backend failed in a way that is not a malformed reply (treated like an unavailable model)."""


# Who reads a research-findings file (--research); recorded in run.json research_delivery.rule. Runs without that key predate the rule: there,
# a fixed objective or a catalogue meant that no agent read the file.
FINDINGS_DELIVERY = "findings-v1: curriculum when it runs; otherwise programmer and critic (critic only when called)"


def _tie_version(policy="abstain"):
    from skillforge.predictive import ties
    return ties.VERSIONS[policy]


def _pipeline_record(d):
    """What happened to generated code between the model's reply and the evaluator, with versions (run.json generation_pipeline; additive)."""
    from skillforge.discovery import none_guard
    from skillforge.skills import helpers, options, static_check
    return {"static_check": {"mode": d.get("static_check", "off"), "version": static_check.VERSION},
            "none_guard": {"enabled": bool(d.get("none_guard")), "version": none_guard.VERSION},
            "runtime_repair": bool(d.get("runtime_repair")), "parameter_declarations": d.get("parameter_declarations"),
            **({"degeneracy_repair": "degeneracy-repair-v1"} if d.get("degeneracy_repair") else {}),
            **({"tie_policy": {"policy": d["tie_policy"], "version": _tie_version(d["tie_policy"])}} if d.get("tie_policy", "lowest_id") != "lowest_id" else {}),
            "repair_budget": {"format_retries_per_reply": d["format_retries"],
                              "counted_in": "sampling_budget (independent search)" if d.get("search") == "independent" else "max_programmer_calls / the refine bound"},
            "option_semantics": options.VERSION,
            "builtins": helpers.BUILTINS_VERSION,
            "original_source_kept": "candidates/<id>/programmer_response<k>.txt (the model's exact reply); skill.py is the evaluated source"}


RETRY_SEED_STRIDE = 7919
# strides of the generation-seed schedule: format attempt, duplicate retry, proposal within a round, revision round (primes)
SEED_STRIDES = {"attempt": RETRY_SEED_STRIDE, "duplicate": 104729, "proposal": 1299709, "revision": 15485863}


def generation_seed(base, revision=0, proposal=0, duplicate=0, attempt=0):
    """Seed of one model call. All-zero coordinates give the configured seed, so the first call of a run is unchanged; every
    other (revision, proposal, duplicate retry, format attempt) combination gets its own fixed seed, so revisions and retries
    differ from each other yet a rerun repeats them exactly. The schedule is recorded in run.json."""
    if not (revision or proposal or duplicate or attempt):
        return int(base)
    s = SEED_STRIDES
    return (int(base) + s["attempt"] * attempt + s["duplicate"] * duplicate + s["proposal"] * proposal + s["revision"] * revision) % 2 ** 31


def retry_seed(base, attempt):
    """Seed of formatting attempt `attempt` (0 = the first call) of a first-round call: generation_seed(base, attempt=attempt)."""
    return generation_seed(base, attempt=attempt)


def _plain(obj):
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return obj.to_dict() if hasattr(obj, "to_dict") else obj


def _clip(text, n=2000):
    return text if len(text) <= n else text[:n] + "\n...(clipped)"


def _merge_text(base, new):
    """Targeted repair: the earlier reply's metadata plus the code the repair reply supplies."""
    return base + "\n" + new


def _merge_json(base, new):
    """Targeted repair in structured mode: earlier metadata, `source` from the repair reply. A repair reply that answers with a
    ```python block instead of JSON is merged as text, so either form of the code is accepted."""
    try:
        return json.dumps({**extract_json(base), **extract_json(new)})
    except SchemaError:
        return _merge_text(base, new)


def _attempt_of(call):
    meta = call.get("meta") or {}
    return meta.get("format_attempt", meta.get("attempt", 0))


def _general_metadata(capability_kind):
    """experiment_type (reactive_discovery | predictive_discovery), author, started, git state, python, platform, cpu_count: the same
    general fields training records in meta.json (skillforge.experiment_meta.general). Technical record only."""
    from skillforge import experiment_meta
    return experiment_meta.general(f"{capability_kind}_discovery")


def _dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)


def _text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def input_class(human_objective, research):
    """What the agents were given, as one of config.INPUT_CLASSES: a human objective (fixed or from the catalogue) and/or human research text
    (a research knowledge section or a research-findings file). Measured trajectory evidence is data about a policy, not human strategy, so it
    does not change the class (it is recorded separately)."""
    return {(False, False): "autonomous", (True, False): "human_objective", (False, True): "research_guided",
            (True, True): "human_objective_research_guided"}[(bool(human_objective), bool(research))]


def load_catalogue(directory):
    """[(file name, objective dict)] of an objective catalogue directory in file-name order (unreadable files are an error, never skipped)."""
    root = directory if os.path.isabs(directory) else os.path.join(ROOT, directory)
    out = []
    for name in sorted(n for n in os.listdir(root) if n.endswith(".json")):
        with open(os.path.join(root, name), encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"{directory}/{name} is not a JSON object")
        out.append((name, data))
    return out


class DiscoveryWorkflow:
    def __init__(self, cfg, library, backend, agents, evaluator, research=None, run_id=None):
        self.cfg, self.lib, self.backend, self.agents, self.evaluator = cfg, library, backend, agents, evaluator
        self.evidence = None
        if cfg["discovery"].get("evidence"):
            with open(cfg["discovery"]["evidence"], encoding="utf-8") as f:
                self.evidence = json.load(f)
        self.allowed = None                                 # scheduled (situation/metric) signatures for the current curriculum round
        self.origin, self.research = origin_for(agents.provider), research or {}      # from the provider in use, not from config
        self.objective_source, self.objective_error = "curriculum", None
        self.d = cfg["discovery"]
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = run_id or f"{stamp}-{config_hash(cfg)[:6]}"
        base = self.d["runs_dir"] or os.path.join(library.root, "discovery")
        self.run_dir = os.path.join(base, self.run_id)
        if os.path.exists(self.run_dir):
            raise FileExistsError(f"{self.run_dir} exists; discovery runs are never overwritten")
        self.t0, self.candidates, self.last_attempts = time.perf_counter(), [], 1
        self.normalized = {}                                # source sha256 -> what discovery.none_guard rewrote
        self.static_reports = {}                            # source sha256 -> static report (discovery.static_check; skillforge/skills/static_check.py)
        self.last_static_failure = False                    # the most recent parse failure was a static-check error (failure accounting)
        # Knowledge bundle (discovery.knowledge): K0 = the original prompts and the frozen original API text, K1/K2 = the sectioned bundles.
        self.kb = knowledge_mod.load(cfg, self.evidence)
        if cfg["discovery"]["parameter_declarations"] == "required" and not (not self.kb.legacy and self.kb.tail_sections("programmer")):
            raise ValueError("discovery.parameter_declarations = required needs a knowledge bundle that states the requirement in the programmer prompt (K1R); "
                             f"{self.kb.name} does not, so the model would be rejected for something it was never told")
        self.adapter = adapters.get(cfg["discovery"]["environment"])
        self.doc = self.kb.legacy_api() if self.kb.legacy else self.adapter.api_doc()
        if hasattr(backend, "specs"):
            backend.specs = self.kb.role_specs()

    # -- predictive capabilities (discovery.capability_kind = "predictive"): the programmer writes a scoring function, the skeleton is added here
    @property
    def predictive(self):
        return self.d.get("capability_kind") == "predictive"

    def _parse_proposal(self, text):
        """parse_proposal, then (predictive runs) compose the scoring function into the complete capability source. A reply that cannot be
        composed is an unreadable reply (targeted repair, same budget), never a behavioural revision."""
        self.last_static_failure = False
        proposal = parse_proposal(text)
        if self.predictive:
            from skillforge.predictive.language import ComposeError, compose
            from skillforge.predictive import ties
            try:
                proposal = dataclasses.replace(proposal, source=compose(proposal.source))
            except ComposeError as e:
                raise SchemaError(["predictive capability: " + p for p in e.problems])
            # discovery.tie_policy: the skeleton's tie rule (the model writes only applies/score; the skeleton is the system's, so is its tie rule)
            proposal = dataclasses.replace(proposal, source=ties.apply_policy(proposal.source, self.d.get("tie_policy", ties.DEFAULT_POLICY)))
        report = self._static_check(proposal.source)          # on the model's code (after composition, before any normalization)
        guarded = self._none_guard(proposal)
        if report is not None:
            self.static_reports[source_hash(guarded.source)] = report
            if self.d.get("static_check") == "repair" and report["errors"]:
                from skillforge.skills.static_check import repair_lines
                self.last_static_failure = True
                raise SchemaError(["static check: " + m for m in repair_lines(report)])
        return guarded

    def _static_check(self, source):
        """discovery.static_check: the static report of the model's code (skillforge/skills/static_check.py), or None when off."""
        if self.d.get("static_check", "off") == "off":
            return None
        from skillforge.discovery.schemas import all_metric_names
        from skillforge.skills import static_check
        ids = [s.id for role in ("programmer", "critic") for s in (self.kb.sections(role) + self.kb.tail_sections(role))] if not self.kb.legacy else []
        hidden = static_check.PLAIN_OUTCOME_HIDDEN if any(i.endswith("plain outcomes") for i in ids) else ()
        return static_check.check(source, all_metric_names(), predictive=self.predictive, hidden_fields=hidden)

    def static_of(self, source):
        """{"static_check": report} for a source this run checked, else {}."""
        rec = self.static_reports.get(source_hash(source)) if source else None
        return {"static_check": rec} if rec else {}

    def _none_guard(self, proposal):
        """discovery.none_guard: the deterministic guard of skillforge.discovery.none_guard. Remembers, by the hash of the guarded source, what was
        rewritten, for candidate.json and the registered provenance (source_normalization)."""
        if not self.d.get("none_guard"):
            return proposal
        from skillforge.discovery import none_guard
        guarded, n = none_guard.guard(proposal.source)
        if not n:
            return proposal
        self.normalized[source_hash(guarded)] = {"version": none_guard.VERSION, "none_guard": n, "llm_source_sha256": source_hash(proposal.source)}
        return dataclasses.replace(proposal, source=guarded)

    def normalization_of(self, source):
        """{"source_normalization": ...} for a source the guard produced, else {} (nothing recorded for unchanged code); plus {"tie_policy": ...} for a
        predictive source with the tie-abstain skeleton (discovery.tie_policy = abstain). Both go to candidate.json and the registered provenance."""
        rec = self.normalized.get(source_hash(source)) if source else None
        if rec is None and self.normalized:                 # e.g. a parameter-optimised variant of guarded code: same guard, other PARAM_* values
            from skillforge.discovery import none_guard
            if none_guard.contains_guard(source):
                rec = {"version": none_guard.VERSION, "derived_from_guarded_source": True}
        from skillforge.predictive import ties
        return {**({"source_normalization": rec} if rec else {}), **(ties.record_of(source) if self.predictive else {})}

    def _shown_source(self, source):
        """The code a programmer sees as its previous version (predictive runs: without the marker and the standard skeleton)."""
        if not self.predictive or source is None:
            return source
        from skillforge.predictive.language import scoring_part
        return scoring_part(source)

    # -- logging
    def log(self, kind, **data):
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "events.jsonl"), "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"t": round(time.perf_counter() - self.t0, 3), "kind": kind, **data}, sort_keys=True, default=str) + "\n")

    def _flush_calls(self):
        _dump(os.path.join(self.run_dir, "llm_calls.json"), self.agents.recorder.calls)

    # -- agent calls with bounded, targeted formatting retries
    def _schema(self, role):
        if not self.d["structured_output"]:
            return None
        if role == "curriculum" and vocabulary_for(self.cfg) is not None:
            return strategic_objective_schema(vocabulary_for(self.cfg))
        return OUTPUT_SCHEMAS[role]

    def _annotate(self, call_count_before, **fields):
        """Attach how a reply parsed to the call record it came from (the call recorder keeps the exact prompt and raw reply
        and persists the annotation incrementally to llm_calls.jsonl)."""
        return self.agents.recorder.annotate(call_count_before, **fields)

    def _repair(self, role, reply, problems):
        """What to say after an unreadable reply: (format_problem text, base text to merge the next reply into or None, merge function,
        schema for the next call). Only the shape of the reply is discussed here; behavioural feedback stays in the base prompt."""
        if role == "programmer" and problems == [NO_SOURCE]:           # metadata is fine, only the code is missing: ask for just the code
            if self.d["structured_output"]:
                return ('Your previous reply was a JSON object with usable metadata but no non-empty "source". Reply with ONE JSON object with the single '
                        'key "source": the complete Python code that defines `def skill(state):`, as one JSON string. Your metadata is kept.',
                        reply, _merge_json, SOURCE_ONLY_SCHEMA)
            return ("Your previous reply had the metadata but no ```python code block. Reply with ONLY one ```python block that defines "
                    "`def skill(state):` and implements the behaviour you described. Your metadata is kept.", reply, _merge_text, None)
        if role == "programmer" and problems and all(p.startswith("runtime error:") for p in problems):
            what = "\n".join("- " + p[len("runtime error:"):].strip() for p in problems)
            return (f"Your previous reply was readable, but its code raised a runtime error on a development state:\n{what}\nYour previous reply was:\n{_clip(reply)}\n"
                    "Reply again with the complete JSON object (same keys). Fix the cause of the error (for example test helpers that can return None before "
                    "comparing them, and use only documented fields); keep your strategy unless the error requires otherwise.",
                    None, None, self._schema(role))
        if role == "programmer" and problems and all(p.startswith("static check:") for p in problems):
            what = "\n".join("- " + p[len("static check:"):].strip() for p in problems)
            return (f"Your previous reply was readable, but a static check of its code against the documented API found mistakes that fail when the code runs "
                    f"(lines marked (risk) fail only in some states):\n{what}\nYour previous reply was:\n{_clip(reply)}\n"
                    "Reply again with the complete JSON object (same keys). Fix each listed expression using only documented names and fields; keep your strategy "
                    "unless a fix requires otherwise.", None, None, self._schema(role))
        if role == "programmer" and problems and all(p.startswith("parameter declaration:") for p in problems):
            what = "\n".join("- " + p[len("parameter declaration:"):].strip() for p in problems)
            return (f"Your previous reply was readable, but its tunable-parameter declaration was rejected:\n{what}\nYour previous reply was:\n{_clip(reply)}\n"
                    "Reply again with the complete JSON object (same keys). Change what the declaration needs; keep the rest of your skill unless the declaration requires otherwise.",
                    None, None, self._schema(role))
        return (f"Your previous reply could not be read: {'; '.join(problems)[:600]}\nYour previous reply was:\n{_clip(reply)}\n"
                "Reply again in the required format.", None, None, self._schema(role))

    def _ask(self, role, build_prompt, parse, save_prefix, meta, seed_of=None, max_attempts=None):
        """One agent step. build_prompt(format_problem) gives the prompt (format_problem None on the first call; the behavioural content
        is identical on every call). At most 1 + format_retries calls, each with its own recorded seed (retry_seed). Returns the parsed
        reply; raises SchemaError (with .attempts) when none could be read."""
        base_seed, schema = self.agents.settings[role]["seed"], self._schema(role)
        format_problem, merge_base, merge, problems = None, None, None, []
        max_tokens = self.agents.settings[role]["max_tokens"]
        total = self.d["format_retries"] + 1
        if max_attempts is not None:
            total = max(1, min(total, max_attempts))     # an overall call budget can shorten the retries, never extend them
        for attempt in range(total):
            seed = seed_of(attempt) if seed_of else retry_seed(base_seed, attempt)
            before = len(self.agents.recorder.calls)
            text = self.backend.run(role, build_prompt(format_problem), dict(meta, format_attempt=attempt, seed=seed),
                                    {"seed": seed, "schema": schema})
            _text(f"{save_prefix}_response{attempt}.txt", text)
            reply = merge(merge_base, text) if merge else text
            try:
                result = parse(reply)
            except SchemaError as e:
                problems = list(e.problems)
                call = self._annotate(before)
                if call is not None and call.get("finish_reason") == "length":
                    problems.insert(0, f"the reply was cut off at the {max_tokens}-token limit; make it shorter")
                self._annotate(before, ok=False, problems=problems)
                self.log("malformed_response", role=role, attempt=attempt, problems=problems[:6], seed=seed, **meta)
                format_problem, merge_base, merge, schema = self._repair(role, reply, problems)
                continue
            self._annotate(before, ok=True, parsed=_plain(result), problems=[])
            self.last_attempts = attempt + 1
            return result
        err = SchemaError([f"{role} gave no readable reply after {total} attempts: {'; '.join(problems)[:600]}"])
        err.attempts = total
        raise err

    # -- run
    def run(self, fixed_objective=None):
        catalogue = self.d["objective_policy"] == "catalogue" and not fixed_objective
        self.input_class = input_class(bool(fixed_objective) or catalogue, self.kb.research or bool(self.research))
        required = self.d.get("require_input_class") or ""
        if required and required != self.input_class:                 # the firewall of an experiment arm: refused before anything runs or is written
            raise DiscoveryConfigError(f"discovery.require_input_class = {required!r} but this run is {self.input_class!r} (knowledge {self.kb.name}"
                                       f"{', research sections' if self.kb.research else ''}{', a research-findings file' if self.research else ''}"
                                       f"{', a human objective' if fixed_objective or catalogue else ''})")
        self.knowledge_sources = sorted(set(self.kb.knowledge_sources()) | ({"research-findings-file"} if self.research else set()))
        # Who reads the research-findings file (--research). Rule (FINDINGS_DELIVERY): the curriculum agent when it runs, unchanged; when a fixed
        # objective or a catalogue skips it, the programmer and the critic (when the critic is called). Before this rule a skipped curriculum meant
        # no agent read the file (runs recorded without `research_delivery`). Research SECTIONS of a K3R/KP3R bundle are a separate channel.
        skipped = bool(fixed_objective or catalogue)
        self.findings_text = agent_mod.findings_block(self.research) if (self.research and skipped) else None
        self.findings_delivered_to = ([] if not self.research else ["curriculum"] if not skipped else
                                      [r for r in ("programmer", "critic") if self.findings_text and not (r == "critic" and self.d["critic_mode"] == "none")])
        self.catalogue_skipped = []
        self.catalogue_queue = self._catalogue_queue() if catalogue else None
        self.catalogue_id = None
        os.makedirs(self.run_dir, exist_ok=True)
        self.agents.recorder.attach(os.path.join(self.run_dir, "llm_calls.jsonl"))
        self.objective_source = "fixed" if fixed_objective else "catalogue" if catalogue else "curriculum"
        settings = {r: agent_settings(self.cfg, r) for r in ROLES}
        _dump(os.path.join(self.run_dir, "run.json"), {
            "run_id": self.run_id, "origin": self.origin, "provider": self.agents.provider.name, "backend": self.backend.name,
            "objective_source": self.objective_source, "evaluator_version": EVALUATOR_VERSION,
            "config": self.cfg, "config_hash": config_hash(self.cfg), "agents": {r: public_settings(s) for r, s in settings.items()},
            "structured_output": self.d["structured_output"],
            "retry_seeds": {r: [retry_seed(s["seed"], k) for k in range(max(self.d["format_retries"], self.d["objective_retries"]) + 1)]
                            for r, s in settings.items()},
            "seed_schedule": {"formula": "generation_seed(seed, revision, proposal, duplicate, attempt) = (seed + sum(stride * coordinate)) mod 2^31; "
                                         "all-zero coordinates keep the configured seed", "strides": SEED_STRIDES,
                              "programmer_first_call_per_round": [generation_seed(settings["programmer"]["seed"], revision=r)
                                                                   for r in range(1 + self.d["max_revisions"])]},
            "budgets": {k: self.d[k] for k in ("max_revisions", "proposals_per_revision", "duplicate_retries", "format_retries", "max_programmer_calls")},
            # additive: how generated code was checked, repaired and normalized before evaluation (versions), and the call budgets that bound repairs
            "generation_pipeline": _pipeline_record(self.d),
            "knowledge": self.kb.record(), "environment": self.adapter.name, "search": self.d["search"], "parameter_declarations": self.d["parameter_declarations"],
            "library": os.path.abspath(self.lib.root), "library_skills_at_start": [e["skill_id"] for e in self.lib.skills()],
            "input_class": self.input_class, "knowledge_sources": self.knowledge_sources, "research_inputs": bool(self.research),
            "research_delivery": {"rule": FINDINGS_DELIVERY, "findings_file_given": bool(self.research), "findings_file_read_by": self.findings_delivered_to,
                                  "findings_block_sha256": hashlib.sha256(self.findings_text.encode("utf-8")).hexdigest() if self.findings_text else None,
                                  # roles that are actually called: the curriculum is skipped for a fixed objective or a catalogue, the critic when critic_mode = none
                                  "bundle_research_sections_to": [r for r in ROLES if self.kb.research
                                                                  and not (r == "curriculum" and (fixed_objective or catalogue))
                                                                  and not (r == "critic" and self.d["critic_mode"] == "none")]},
            "objective_catalogue": ({"directory": self.d["objective_catalogue"], "queued": [n for n, _ in self.catalogue_queue],
                                     "skipped": self.catalogue_skipped} if self.catalogue_queue is not None else None),
            "note": "origin 'mock' means every model reply was scripted; such skills are not discoveries" if self.origin == "mock" else "",
            # the general fields every SkillForge run records, same keys as training meta.json (docs/lab-interface.md, Metadata contract); additive
            **_general_metadata(self.d.get("capability_kind", "reactive"))})
        _dump(os.path.join(self.run_dir, "knowledge.json"), self.kb.record())
        for role, est, budget in self.kb.budget_report():
            self.log("knowledge_over_budget", role=role, est_tokens=est, budget_tokens=budget)
        results, status = [], "no_valid_objective"
        try:
            context = {"baseline": self.evaluator.baseline_report(), "library": self.lib.history_summary(), "research_inputs": self.research}
            self._add_evidence(context)
            _dump(os.path.join(self.run_dir, "context.json"), context)
            n_objectives = 1 if fixed_objective else self.d["max_objectives"]          # a fixed objective is pursued once
            if self.catalogue_queue is not None:                                       # the catalogue's not-yet-exhausted objectives, in order
                n_objectives = max(1, min(n_objectives, len(self.catalogue_queue)))
            for i in range(n_objectives):
                r = self._discover_one(i, fixed_objective)
                results.append(r)
                status = r["status"]
                if status in ("aborted_llm_unavailable", "no_valid_objective"):
                    break
                context["library"] = self.lib.history_summary()
        finally:
            self._flush_calls()
        summary = self._summary(results, status)
        _dump(os.path.join(self.run_dir, "result.json"), summary)
        self.log("finished", status=status)
        return summary

    def _discover_one(self, index, fixed):
        odir = os.path.join(self.run_dir, "objectives", str(index))
        try:
            objective = self._objective(index, fixed, odir)
        except LLMUnavailable as e:
            return self._abort(index, None, str(e))
        except BackendError as e:
            return self._abort(index, None, str(e))
        if objective is None:
            self.log("no_valid_objective", index=index, reason=self.objective_error)
            return {"index": index, "status": "no_valid_objective", "objective": None, "candidates": [],
                    "reason": self.objective_error or "the curriculum agent gave no valid objective"}
        _dump(os.path.join(odir, "objective.json"), objective.to_dict())
        self.log("objective", index=index, source=self.objective_source, **objective.to_dict())
        if self.d["search"] == "independent":
            from skillforge.discovery.sampling import run_independent
            return run_independent(self, index, objective)
        return self._refine(index, objective)

    def _abort(self, index, objective, message):
        self.log("aborted", index=index, reason=message)
        return {"index": index, "status": "aborted_llm_unavailable", "objective": objective.to_dict() if objective else None,
                "reason": message, "candidates": [c for c in self.candidates if c["objective_index"] == index]}

    # -- objective
    def _objective(self, index, fixed, odir):
        acc = self.cfg["acceptance"]
        if self.catalogue_queue is not None:
            if index >= len(self.catalogue_queue):
                self.objective_error = ("every objective of the catalogue is already covered or exhausted in this library: "
                                        + "; ".join(f"{n}: {why}" for n, why in self.catalogue_skipped))
                return None
            name, entry = self.catalogue_queue[index]
            self.catalogue_id = (entry.get("catalogue") or {}).get("id") or name
            _dump(os.path.join(odir, "catalogue_entry.json"), {"file": name, **entry})
            return parse_objective(json.dumps(entry), acc, vocabulary_for(self.cfg))
        if fixed:
            try:
                return parse_objective(json.dumps(fixed), acc, vocabulary_for(self.cfg))
            except (SchemaError, TypeError, ValueError) as e:
                self.objective_error = "invalid fixed objective: " + "; ".join(getattr(e, "problems", [str(e)]))
                return None
        history = self.lib.history_summary()
        context = {"baseline": self.evaluator.baseline_report(), "library": history, "research_inputs": self.research}
        self._add_evidence(context)
        error, base_seed = None, self.agents.settings["curriculum"]["seed"]
        for attempt in range(self.d["objective_retries"] + 1):
            seed, before = retry_seed(base_seed, attempt), len(self.agents.recorder.calls)
            prompt = (agent_mod.curriculum_prompt(context, acc, error) if self.kb.legacy
                      else agent_mod.curriculum_prompt_kb(self.kb, context, acc, error))
            text = self.backend.run("curriculum", prompt,
                                    {"objective_index": index, "attempt": attempt, "seed": seed}, {"seed": seed, "schema": self._schema("curriculum")})
            _text(os.path.join(odir, f"curriculum_response{attempt}.txt"), text)
            try:
                obj = parse_objective(text, acc, vocabulary_for(self.cfg))
            except SchemaError as e:
                error = "; ".join(e.problems)[:500]
                self._annotate(before, ok=False, problems=e.problems)
                self.log("malformed_response", role="curriculum", attempt=attempt, problems=e.problems[:6], seed=seed)
                continue
            dup = self._duplicate(obj)
            if dup:
                error = dup
                self._annotate(before, ok=True, parsed=obj.to_dict(), problems=[], rejected_as_duplicate=dup)
                self.log("duplicate_objective", name=obj.name, signature=obj.signature, reason=dup)
                continue
            self._annotate(before, ok=True, parsed=obj.to_dict(), problems=[])
            return obj
        return None

    def _catalogue_queue(self):
        """The catalogue objectives this run pursues: valid, and not already covered or exhausted in the library (the same rule as for
        curriculum objectives). Invalid entries stop the run before it starts; covered ones are recorded in run.json as skipped."""
        queue, self.catalogue_skipped = [], []
        for name, entry in load_catalogue(self.d["objective_catalogue"]):
            try:
                obj = parse_objective(json.dumps(entry), self.cfg["acceptance"], vocabulary_for(self.cfg))
            except SchemaError as e:
                raise DiscoveryConfigError(f"objective catalogue {name}: " + "; ".join(e.problems))
            why = self._duplicate(obj)
            if why:
                self.catalogue_skipped.append((name, why))
            else:
                queue.append((name, entry))
        return queue

    def _add_evidence(self, context):
        """Trajectory evidence for the curriculum, and (objective_policy = evidence) the scheduled pairs it may choose from."""
        self.allowed = None
        if not self.evidence:
            return
        d = self.d
        ranked = weakness.rank_objectives(self.evidence, self.lib.attempts(), [e["signature"] for e in self.lib.skills()])
        ranked = [r for r in ranked if r["attempts"] < d["max_attempts_per_signature"]][:d["explore_top_k"]]
        if d["objective_policy"] == "evidence":
            self.allowed = {f"{r['situation']}/{r['metric']}" for r in ranked}
        context["trajectory_evidence"] = weakness.compact(self.evidence, ranked if d["objective_policy"] == "evidence" else None)
        if d["objective_policy"] != "evidence" and vocabulary_for(self.cfg) is None:
            # (the ranking is over the original one-step metrics; a strategic run gets the measured evidence without those suggestions)
            context["trajectory_evidence"]["suggested_objectives"] = [{k: r[k] for k in ("situation", "metric", "why", "attempts")} for r in ranked]

    def _evidence_text(self, seed):
        """Contrastive examples for one proposal; the seed picks a different subset for each proposal."""
        if not self.evidence or not self.d["evidence_examples"]:
            return None
        return weakness.render_examples(self.evidence, self.d["evidence_examples"], np.random.default_rng(seed)) or None

    def _diversity_note(self, by_behaviour):
        """Behaviours already evaluated (one line per distinct fingerprint), so a revision can decide something different, not rewrite the same thing."""
        if not by_behaviour:
            return ""
        names = ("keep going", "up", "down", "left", "right")
        lines = []
        for fp, e in by_behaviour.items():
            dev = e["report"]["stages"].get("dev") or {}
            h = dev.get("action_hist") or [0] * 5
            n = sum(h) or 1
            lines.append(f"- v{e['version']}: acts in {dev.get('usable_in_situation', 0)} of {dev.get('situation_states', 0)} situation states; actions it chose: "
                         + ", ".join(f"{names[i]} {h[i] / n:.0%}" for i in range(5) if h[i]))
        return ("Behaviours already evaluated (different code with the same decisions counts as the same behaviour; a new version helps only if it decides "
                "differently in some states):\n" + "\n".join(lines))

    def _duplicate(self, obj):
        sig = obj.signature
        if self.allowed is not None and sig not in self.allowed:
            return f"{sig} is not one of the scheduled objectives this round ({sorted(self.allowed)}); choose one of them."
        refined = (self.d.get("refine_from") or "").split("@v")[0]            # a refinement run pursues the refined capability's own signature
        if any(e["signature"] == sig and e["skill_id"] != refined for e in self.lib.skills()):
            return f"an accepted skill already covers {sig}; choose a different situation/metric pair."
        tried = sum(a.get("signature") == sig for a in self.lib.attempts())
        if tried >= self.d["max_attempts_per_signature"]:
            return f"{sig} was already attempted {tried} time(s) without acceptance; choose a different situation/metric pair."
        return None

    # -- candidate refinement
    def _comparison(self, evaluated, best):
        """Version-by-version table from agent-visible report summaries (development numbers, pass/fail only)."""
        rows = evaluated[-6:] if best in evaluated[-6:] else [best] + evaluated[-5:]
        f = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        lines = []
        for e in rows:
            m = e["summary"]
            sel = (f"; selective: benefit {m['selective_benefit_states']}, harm {m['selective_harm_states']} of {m['selective_branched']} states, "
                   f"mean score change {f(m['selective_mean_score_delta'])}") if m["selective_branched"] else ""
            game = (f"; gameplay survival ratio {f(m['gameplay_survival_ratio'])}, score ratio {f(m['gameplay_score_ratio'])}, "
                    f"skill acted on {f(m['gameplay_skill_usage'])} of steps") if m["gameplay_survival_ratio"] is not None else ""
            fails = [x for x in m["failed"] if not x.startswith("heldout")]
            hid = [x for x in m["failed"] if x.startswith("heldout")]
            lines.append(f"- v{e['version']} (revision {e['revision']}){' BEST' if e is best else ''}: reached stage {m['last_stage']}; "
                         f"{m['requirements_met']}/{m['requirements_checked']} development requirements met; "
                         f"FAIL: {', '.join(fails) or 'none'}{(' (held-out: ' + ', '.join(hid) + ')') if hid else ''}; coverage {f(m['dev_coverage'])}, "
                         f"effect {f(m['dev_mean_effect'])}{game}{sel}")
        return "\n".join(lines)

    def _duplicate_notice(self, entry):
        m = entry["summary"]
        fails = ", ".join(x for x in m["failed"] if not x.startswith("heldout")) or "none visible"
        return (f"Your code is identical (ignoring formatting, comments and docstrings) to version v{entry['version']}, which was already "
                f"evaluated and rejected (reached {m['last_stage']}; failed: {fails}). Evaluating it again would give exactly the same result, "
                "so it was not evaluated. Write a different implementation that changes the behaviour behind the FAIL requirements.")

    def _programmer_prompt(self, objective, doc, lib_summary, prev_src, feedback, fp, label, comparison, notice, ev_text):
        if self.kb.legacy:
            return agent_mod.programmer_prompt(objective, doc, lib_summary, prev_src, feedback, fp, structured=self.d["structured_output"],
                                               previous_label=label, comparison=comparison, notice=notice, evidence=ev_text, findings=self._findings("programmer"))
        return agent_mod.programmer_prompt_kb(self.kb, objective, lib_summary, prev_src, feedback, fp, structured=self.d["structured_output"],
                                              previous_label=label, comparison=comparison, notice=notice, evidence=ev_text, findings=self._findings("programmer"))

    def _findings(self, role):
        """The research-findings section for this role, or None (see FINDINGS_DELIVERY)."""
        return self.findings_text if role in getattr(self, "findings_delivered_to", ()) else None

    def _critic_prompt(self, objective, source, evaluation_feedback, history, fp, comparison):
        if self.kb.legacy:
            return agent_mod.critic_prompt(objective, source, evaluation_feedback, history, fp, api_doc=self.doc, comparison=comparison,
                                           findings=self._findings("critic"))
        return agent_mod.critic_prompt_kb(self.kb, objective, source, evaluation_feedback, history, fp, comparison, findings=self._findings("critic"))

    def _compose_feedback(self, best, target, critique):
        notes = []
        if target.get("behaviour_duplicate_of"):
            notes.append(f"Version v{target['version']} chooses exactly the same action (or None) as v{target['behaviour_duplicate_of']} in every one of the "
                         f"{target['report']['stages']['dev']['states']} development states, although its code is different, so it behaves and scores the same. "
                         "Changing how the code is written does not help: change WHAT the skill decides in some states.")
        text = self._compose_feedback_body(best, target, critique)
        return ("\n".join(notes) + "\n\n" + text) if notes else text

    def _compose_feedback_body(self, best, target, critique):
        """Behavioural feedback for the next round: the best version's evaluator report, and the critic's advice on the round's
        reviewed version. When that version is worse than the best one, say so and show its code."""
        parts = []
        if target is not best:
            parts.append(f"The latest reviewed version v{target['version']} did not improve on the best version v{best['version']}. "
                         f"Revise starting from the best version shown above.\nLatest version v{target['version']} code:\n```python\n"
                         + target["source"].strip() + "\n```")
            parts.append(f"Evaluator report for the best version v{best['version']}:\n" + best["report"]["feedback"])
        else:
            parts.append(best["report"]["feedback"])
        if critique:
            label = (f"Critic feedback (on v{target['version']}):" if self.kb.legacy else
                     f"Critic's interpretation (on v{target['version']}; an opinion, the evaluator's measurements above decide):")
            parts.append(label + "\n" + critique.summary + "\n" + "\n".join("- " + i for i in critique.instructions))
        return "\n\n".join(parts)

    def _refine(self, index, objective):
        d = self.d
        rounds, per_round, dup_max = 1 + d["max_revisions"], d["proposals_per_revision"], d["duplicate_retries"]
        bound = rounds * per_round * (1 + dup_max) * (1 + d["format_retries"])
        cap = min(bound, d["max_programmer_calls"]) if d["max_programmer_calls"] else bound
        doc, lib_summary = self.doc, self.lib.history_summary()["accepted_skills"]
        if hasattr(self.evaluator, "set_known_skills"):
            self.evaluator.set_known_skills([(e["skill_id"], self.lib.get(e["skill_id"])[1]) for e in self.lib.skills()])
        evaluated, by_fp, history, best = [], {}, [], None
        by_behaviour = {}                                # behaviour fingerprint -> first entry that showed it (see evaluator.behaviour_fingerprint)
        feedback, comparison, pending_notice = None, None, None
        status, reason, accepted_record, stop = "rejected_budget_exhausted", "revision budget spent", None, False
        call0, n = len(self.agents.recorder.calls), 0
        prog_seed = self.agents.settings["programmer"]["seed"]
        prog_calls = lambda: sum(1 for c in self.agents.recorder.calls[call0:] if c["role"] == "programmer")
        for rnd in range(rounds):
            round_evaluated, round_malformed = [], 0
            for k in range(per_round):
                notice = pending_notice
                for dup in range(dup_max + 1):
                    remaining = cap - prog_calls()
                    if remaining <= 0:
                        status, reason, stop = "rejected_budget_exhausted", f"programmer call budget ({cap}) spent", True
                        break
                    n += 1
                    cid = f"{index}_v{n}"
                    cdir = os.path.join(self.run_dir, "candidates", cid)
                    cand = {"candidate_id": cid, "objective_index": index, "version": n, "revision": rnd, "proposal": k,
                            "duplicate_attempt": dup, "outcome": None, "sha256": None}
                    self.candidates.append(cand)
                    prev_src = self._shown_source(best["source"]) if best else None
                    label = (f"Best version so far (v{best['version']}, reached {best['report']['last_stage']})" if best else "Your previous version")
                    ev_text = self._evidence_text(generation_seed(prog_seed, rnd, k, dup, 0))
                    build = (lambda fp, prev_src=prev_src, label=label, notice=notice, feedback=feedback, comparison=comparison, ev_text=ev_text:
                             self._programmer_prompt(objective, doc, lib_summary, prev_src, feedback, fp, label, comparison, notice, ev_text))
                    seed_of = lambda a, rnd=rnd, k=k, dup=dup: generation_seed(prog_seed, rnd, k, dup, a)
                    gen_t = time.perf_counter()
                    try:
                        proposal = self._ask("programmer", build, self._parse_proposal, os.path.join(cdir, "programmer"),
                                             {"candidate": cid, "revision": rnd, "proposal": k, "duplicate_attempt": dup}, seed_of,
                                             max_attempts=remaining)
                        cand["generation_s"] = round(time.perf_counter() - gen_t, 3)
                        cand["format_retries_used"] = self.last_attempts - 1
                    except SchemaError as e:
                        cand.update(outcome="malformed_response", problems=e.problems, generation_s=round(time.perf_counter() - gen_t, 3),
                                    format_retries_used=getattr(e, "attempts", 1) - 1)
                        _dump(os.path.join(cdir, "candidate.json"), cand)
                        self.log("unreadable_revision", candidate=cid, revision=rnd, problems=e.problems[:4])
                        round_malformed += 1
                        break
                    except (LLMUnavailable, BackendError) as e:
                        cand["outcome"] = "aborted"
                        _dump(os.path.join(cdir, "candidate.json"), cand)
                        return self._abort(index, objective, str(e))
                    _text(os.path.join(cdir, "skill.py"), proposal.source)
                    _dump(os.path.join(cdir, "proposal.json"), {"name": proposal.name, "description": proposal.description,
                                                                 "applicability": proposal.applicability, "notes": proposal.notes})
                    fp = code_fingerprint(proposal.source)
                    cand.update(sha256=source_hash(proposal.source), capability_kind=source_kind(proposal.source), fingerprint=fp, **self.normalization_of(proposal.source), **self.static_of(proposal.source))
                    if fp in by_fp:                     # identical code under identical conditions: never evaluated twice
                        prev = by_fp[fp]
                        cand.update(outcome="duplicate", duplicate_of=prev["cid"])
                        _dump(os.path.join(cdir, "candidate.json"), cand)
                        self.log("duplicate_candidate", candidate=cid, duplicate_of=prev["cid"], revision=rnd)
                        notice = self._duplicate_notice(prev)
                        continue
                    t = time.perf_counter()
                    report = self.evaluator.evaluate(proposal.source, objective, n, cid)
                    cand["evaluation_s"] = round(time.perf_counter() - t, 3)
                    _dump(os.path.join(cdir, "evaluation.json"), report)
                    cand.update(outcome=report["status"], failed_requirements=report["failed_requirements"], last_stage=report["last_stage"])
                    self.log("evaluated", candidate=cid, status=report["status"], last_stage=report["last_stage"], revision=rnd,
                             failed=report["failed_requirements"][:8], sha256=cand["sha256"][:12])
                    entry = {"cid": cid, "version": n, "revision": rnd, "source": proposal.source, "proposal": proposal, "report": report,
                             "summary": summary_metrics(report), "cdir": cdir, "cand": cand}
                    bfp = report.get("behaviour_fingerprint")
                    cand["behaviour_fingerprint"] = bfp
                    if bfp and bfp in by_behaviour:
                        entry["behaviour_duplicate_of"] = by_behaviour[bfp]["version"]
                        cand["behaviour_duplicate_of"] = by_behaviour[bfp]["cid"]
                        self.log("behaviour_duplicate", candidate=cid, duplicate_of=by_behaviour[bfp]["cid"], revision=rnd)
                    elif bfp:
                        by_behaviour[bfp] = entry
                    evaluated.append(entry)
                    by_fp[fp] = entry
                    round_evaluated.append(entry)
                    history.append({"version": n, "revision": rnd, "sha256": cand["sha256"][:12], "status": report["status"],
                                    "last_stage": report["last_stage"], "failed": report["failed_requirements"][:6]})
                    if best is None or rank_key(report) > rank_key(best["report"]):
                        best = entry
                    cand["best_so_far"] = best["cid"]
                    _dump(os.path.join(cdir, "candidate.json"), cand)
                    if report["accepted"]:
                        self._advisory_critique(objective, proposal.source, report, history, cdir, cid, self._comparison(evaluated, best), rnd)
                        try:
                            accepted_record = self._register(objective, proposal, report, history, call0)
                        except RegistrationError as e:       # should be unreachable: the report was accepted
                            cand["outcome"] = "registration_refused"
                            status, reason = "rejected_registration_refused", str(e)
                        else:
                            cand["skill_id"] = accepted_record["skill_id"]
                            status, reason = "accepted", f"accepted as {accepted_record['skill_id']} v{accepted_record['version']}"
                        _dump(os.path.join(cdir, "candidate.json"), cand)
                        stop = True
                    elif report.get("screened"):          # passed every development stage of a screening run: confirmation is a separate step
                        status, reason, stop = "screened", "passed every development stage; confirmation on fresh seeds is pending (not registered)", True
                        cand["screened"] = True
                        _dump(os.path.join(cdir, "candidate.json"), cand)
                    break
                pending_notice = notice if not round_evaluated else None
                if stop:
                    break
            if stop:
                break
            if not round_evaluated:
                if round_malformed and not any(c.get("outcome") == "duplicate" for c in self.candidates
                                               if c["objective_index"] == index and c["revision"] == rnd):
                    status = "rejected_malformed_responses"
                    reason = (f"revision {rnd}: no programmer reply could be read after {d['format_retries'] + 1} attempts each "
                              "(formatting retries are separate from revisions)")
                    break
                continue                                 # only duplicates: the notice travels to the next round
            if rnd == rounds - 1:
                break
            target = max(round_evaluated, key=lambda e: rank_key(e["report"]))
            comparison = self._comparison(evaluated, best)
            try:
                critique = self._critique(objective, target["source"], target["report"], history, target["cdir"], target["cid"], comparison, rnd)
            except (LLMUnavailable, BackendError) as e:
                return self._abort(index, objective, str(e))
            target["cand"]["critic_verdict"] = critique.verdict if critique else None
            _dump(os.path.join(target["cdir"], "candidate.json"), target["cand"])
            feedback = self._compose_feedback(best, target, critique)
            note = self._diversity_note(by_behaviour)
            if note:
                feedback = (feedback + "\n\n" + note) if feedback else note
            if critique and critique.verdict == "abandon":
                status, reason = "rejected_abandoned", "critic advised abandoning this objective (advisory; acceptance was never possible without the evaluator)"
                break
        if best is not None:
            best["cand"]["best_of_objective"] = True
            _dump(os.path.join(best["cdir"], "candidate.json"), best["cand"])
        self.lib.record_attempt({
            "run_id": self.run_id, "objective_name": objective.name, "signature": objective.signature,
            "outcome": "accepted" if status == "accepted" else ("screened" if status == "screened" else "rejected"), "status": status, "reason": reason,
            "objective_source": self.objective_source,
            "skill_id": accepted_record["skill_id"] if accepted_record else None,
            "versions_tried": len(evaluated),
            "best_metrics": None if best is None else {"version": best["version"], "failed": best["report"]["failed_requirements"][:6],
                                                      "dev_mean_effect": best["summary"]["dev_mean_effect"],
                                                      "dev_coverage": best["summary"]["dev_coverage"]},
            "origin": self.origin})
        self._flush_calls()
        return {"index": index, "status": status, "reason": reason, "objective": objective.to_dict(),
                "candidates": [c for c in self.candidates if c["objective_index"] == index],
                "best_candidate": best["cid"] if best else None,
                "skill_id": accepted_record["skill_id"] if accepted_record else None}

    def _critique(self, objective, source, report, history, cdir, cid, comparison=None, revision=0):
        """The critic's structured review, or None when it never produced a usable reply (then the evaluator's
        feedback alone goes to the programmer). LLMUnavailable/BackendError propagate. Advisory only."""
        if self.d["critic_mode"] == "none":
            return None                                     # ablation: the next revision sees the evaluator's feedback only
        seed = self.agents.settings["critic"]["seed"]
        try:
            c = self._ask("critic", lambda fp: self._critic_prompt(objective, source, report["feedback"], history[:-1], fp, comparison),
                          parse_critique, os.path.join(cdir, "critic"), {"candidate": cid, "revision": revision},
                          lambda a: generation_seed(seed, revision, 0, 0, a))
        except SchemaError as e:
            self.log("critic_unusable", candidate=cid, problems=e.problems[:4])
            return None
        _dump(os.path.join(cdir, "critique.json"), c.to_dict())         # kept for accepted and rejected candidates alike
        return c

    def _advisory_critique(self, objective, source, report, history, cdir, cid, comparison=None, revision=0):
        if not self.d["critic_reviews_accepted"]:
            return None
        try:
            return self._critique(objective, source, report, history, cdir, cid, comparison, revision)
        except (LLMUnavailable, BackendError) as e:
            self.log("critic_unavailable", candidate=cid, reason=str(e))
            return None

    # -- registration
    def _register(self, objective, proposal, report, history, call0, extra=None):
        calls = self.agents.recorder.calls
        models = {}
        for c in calls:
            if c.get("ok"):
                models.setdefault(c["role"], {"model": c["model"], "model_digest": c.get("model_digest"), "settings": c["settings"]})
        provenance = {"run_id": self.run_id, "origin": self.origin, "provider": self.agents.provider.name, "backend": self.backend.name,
                      "objective_source": self.objective_source, "agents": models, "revision_history": history,
                      "programmer_calls_for_candidate": [c["call_index"] for c in calls[call0:] if c["role"] == "programmer"],
                      "generation_seconds_total": round(sum(c.get("duration_s") or 0 for c in calls if c["role"] == "programmer"), 3),
                      "discovery_run_dir": self.run_dir,
                      "input_class": getattr(self, "input_class", None), "knowledge_sources": getattr(self, "knowledge_sources", []),
                      "knowledge_bundle": self.kb.name, "knowledge_bundle_sha256": self.kb.record()["bundle_sha256"],
                      **({"knowledge_variants": dict(self.kb.variants)} if self.kb.variants else {}),
                      "objective_catalogue_id": getattr(self, "catalogue_id", None) if self.objective_source == "catalogue" else None}
        provenance.update(extra or {})                       # e.g. skill_class (pure_llm | llm_parameter_optimized), search strategy, base candidate
        provenance.update(self.normalization_of(proposal.source))      # only when discovery.none_guard rewrote this code
        version = {}
        if self.d.get("refine_from"):                        # this run refines a registered capability: its accepted result is that capability's next version
            from skillforge.skills.library import parse_selection
            sid, pv = parse_selection(self.d["refine_from"])
            version = {"skill_id": sid, "parent_version": pv, "derivation": "refined", "lineage": {"refinement_run": self.run_id}}
        return self.lib.register(proposal.source, proposal.name, proposal.description, objective.to_dict(), proposal.applicability,
                                 report, provenance, self.origin, **version)

    # -- summary with the comparison metrics the spec asks to record
    def _summary(self, results, status):
        cands = self.candidates
        evaluated = [c for c in cands if c.get("last_stage")]
        valid = [c for c in evaluated if c["last_stage"] != "structural"]
        malformed = [c for c in cands if c["outcome"] == "malformed_response"]
        calls = self.agents.recorder.calls
        per_role = {}
        for c in calls:
            r = per_role.setdefault(c["role"], {"calls": 0, "failed_calls": 0, "seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "models": set(),
                                                "unreadable_replies": 0, "retry_calls": 0, "truncated_replies": 0})
            r["calls"] += 1
            r["unreadable_replies"] += (c.get("parse") or {}).get("ok") is False
            r["retry_calls"] += _attempt_of(c) > 0                         # programmer/critic: formatting retries; curriculum: objective re-asks
            r["truncated_replies"] += c.get("finish_reason") == "length"
            r["failed_calls"] += not c.get("ok")
            r["seconds"] += c.get("duration_s") or 0
            r["prompt_tokens"] += c.get("prompt_tokens") or 0
            r["completion_tokens"] += c.get("completion_tokens") or 0
            r["models"].add(c.get("model") or c["settings"]["model"])
            r["max_prompt_chars"] = max(r.get("max_prompt_chars", 0), c.get("prompt_chars") or 0)
            r["max_est_prompt_tokens"] = max(r.get("max_est_prompt_tokens", 0), c.get("est_prompt_tokens") or 0)
        for role, r in per_role.items():
            s = self.agents.settings[role]
            ctx = s.get("num_ctx") or 0
            r["context_tight"] = bool(ctx and r["max_est_prompt_tokens"] + (s.get("max_tokens") or 0) > 0.85 * ctx)
        for r in per_role.values():
            r["models"], r["seconds"] = sorted(r["models"]), round(r["seconds"], 3)
        objectives = [r for r in results if r.get("objective")]
        accepted = [r for r in results if r["status"] == "accepted"]
        return {
            "run_id": self.run_id, "status": status, "origin": self.origin, "run_dir": self.run_dir, "evaluator_version": EVALUATOR_VERSION,
            "objectives": results,
            "metrics": {
                "objectives_attempted": len(objectives), "skills_accepted": len(accepted), "skills_screened": sum(r["status"] == "screened" for r in results),
                "discovery_rate": (len(accepted) / len(objectives)) if objectives else None,
                "candidates_total": len(cands), "candidates_evaluated": len(evaluated),
                # Reply-format problems and implementation problems are different failures and are reported apart:
                # malformed_* count revisions whose reply never became source code; structurally_* are over candidates that did.
                "malformed_responses": len(malformed),
                "malformed_response_rate": (len(malformed) / len(cands)) if cands else None,
                "format_retry_calls": sum(1 for c in calls if c["role"] != "curriculum" and _attempt_of(c) > 0),
                "behavioural_revisions": max(len(evaluated) - 1, 0),
                "structurally_valid_rate": (len(valid) / len(evaluated)) if evaluated else None,
                "invalid_implementation_rate": (1 - len(valid) / len(evaluated)) if evaluated else None,
                "revisions_used": sum(c.get("revision", 0) for c in cands if c.get("skill_id")) if accepted else None,
                "duplicate_proposals": sum(c["outcome"] == "duplicate" for c in cands),
                "behaviour_duplicates": sum(1 for c in cands if c.get("behaviour_duplicate_of")),
                "distinct_behaviours": len({c["behaviour_fingerprint"] for c in cands if c.get("behaviour_fingerprint")}),
                "rounds_used": (max(c.get("revision", 0) for c in cands) + 1) if cands else 0,
                "generation_seconds": round(sum(c.get("generation_s", 0) for c in cands), 3),
                "evaluation_seconds": round(sum(c.get("evaluation_s", 0) for c in cands), 3),
                "per_role": per_role,
                "search": [r["search"] for r in results if r.get("search")],
            },
            "note": "mocked run: all model replies were scripted; no skill from this run is an autonomous discovery" if self.origin == "mock" else "",
        }
