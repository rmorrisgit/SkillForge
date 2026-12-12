"""Role-specific knowledge for the discovery agents: plain markdown files, no retrieval, no dependencies.

A *bundle* (discovery.knowledge = K0 | K1 | K2, defined in knowledge/<game>/bundles.toml) says which sections of which files each role receives:
  K0  the original prompts exactly. Nothing here is used; agents.py keeps the original code paths and the frozen API text (control/skill_api_k0.md).
  K1  corrected instructions and API documentation, the goal, an evaluation guide, compact feedback.
  K2  K1 plus the verified mechanics of the engine.
A section is a `## Heading` block of a markdown file. docs/SKILL_API.md stays the single live copy of the API reference ("api:full" for the programmer,
"api:reference" = the sections listed in [api] for the critic), so nothing is duplicated. Every loaded section is recorded with its SHA-256 and an estimated
size so that a run says exactly what its agents were told (`Knowledge.record()`, written to run.json and knowledge.json).

Another game gets its own directory (knowledge/<game>/ with the same file names) and `discovery.knowledge_dir`; the loader knows nothing about Pac-Man."""
import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
API_PATH = os.path.join(ROOT, "docs", "SKILL_API.md")
CHARS_PER_TOKEN = 3.8                     # median characters per token measured on recorded Qwen2.5-Coder prompts (3.75 to 3.91); Llama 3.1 is not measured
PROTOCOLS = ("global", "specialist", "ppo_relative_v1", "ppo_relative_v2", "predictive_strategic", "predictive_ppo_single_step", "predictive_ppo_option",
             "predictive_option_nav", "predictive_reward_aligned")
GOALS = ("speedrun", "score", "general")
ROLES = ("curriculum", "programmer", "critic")


RESEARCH_FILES = ("research.md",)       # human gameplay research: a run that receives any of it is research-guided (docs/DISCOVERY.md, origin classes)


class KnowledgeError(ValueError):
    pass


def est_tokens(text):
    return int(round(len(text) / CHARS_PER_TOKEN))


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Section:
    id: str
    source: str
    text: str

    @property
    def sha256(self):
        return sha256(self.text)

    def info(self):
        return {"id": self.id, "source": self.source, "chars": len(self.text), "est_tokens": est_tokens(self.text), "sha256": self.sha256}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def split_sections(text):
    """{heading: block} for the `## Heading` blocks of a markdown text (the heading line is part of the block); text before the first `## ` is "_preamble"."""
    out, current, lines = {}, "_preamble", []
    for line in text.split("\n"):
        m = re.match(r"^## (.+?)\s*$", line)
        if m:
            out[current] = "\n".join(lines).strip("\n")
            current, lines = m.group(1), [line]
        else:
            lines.append(line)
    out[current] = "\n".join(lines).strip("\n")
    return out


def find(blocks, name, where):
    """The block whose heading equals `name`, else the only one that starts with it."""
    if name in blocks:
        return name, blocks[name]
    hits = [k for k in blocks if k.startswith(name)]
    if len(hits) != 1:
        raise KnowledgeError(f"{where}: section {name!r} {'is ambiguous: ' + str(hits) if hits else 'not found'}; headings: {list(blocks)}")
    return hits[0], blocks[hits[0]]


def protocol_key(cfg):
    """global | specialist | ppo_relative_v1 | ppo_relative_v2, from the acceptance mode (and the PPO-relative outcome)."""
    mode = cfg["acceptance"]["mode"]
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and (cfg.get("predictive") or {}).get("protocol", "original") == "strategic":
        return "predictive_strategic"            # the strategic predictive protocol (skillforge.predictive.strategic); every other config keeps its key
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and (cfg.get("predictive") or {}).get("protocol") == "ppo_single_step":
        return "predictive_ppo_single_step"      # the single-step PPO-relative predictive protocol (skillforge.predictive.evaluator)
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and \
            ((cfg.get("evaluation") or {}).get("ppo_relative") or {}).get("tail", "ppo_relative") == "reward_aligned_v2":
        return "predictive_reward_aligned"       # the PPO comparison is reward-aligned-v2 (skillforge/discovery/reward_aligned.py)
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and (cfg.get("predictive") or {}).get("protocol") == "ppo_option":
        return "predictive_ppo_option"           # the same with option execution (skillforge/skills/options.py)
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and (cfg.get("predictive") or {}).get("protocol") == "option_nav":
        return "predictive_option_nav"           # navigation objectives measured with option execution (skillforge/predictive/navigation.py)
    if mode == "ppo_relative":
        return "ppo_relative_v2" if cfg["evaluation"]["ppo_relative"].get("outcome") == "reward" else "ppo_relative_v1"
    return mode


def goal_key(cfg, evidence=None, reference_objective=None):
    """speedrun | score | general: from the reward of the policy being improved (PPO-relative modes), otherwise general."""
    if cfg["acceptance"]["mode"] != "ppo_relative":
        return "general"
    weights = (evidence or {}).get("reward_weights")
    if weights:
        return "score" if weights.get("score", 0) > 0 else "speedrun"
    return {"speedrun": "speedrun", "score": "score"}.get(reference_objective, "general")


NOT_BUNDLES = ("api", "variants")         # top-level bundles.toml tables that are not bundles


class Knowledge:
    def __init__(self, name="K0", directory="knowledge/pacman", protocol="global", goal="general", variants=None):
        """variants: {setting: value} of the bundles.toml [variants.<setting>.<value>] tables to apply, for example {"tie_policy": "abstain"}. A
        variant replaces named include entries with other sections (versioned text for a non-default setting); the bundle keeps its name and the
        record says which variant it carries. None or {} = the bundle exactly as before."""
        self.name, self.protocol, self.goal = name, protocol, goal
        self.dir = directory if os.path.isabs(directory) else os.path.join(ROOT, directory)
        self.legacy = name == "K0"
        self.compact_feedback = False
        self._sections, self._budgets, self._roles, self._tails = {}, {}, None, {}
        if protocol not in PROTOCOLS or goal not in GOALS:
            raise KnowledgeError(f"protocol must be one of {PROTOCOLS} and goal one of {GOALS}, got {protocol!r}, {goal!r}")
        with open(os.path.join(self.dir, "bundles.toml"), "rb") as f:
            self._bundles = tomllib.load(f)
        if name not in self._bundles or name in NOT_BUNDLES:
            raise KnowledgeError(f"unknown knowledge bundle {name!r}; bundles: {sorted(k for k in self._bundles if k not in NOT_BUNDLES)}")
        self.variants, self._replace, self._replaced = {}, {}, set()
        for setting, value in (variants or {}).items():
            table = ((self._bundles.get("variants") or {}).get(setting) or {}).get(value)
            if table is None:
                raise KnowledgeError(f"{self.dir}/bundles.toml has no [variants.{setting}.{value}]")
            self.variants[setting] = {"value": value, "version": table["version"]}
            self._replace.update(table["replace"])
        if self.legacy:
            if self.variants:
                raise KnowledgeError(f"bundle {name} is the frozen original prompts; it has no variant {sorted(self.variants)}")
            return
        b = self._bundles[name]
        self.compact_feedback = bool(b.get("compact_feedback"))
        self._files = {}
        for role in ROLES:
            spec = b.get(role)
            if spec is None:
                raise KnowledgeError(f"bundle {name} has no [{name}.{role}]")
            self._budgets[role] = int(spec.get("budget_tokens", 0))
            self._sections[role] = [s for entry in spec["include"] for s in self._resolve(entry, f"{name}.{role}")]
            # `tail` sections are placed by the prompt builder at the END of the prompt, after the reply-format instruction (programmer: the required-parameter instructions)
            self._tails[role] = [s for entry in spec.get("tail", []) for s in self._resolve(entry, f"{name}.{role}.tail")]
        if self._replace and not self._replaced:            # the setting would change behaviour the agents are never told about
            raise KnowledgeError(f"bundle {name} contains none of the sections variant {sorted(self.variants)} replaces ({sorted(self._replace)}); "
                                 "its agents could not be told about that setting")
        self._roles = self._load_roles(b["roles"])

    # -- loading
    def _file(self, rel):
        if rel not in self._files:
            path = os.path.join(self.dir, rel)
            if not os.path.exists(path):
                raise KnowledgeError(f"knowledge file {path} not found")
            self._files[rel] = split_sections(read(path))
        return self._files[rel]

    def _resolve(self, entry, where):
        if entry in self._replace:
            self._replaced.add(entry)
            entry = self._replace[entry]
        fmt = entry.format_map({"protocol": self.protocol, "goal": self.goal})
        # the environment's one live API document (bundles.toml [api] doc); a recorded bundle may pin a frozen copy (its own api_doc), so that a
        # later correction of the live document does not change what that recorded condition told the agents
        api_rel = self._bundles[self.name].get("api_doc") or self._bundles["api"].get("doc", "docs/SKILL_API.md")
        api_path = os.path.join(ROOT, api_rel)
        if fmt == "api:full":
            return [Section("api:full", api_rel, read(api_path).strip("\n"))]
        if fmt == "api:reference":
            blocks = split_sections(read(api_path))
            names = self._bundles["api"]["reference_sections"]
            return [Section("api:reference", api_rel, "\n\n".join(find(blocks, n, "api:reference")[1] for n in names))]
        if "#" not in fmt:
            raise KnowledgeError(f"{where}: entry {entry!r} must be 'file.md#Heading', 'api:full' or 'api:reference'")
        rel, heading = fmt.split("#", 1)
        hid, block = find(self._file(rel), heading, f"{where}: {rel}")
        return [Section(f"{rel}#{hid}", f"{os.path.relpath(self.dir, ROOT).replace(os.sep, '/')}/{rel}", block)]

    def _load_roles(self, rel):
        from skillforge.discovery.agents import RoleSpec
        out = {}
        for role, block in self._file(rel).items():
            if role not in ROLES:
                continue
            kv = dict(line.split(": ", 1) for line in block.split("\n")[1:] if ": " in line)
            missing = {"title", "goal", "backstory", "expected_output"} - set(kv)
            if missing:
                raise KnowledgeError(f"roles.md section {role}: missing {sorted(missing)}")
            out[role] = RoleSpec(kv["title"], kv["goal"], kv["backstory"], kv["expected_output"])
        if set(out) != set(ROLES):
            raise KnowledgeError(f"roles.md must define {ROLES}, found {sorted(out)}")
        return out

    # -- use
    def role_specs(self):
        from skillforge.discovery.agents import ROLE_SPECS
        return ROLE_SPECS if self.legacy else self._roles

    def sections(self, role):
        return list(self._sections.get(role, []))

    def tail_sections(self, role):
        return list(self._tails.get(role, []))

    def text(self, role):
        return "\n\n".join(s.text for s in self.sections(role))

    def legacy_api(self):
        """The frozen original API text (K0 only): the control of every earlier experiment."""
        return read_exact(os.path.join(self.dir, "control", "skill_api_k0.md"))

    # -- human research content: derived from the sections a bundle includes, never declared, so a bundle cannot be mislabelled
    def research_sections(self):
        """Sections of RESEARCH_FILES the agents receive (any role, tails included)."""
        seen, out = set(), []
        for role in ROLES:
            for s in self.sections(role) + self.tail_sections(role):
                if s.id.split("#", 1)[0] in RESEARCH_FILES and s.id not in seen:
                    seen.add(s.id)
                    out.append(s)
        return out

    @property
    def research(self):
        """True when the agents are given human gameplay research (the run is then research-guided, never fully autonomous)."""
        return bool(self.research_sections())

    def knowledge_sources(self):
        """Source ids named on the "Sources:" lines of the research sections the agents receive (sorted, unique)."""
        ids = set()
        for s in self.research_sections():
            for line in s.text.split("\n"):
                if line.startswith("Sources:"):
                    ids.update(x.strip() for x in line[len("Sources:"):].split(",") if x.strip())
        return sorted(ids)

    def budget_report(self):
        """Roles whose static knowledge exceeds its configured budget: [(role, est_tokens, budget)]."""
        size = lambda r: sum(est_tokens(s.text) for s in self.sections(r) + self.tail_sections(r))
        return [(r, size(r), b) for r, b in self._budgets.items() if b and size(r) > b]

    def record(self):
        """What the agents are told, for run.json / knowledge.json: sections with hashes and estimated sizes, per role."""
        rec = {"name": self.name, "dir": os.path.relpath(self.dir, ROOT).replace(os.sep, "/"), "legacy": self.legacy, "protocol": self.protocol, "goal": self.goal,
               "compact_feedback": self.compact_feedback, "chars_per_token": CHARS_PER_TOKEN, "roles": {}}
        if self.legacy:
            api = self.legacy_api()
            rec["api_doc"] = {"source": "knowledge/pacman/control/skill_api_k0.md", "chars": len(api), "est_tokens": est_tokens(api), "sha256": sha256(api)}
            rec["bundle_sha256"] = sha256(json.dumps(rec["api_doc"], sort_keys=True) + "legacy prompts in skillforge/discovery/agents.py")
            rec["research"], rec["knowledge_sources"] = False, []
            return rec
        for role in ROLES:
            secs = self.sections(role)
            spec = self.role_specs()[role]
            rec["roles"][role] = {"budget_tokens": self._budgets[role], "static_chars": sum(len(s.text) for s in secs),
                                  "static_est_tokens": sum(est_tokens(s.text) for s in secs), "sections": [s.info() for s in secs],
                                  "role_text_sha256": sha256(json.dumps([spec.title, spec.goal, spec.backstory, spec.expected_output]))}
            if self.tail_sections(role):
                rec["roles"][role]["tail_sections"] = [s.info() for s in self.tail_sections(role)]
        rec["bundle_sha256"] = sha256(json.dumps([[r, [s["sha256"] for s in v["sections"]] + [s["sha256"] for s in v.get("tail_sections", [])], v["role_text_sha256"]]
                                                  for r, v in rec["roles"].items()]))
        if self.variants:                                    # only a non-default variant adds the key: records of the plain bundle are unchanged
            rec["variants"] = dict(self.variants)
            rec["variant_label"] = self.name + "+" + "+".join(f"{k}={v['value']}" for k, v in sorted(self.variants.items()))
        rec["over_budget"] = [{"role": r, "est_tokens": t, "budget_tokens": b} for r, t, b in self.budget_report()]
        rec["research"] = self.research
        rec["knowledge_sources"] = self.knowledge_sources()
        return rec


def read_exact(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def bundle_names(directory="knowledge/pacman"):
    path = directory if os.path.isabs(directory) else os.path.join(ROOT, directory)
    with open(os.path.join(path, "bundles.toml"), "rb") as f:
        return sorted(k for k in tomllib.load(f) if k not in NOT_BUNDLES)


def variants_of(cfg):
    """The knowledge variants a resolved discovery config selects: only settings away from their default (so the plain bundle is loaded as before)."""
    d = cfg["discovery"]
    return {"tie_policy": d["tie_policy"]} if d.get("tie_policy", "lowest_id") != "lowest_id" else {}


def load(cfg, evidence=None, reference_objective=None):
    d = cfg["discovery"]
    return Knowledge(d["knowledge"], d["knowledge_dir"], protocol_key(cfg), goal_key(cfg, evidence, reference_objective), variants=variants_of(cfg))
