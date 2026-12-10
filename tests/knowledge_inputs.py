"""Fixed inputs for pinning the K0 (original) prompts. Used by tests/test_knowledge.py: the golden hashes there are SHA-256 of these strings, captured
from the code BEFORE the knowledge options existed. If a hash changes, the historical control changed and earlier experiments are no longer comparable."""
import hashlib
import json
import os

from skillforge.discovery import agents, config as dcfg, mock
from skillforge.discovery.evaluator import feedback_text
from skillforge.discovery.schemas import parse_objective

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K0_API_PATH = os.path.join(ROOT, "knowledge", "pacman", "control", "skill_api_k0.md")
FLOORS = {"min_effect_floor": 0.3, "min_coverage_floor": 0.1}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def k0_api():
    with open(K0_API_PATH, encoding="utf-8", newline="") as f:
        return f.read()


def k0_components():
    from tests.test_discovery_iteration import synthetic_report
    obj = parse_objective(json.dumps(mock.OBJECTIVE), FLOORS)
    acc = dcfg.resolve({})["acceptance"]
    ctx = {"baseline": {"baseline_effects": [{"situation": "any", "metric": "pellet_distance_gain", "states": 120, "baseline_mean_effect": 0.5,
                                              "random_legal_mean_effect": 0.0, "baseline_improves_fraction": 0.5}]},
           "library": {"accepted_skills": [], "recent_attempts": []}, "research_inputs": {}}
    ev_ctx = dict(ctx, trajectory_evidence={"how_to_read": "x", "policies": {"p": {"deaths_per_1000_steps": 3.0}}, "allowed_objectives_this_round": [{"situation": "any", "metric": "pellet_distance_gain"}]})
    api = k0_api()
    src = "def skill(state):\n    return None\n"
    out = {
        "role_specs": json.dumps({k: [v.title, v.goal, v.backstory, v.expected_output] for k, v in agents.ROLE_SPECS.items()}, sort_keys=True),
        "curriculum": agents.curriculum_prompt(ctx, acc),
        "curriculum_retry": agents.curriculum_prompt(ctx, acc, "bad pair"),
        "curriculum_evidence": agents.curriculum_prompt(ev_ctx, acc),
        "programmer_first": agents.programmer_prompt(obj, api, [], structured=True),
        "programmer_revision": agents.programmer_prompt(obj, api, [{"skill_id": "s1"}], src, "FEEDBACK", "FORMAT", structured=False, previous_label="Best", comparison="CMP",
                                                        notice="NOTICE", evidence="EVIDENCE"),
        "critic": agents.critic_prompt(obj, src, "REPORT", [{"v": 1}], "FORMAT", api_doc=api, comparison="CMP"),
        "critic_legend": agents.CRITIC_LEGEND,
        "feedback_global": feedback_text(synthetic_report()),
        "feedback_global_heldout": feedback_text(synthetic_report(heldout=True)),
    }
    return out


if __name__ == "__main__":
    for k, v in k0_components().items():
        print(f'    "{k}": "{sha(v)}",')
    print("api", sha(k0_api()))
