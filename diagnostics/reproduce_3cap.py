"""Reproducibility setup and lightweight verification for the 3-capability Hybrid PPO experiment
(`runs/bcft_3cap_abstain_escape_h40_bc_p80_200k_s1`).

The three capabilities are bundled in `capabilities/libraries/` and resolve from there on a fresh checkout (see
capabilities/README.md); installation does not run this script. `setup-libraries` is optional: it re-creates local
copies under runs/ (which then take precedence) from the tracked, hash-pinned sources using SkillForge's existing
library/manifest infrastructure — preserving exact capability code, SHA-256 hashes, and honest
provenance (`exp_001` as `llm_experimental`; `pred_001` and `pred_002` as `human_reference`).

Usage:
    python -m diagnostics.reproduce_3cap setup-libraries [--runs-root runs]
    python -m diagnostics.reproduce_3cap check [--run runs/bcft_3cap_abstain_escape_h40_bc_p80_200k_s1]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as C
from skillforge import lineage as lineage_mod
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.library import (
    ID_FILE,
    Library,
    load_manifest,
    normalize_source,
    snapshot_mixed,
    source_hash,
)
from skillforge.skills.runtime import compile_skill
from skillforge.train import load_experiment

TRACKED_DIR = os.path.join(ROOT, "capabilities", "libraries")        # the one canonical copy of the capability implementations

CAPABILITY_SPECS = (
    {
        "stem": "exp_001_ra_safe_pellet_0_s1",
        "skill_id": "exp_001",
        "version": 1,
        "name": "ra_safe_pellet_0_s1",
        "origin": "llm_experimental",
        "tier": "experimental",
        "sha256": "0eff70928a928c606764fbc362fc27f756b054fadaea8cb5be322ec8965d6f9e",
        "rel_lib": "ra_experimental_library",
        "index_file": "experimental_library.json",
        "signature": "experimental",
        "next_id": 2,
        "library_id": None,
    },
    {
        "stem": "pred_001_safe_looping_h60",
        "skill_id": "pred_001",
        "version": 1,
        "name": "safe_looping_h60",
        "origin": "human_reference",
        "tier": "predictive",
        "sha256": "412aa139ec6834e185a5d259328f7d1f60fe75fe86d49d35cd43fc993aa80b4f",
        "rel_lib": "scratch/safe_looping_h60_library",
        "index_file": "library.json",
        "signature": "predictive",
        "next_id": 2,
        "library_id": "lib-3ffd30c20d024828",
    },
    {
        "stem": "pred_002_abstain_escape_h40",
        "skill_id": "pred_002",
        "version": 1,
        "name": "abstain_escape_h40",
        "origin": "human_reference",
        "tier": "predictive",
        "sha256": "cbfdcc6a83320343223bf63a62d16d3ec26dc4403ca26d41c2b0fa30aae28c52",
        "rel_lib": "scratch/abstain_escape_h40_library",
        "index_file": "library.json",
        "signature": "predictive",
        "next_id": 3,
        "library_id": "lib-ce20eb79905c412f",
    },
)

STAGE_EXPERIMENTS = (
    ("stage3_1cap_600k", "bcft_1cap_exp001_600k", 600000, 1e-4, 0.2, 0.01),
    ("stage5_2cap_200k", "bcft_2cap_exp001_h60_200k", 200000, 1e-4, 0.2, 0.01),
    ("stage7_3cap_200k", "bcft_3cap_abstain_escape_h40_bc_p80_200k", 200000, 5e-5, 0.1, 0.005),
)

EXPECTED_MANIFEST_HASHES = {
    "1cap": "b8f88bdc8ec02a3b97e1f2e9e2020bc894fb7fa04996ff6e42d00a14caf88d69",
    "2cap": "ea04a754d301f01fd20b73bfcb83c01ae531faa994ba840ee6047f012cbab52c",
    "3cap": "634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a",
}


def bundled_skill_dir(spec):
    """The tracked version folder of a capability inside the bundled library (capabilities/libraries/<library>/skills/<id>/v<N>)."""
    return os.path.join(TRACKED_DIR, spec["rel_lib"].rsplit("/", 1)[-1], "skills", spec["skill_id"], f"v{spec['version']}")


def _read_tracked(spec):
    src_path = os.path.join(bundled_skill_dir(spec), "skill.py")
    rec_path = os.path.join(bundled_skill_dir(spec), "record.json")
    with open(src_path, encoding="utf-8", newline="") as f:
        src = normalize_source(f.read())
    with open(rec_path, encoding="utf-8") as f:
        rec = json.load(f)
    got_sha = source_hash(src)
    if got_sha != spec["sha256"]:
        raise ValueError(f"tracked source {src_path} sha256 {got_sha} != expected {spec['sha256']}")
    if rec.get("origin") != spec["origin"]:
        raise ValueError(f"tracked record {rec_path} origin {rec.get('origin')!r} != expected {spec['origin']!r}")
    compile_skill(src)
    return src, rec


def _materialize_library(spec, runs_root):
    src, rec = _read_tracked(spec)
    lib_dir = os.path.abspath(os.path.join(runs_root, *spec["rel_lib"].split("/")))
    skill_dir = os.path.join(lib_dir, "skills", spec["skill_id"], f"v{spec['version']}")
    skill_file = os.path.join(skill_dir, "skill.py")
    rec_file = os.path.join(skill_dir, "record.json")
    idx_file = os.path.join(lib_dir, spec["index_file"])

    if os.path.isfile(skill_file):
        with open(skill_file, encoding="utf-8", newline="") as f:
            existing_sha = source_hash(f.read())
        if existing_sha != spec["sha256"]:
            raise FileExistsError(f"{skill_file} exists with sha256 {existing_sha}, expected {spec['sha256']}")
    else:
        os.makedirs(skill_dir, exist_ok=True)
        with open(skill_file, "w", encoding="utf-8", newline="") as f:
            f.write(src)
        with open(rec_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rec, f, indent=1, sort_keys=True)

    if spec["library_id"] is not None:
        id_path = os.path.join(lib_dir, ID_FILE)
        if not os.path.isfile(id_path):
            os.makedirs(lib_dir, exist_ok=True)
            with open(id_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump({
                    "format": "skillforge-library-id/1",
                    "library_id": spec["library_id"],
                    "note": "deterministic library id for reproducing the pinned mixed-tier manifests",
                }, f, indent=1)

    if not os.path.isfile(idx_file):
        os.makedirs(lib_dir, exist_ok=True)
        index = {
            "schema": 1,
            "next_id": spec["next_id"],
            "skills": [{
                "skill_id": spec["skill_id"],
                "name": spec["name"],
                "latest_version": spec["version"],
                "origin": spec["origin"],
                "signature": spec["signature"],
            }],
        }
        with open(idx_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(index, f, indent=1)
    return lib_dir


def setup_libraries(runs_root="runs"):
    """Materialize the 3 capability libraries and freeze the 1-cap, 2-cap, and 3-cap manifests."""
    runs_abs = os.path.abspath(runs_root)
    libs = {spec["skill_id"]: _materialize_library(spec, runs_abs) for spec in CAPABILITY_SPECS}

    # 1-cap experimental manifest
    exp_lib = ExperimentalLibrary(libs["exp_001"])
    m1 = exp_lib.snapshot(enabled=["exp_001"])
    p1 = os.path.join(exp_lib.root, "manifests", f"experimental_{m1['manifest_hash']}.json")

    # 2-cap mixed manifest
    m2_out = os.path.join(runs_abs, "scratch", "exp001_safe_looping_h60_mixed", "mixed_manifest.json")
    m2, p2 = snapshot_mixed([
        (libs["exp_001"], "exp_001@v1"),
        (libs["pred_001"], "pred_001@v1"),
    ], out=m2_out)

    # 3-cap mixed manifest
    m3_out = os.path.join(runs_abs, "scratch", "exp001_h60_abstain_escape_h40_mixed", "mixed_manifest.json")
    m3, p3 = snapshot_mixed([
        (libs["exp_001"], "exp_001@v1"),
        (libs["pred_001"], "pred_001@v1"),
        (libs["pred_002"], "pred_002@v1"),
    ], out=m3_out)

    out = {
        "runs_root": runs_abs,
        "libraries": libs,
        "manifests": {
            "1cap": {"path": p1, "manifest_hash": m1["manifest_hash"], "action_space_size": m1["action_space_size"]},
            "2cap": {"path": p2, "manifest_hash": m2["manifest_hash"], "action_space_size": m2["action_space_size"]},
            "3cap": {"path": p3, "manifest_hash": m3["manifest_hash"], "action_space_size": m3["action_space_size"]},
        },
    }
    return out


def check_reproducibility(run_dir=None):
    """Lightweight reproducibility check (no training or model loading): verifies tracked capability sources,
    honest origins, saved stage configs, and (when --run exists on disk) full 7-stage lineage."""
    problems = []
    caps_ok = []
    for spec in CAPABILITY_SPECS:
        try:
            _, rec = _read_tracked(spec)
            caps_ok.append({"skill_id": spec["skill_id"], "name": spec["name"], "origin": rec["origin"], "sha256": spec["sha256"]})
        except Exception as e:
            problems.append(f"capability {spec['skill_id']}: {e}")

    configs_ok = []
    for label, exp_name, steps, lr, clip, ent in STAGE_EXPERIMENTS:
        try:
            exp = load_experiment(exp_name)
            cfg = C.load_config(None, C.cli_sets(exp["sets"], exp["objective"], exp["timesteps"], exp["seed"], None, None))
            if cfg["train"]["total_timesteps"] != steps:
                problems.append(f"{exp_name}: timesteps {cfg['train']['total_timesteps']} != {steps}")
            if abs(cfg["ppo"]["learning_rate"] - lr) > 1e-12:
                problems.append(f"{exp_name}: lr {cfg['ppo']['learning_rate']} != {lr}")
            if abs(cfg["ppo"]["clip_range"] - clip) > 1e-12:
                problems.append(f"{exp_name}: clip_range {cfg['ppo']['clip_range']} != {clip}")
            if abs(cfg["ppo"]["ent_coef"] - ent) > 1e-12:
                problems.append(f"{exp_name}: ent_coef {cfg['ppo']['ent_coef']} != {ent}")
            configs_ok.append({
                "stage": label, "experiment": exp_name, "objective": cfg["reward"]["objective"],
                "timesteps": cfg["train"]["total_timesteps"], "seed": cfg["train"]["seed"],
                "init_model": cfg["train"].get("init_model"), "manifest": cfg["hybrid"].get("manifest"),
                "training_hash": C.training_hash(cfg), "eval_hash": C.eval_hash(cfg),
            })
        except Exception as e:
            problems.append(f"config {exp_name}: {e}")

    lineage_check = None
    if run_dir and os.path.isdir(run_dir):
        lin = lineage_mod.for_run(run_dir)
        lineage_check = {
            "run": run_dir,
            "status": lin["status"],
            "current_ppo_steps": lin["current_ppo_steps"],
            "inherited_ppo_steps": lin["inherited_ppo_steps"],
            "cumulative_ppo_steps": lin["cumulative_ppo_steps"],
            "bc_stages": lin["behaviour_cloning"]["stages"],
            "bc_samples": lin["behaviour_cloning"]["total_samples"],
            "stages": len(lin["stages"]),
            "capabilities": [{"action_index": c["action_index"], "skill_id": c["skill_id"], "origin": c["origin"], "sha256": c["sha256"]} for c in lin["capabilities"]],
            "unknown_reasons": lin["unknown_reasons"],
        }
        if lin["status"] != "complete":
            problems.append(f"run lineage status is {lin['status']!r}: {lin['unknown_reasons']}")

    return {"ok": not problems, "problems": problems, "capabilities": caps_ok, "configs": configs_ok, "lineage": lineage_check}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup-libraries", help="materialize capability libraries and freeze 1/2/3-cap manifests from tracked sources")
    s.add_argument("--runs-root", default="runs", help="root runs directory (default: runs)")
    c = sub.add_parser("check", help="verify tracked capability sources, saved stage configs, and optional run lineage")
    c.add_argument("--run", default="runs/bcft_3cap_abstain_escape_h40_bc_p80_200k_s1", help="optional trained run directory to verify lineage")
    a = ap.parse_args(argv)
    if a.cmd == "setup-libraries":
        res = setup_libraries(a.runs_root)
        print(json.dumps(res, indent=1))
        return 0
    res = check_reproducibility(a.run if (a.run and os.path.isdir(a.run)) else None)
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
