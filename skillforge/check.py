"""Training-infrastructure checks: python -m skillforge.check [area ...]   (about a minute; exit code 0 = all passed)

Areas (all by default, in this order; see skillforge/checks/):
    config        hashes, optional settings, experiment configs change only their factor, comparison configs
    env           factory = PacmanEnv, seeded no-op starts, TimeLimit, episode metrics, evaluator reset infos
    observations  features_v1 / features_v2 exact against the raw observation; raw observation stays accessible
    shaping       optional life-loss penalty: off by default, exactly once per life lost, reward-only
    replay        replay format: record, serialize, verify on PacmanEnv, reject tampering, export compatibility
    report        reports group runs by training configuration and budget; archive and local runs report alike
    training      tiny PPO runs: reproducible, unaffected by evaluation, save/reload/checkpoint evaluate exactly"""
import importlib, sys

from skillforge import config as config_mod
from skillforge.checks import CONFIG, failures

AREAS = ["config", "env", "observations", "shaping", "replay", "report", "training"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    areas = argv or AREAS
    unknown = set(areas) - set(AREAS)
    if unknown:
        print(f"unknown areas {sorted(unknown)}; choose from {AREAS}")
        return 2
    ctx = {"cfg": config_mod.load_config(CONFIG, "standard")}
    for area in AREAS:                      # fixed order, so shared context (e.g. trained runs) is available
        if area in areas:
            print(f"== {area}", flush=True)
            importlib.import_module(f"skillforge.checks.{area}").run(ctx)
    print(f"{'FAILED' if failures else 'PASSED'}: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
