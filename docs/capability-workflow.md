# Capability workflow: versions, manifests, training, evaluation against PPO, sharing

This is the working guide for registered capabilities, reactive (`skill(state)`) and predictive (scoring functions over simulated futures) alike, both
from the CLI (`python -m skillforge.discovery library ...`) and from the Lab's **Capabilities** page (`/capabilities.html`). The storage layout is the one
described in `skillforge/skills/library.py` and [DISCOVERY.md](DISCOVERY.md#skill-library); nothing here changes how a capability is discovered or
accepted, and PPO always decides itself whether to select a capability.

## Identity, versions and lineage

* A **capability version** is `skills/<skill_id>/v<N>/{skill.py, record.json}` in one library. It is written once and never changed.
* Skill ids repeat between libraries (every library counts from `skill_001` / `pred_001`). The unambiguous identity is
  **`<library_id>/<skill_id>@v<N>`** plus the source sha256. A library gets its `library_id` (file `library_id.json`, written once) the first time it
  registers, snapshots or exports something; records written since then carry `identity.ref`.
* A refinement, a re-tuned variant, a rediscovery or an adopted import of a registered capability is **its next version** when registered explicitly
  (`skill_id` given). Its record carries `lineage`: `derivation` (`refined`, `parameter_optimized`, `rediscovered`, `imported`), `parent`
  (`skill_id`, `version`, `sha256`, `ref`) and, where known, `base_candidate`, `refinement_run` or `imported_from`. A new version must be accepted under
  the same protocol mode as its parent, and must differ from it. Without an explicit `skill_id`, registration creates a new capability exactly as before.
* Origins stay distinct: `llm` / `llm_predictive` (a real LLM run), `human_reference` (hand-written predictive references and hand-written versions of
  them), `human_refined` (a hand-written refinement of a registered reactive skill, with its own accepted report), `mock`, `fixture`. Only `llm`
  capabilities make a production manifest.
* Provenance paths in new records are repository-relative; older records keep their absolute paths, and
  `skillforge.skills.library.resolve_path` re-roots them at their `runs/` segment on another machine.

```
python -m skillforge.discovery library identity --library runs/my_library
python -m skillforge.discovery library versions skill_001 --library runs/my_library
python -m skillforge.discovery library show skill_001@v1 --library runs/my_library
```

### Refining a capability

`library refine` evaluates a new implementation with the evaluator of `--config` (the protocol the capability was accepted under) and, only if the report
is accepted, registers it as the next version. The objective is the parent's unless `--objective-file` is given.

```
# an LLM candidate from a discovery run (origin from the run record)
python -m skillforge.discovery library refine skill_001 --library runs/my_library --config configs/discovery_specialist.toml \
    --candidate runs/my_library/discovery/<run>/candidates/0_s3
# a hand-written implementation (origin human_refined; for a predictive human reference: a new reference version, no acceptance claimed)
python -m skillforge.discovery library refine pred_002 --library runs/predictive_library --config configs/discovery_predictive_strategic.toml \
    --source my_refinement.py --derivation refined
```

A discovery run can also refine: `--set discovery.refine_from=skill_001` (or `skill_001@v2`) registers its accepted result as that capability's next
version and, without `--objective-file`, pursues the parent's objective. `library register --as-version-of skill_001` does the same for a separately
confirmed candidate.

## Manifests from chosen versions

A manifest freezes exact versions, in action order, with their source hashes and (for new manifests) the library identity; it is written once under
`manifests/`. Versions are chosen as `id` (its latest version) or `id@vN`; several versions of one capability may be combined.

```
python -m skillforge.discovery library snapshot --library runs/my_library --ids skill_001@v1 skill_003
python -m skillforge.discovery library snapshot --library runs/predictive_library --config configs/discovery_predictive.toml --ids pred_001@v1 pred_002@v2
```

Older manifests (without `library_id`) keep their hashes and keep loading. Training, evaluation and replay load a manifest's pinned versions and verify every
source hash; a later version never changes what an older manifest loads.

**Lab:** tick versions of one library on the Capabilities page and press *Freeze manifest* (predictive libraries: tick *mix origins* to combine human
references with LLM capabilities on purpose).

## Training hybrid PPO with a manifest

```
python -m skillforge.train --objective speedrun --timesteps 400000 --seed 1 --name my_hybrid \
    --set hybrid.manifest="runs/my_library/manifests/<hash>.json" --set hybrid.library="runs/my_library" --set mask.mode="stationary" \
    [--set hybrid.allow_non_production=true] [--set hybrid.skill_obs=true] [--set hybrid.skill_obs_outcomes=true]
```

**Lab:** *Train hybrid PPO with a manifest* on the Capabilities page builds the same command through the Experiments form's validation (`Check`) and
queues it on the training queue. The policy chooses between the primitives and the available capabilities at every step; no skill reward, forced
activation or selection rule is added.

Every evaluation and replay of a hybrid run (`skillforge.evaluate`, `skillforge.replay`, `diagnostics.fresh_eval`, `diagnostics.selection_quality --run`)
first checks that the manifest the run's config names has exactly the `hybrid.manifest_hash` recorded in the run's `meta.json`, and refuses otherwise
(runs without a recorded hash are allowed with a warning).

## Evaluating one capability against a trained PPO policy (no retraining)

```
python -m diagnostics.selection_quality --run runs/speedrun_1M_maskstationary_seed1 --skill cap=runs/my_library/skills/skill_001/v2/skill.py \
    --games 12 --different-states 60 --seed 7811 --out runs/diagnostics/<new folder>
```

Where the capability is available and its action differs from the policy's own (and does not reconverge), its action is taken for one step and the same
frozen policy plays on; the report gives availability, the share of genuinely different decisions, the mean advantage with a bootstrap interval,
confident better / worse counts, the always-take and perfect-timing values per state, and (for a hybrid run) whether the policy's selection probability
follows the advantage. The output records each capability's source hash (`sources`).

**Lab:** *Evaluate* on a version, choose a standard masked PPO run (and checkpoint), *Queue evaluation*. The job writes to
`runs/diagnostics/lab_capability_eval/<stamp>_<capability>_vs_<run>/` together with `lab_request.json` (the capability's identity and hash);
*Evaluations against PPO* lists every result, and *Results* on a version shows those of that implementation. Training telemetry of hybrid runs (selection,
availability, run lengths) and the evaluation evidence and source of each version are in the Skill library (*Source & evidence*).

### The single-step PPO-relative predictive protocol (acceptance)

`configs/discovery_predictive_ppo.toml` (`predictive.protocol = "ppo_single_step"`) judges predictive capabilities against pinned PPO checkpoints with the
execution semantics of hybrid training: after the development behaviour stage, the PPO-relative counterfactual of the reactive protocol v2 runs with
`commits = [1]` (enforced), the capability getting the simulator view of each branch state; development pools, then every confirmatory pool. Reports say
`mode = predictive_ppo_relative` and their evidence level. The controller-relative (`original`) and `strategic` predictive protocols are unchanged and
separate. Predictive runtime repair is off in this and the strategic configuration (it recovered none of the predictive crashes in the guided campaign);
the `discovery.runtime_repair` option itself is unchanged.

## Sharing libraries

```
python -m skillforge.discovery library export --library runs/my_library --out my_library.zip [--ids skill_001@v2] [--include-discovery]
python -m skillforge.discovery library import --package my_library.zip --dest runs/_library/libraries/from_alex
python -m skillforge.discovery library validate --library runs/_library/libraries/from_alex --config configs/discovery_specialist.toml
python -m skillforge.discovery library adopt --library runs/my_library --from-library runs/_library/libraries/from_alex --ref skill_001@v2 [--as-version-of skill_004]
```

* A package (`skillforge-library-package/1`) holds the identity, the index, byte-identical sources and records (so the evaluation evidence travels
  unchanged), every version of each exported skill up to the selected one (parents travel with their versions), the manifests whose versions are all
  included, and optionally the discovery run records; every member is checksummed.
* Import validates the whole package (checksums, allowed member names, source hashes against the records, manifest hashes) and always creates a new
  library directory with the exporter's `library_id`. **Every imported version is unusable** (no snapshot, no manifest load, no training) until
  `library validate` re-evaluates it here and obtains an accepted report under the record's own protocol hash (human references, which claim no
  acceptance, are verified by source hash only). Evaluating an imported capability against PPO needs no validation.
* `adopt` registers a usable version into another library (a new capability, or with `--as-version-of` the next version of one), with
  `lineage.imported_from` naming the original identity; the destination re-checks the record's accepted report.
* **Lab:** *Export package* on a library card, *Import library package…* at the top (stored under `runs/_library/libraries/`), *Validate imported
  versions* (a job running `library validate`).

## Concurrency and recovery

Registrations, snapshots and recovery hold the library's lock file (`library.lock`); a lock whose process no longer runs is reclaimed. A version is written
to a temporary directory, renamed into place, and the index is written last. `library recover` reports what an interrupted registration left behind
(unreferenced version directories, temporary files, skill directories the index never received) and removes it only with `--apply`; registered versions
are never touched. **Lab:** *Check interrupted registrations* on a library card.

## Cleaning up discovery history

Old discovery runs and candidates can be archived (reversibly), restored or permanently deleted, or only hidden from the active workspace (protected
evidence too; nothing moves). A fresh library can be started as a focused workspace, and versions of several libraries can be combined into one
(*Combine versions from several libraries* on the Capabilities page). Registered
versions, the evidence they came from, and anything a manifest, trained model, replay or recorded result names are always kept. See
[workspace-management.md](workspace-management.md).
