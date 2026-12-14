# capabilities/

Tracked, curated capability libraries with their manifests, discovery evidence and provenance. Everything here is read-only through the Lab:
new discovery, registration and manifests are written to `runs/` (git-ignored). Installation (`bootstrap.py`) only installs dependencies and
builds the engine; it does not regenerate anything here.

```
capabilities/
  libraries/              skill libraries in the library's own layout (index, skills/<id>/v<N>/{skill.py,record.json}, manifests/)
  manifests/              mixed-tier manifests that name capabilities across libraries (mixed_<manifest_hash>.json)
  evidence/               evaluation evidence for the bundled sets
  provenance/             the discovery records behind a human-refined capability
  locations.json          historical runs/... location -> bundled copy (see below)
```

## What is bundled

| Library | Capability | Origin | Status |
|---|---|---|---|
| `ra_experimental_library` | `exp_001@v1` `ra_safe_pellet_0_s1` | LLM discovery (qwen2.5-coder:7b), reward-aligned sweep | experimental; not accepted or production-eligible |
| `safe_looping_h60_library` | `pred_001@v1` `safe_looping_h60` | human refinement (HORIZON 20 -> 60) of the LLM `safe_pellet_gain_predictor` | human reference; not discovered by an LLM |
| `abstain_escape_h40_library` | `pred_002@v1` `abstain_escape_h40` | human reference | human reference |
| `stage3_experimental_library` | `exp_001@v1` `qwen_nav_endgame`, `exp_002@v1` `qwen_danger_avoid`, `exp_003@v1` `chase_edible` | LLM discovery (qwen2.5-coder:7b) | weaker experiments, kept available. **Not validated, not production-qualified.** |

Capability sets (action order is part of the identity):

| Set | Manifest hash | Actions 5, 6, 7 |
|---|---|---|
| 1-capability | `b8f88bdc8ec02a3b97e1f2e9e2020bc894fb7fa04996ff6e42d00a14caf88d69` (`libraries/ra_experimental_library/manifests/`) | `exp_001@v1` |
| 2-capability | `ea04a754d301f01fd20b73bfcb83c01ae531faa994ba840ee6047f012cbab52c` (`manifests/`) | `exp_001@v1`, `pred_001@v1` |
| 3-capability | `634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a` (`manifests/`) | `exp_001@v1`, `pred_001@v1`, `pred_002@v1` |

`evidence/strict_v2_a2_50k_marginal.json` is the marginal-contribution evaluation of the strongest 3-capability model. `provenance/` holds the
discovery record and source of the LLM capability `pred_001` was refined from (`original_sha256` in its record).

## Why the manifests still say `runs/...`

A mixed manifest's hash covers each row's `library` string, for example `runs/ra_experimental_library`. Rewriting it would change the hash
and the identity of every model trained with it. The files are therefore byte-identical to the originals, and `locations.json` maps the
recorded location to the bundled copy. `skillforge.skills.library.resolve_path` uses it only when the recorded path does not exist on the
machine, so a local `runs/` copy always wins. Hashes, `library_id`, origin and tier are still verified on the loaded content.

## Rules

- Source hashes, action order and versions are never changed. A different version or order is a new set, not an edit.
- Add a capability by registering it in a library under `runs/`, then curate it here deliberately. Do not copy `runs/` wholesale.
- Duplicate copies of an implementation do not belong here. `diagnostics/reproduce_3cap.py` reads its sources from `libraries/`.
- Line endings are fixed by `.gitattributes` (`capabilities/** -text`).
