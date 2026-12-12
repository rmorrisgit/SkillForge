"""Merge capability_screen directories (same arms) into one, renumbering state ids, so `capability_screen analyze` runs on the union.

    python -m diagnostics.screen_merge OUT DIR [DIR ...]"""
import json
import os
import sys


def main(out, dirs):
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "branches.jsonl")):
        raise SystemExit(f"{out} exists")
    fs, fb = open(os.path.join(out, "states.jsonl"), "w"), open(os.path.join(out, "branches.jsonl"), "w")
    offset, manifest = 0, None
    for d in dirs:
        m = json.load(open(os.path.join(d, "manifest.json")))
        if manifest is None:
            manifest = dict(m, merged_from=[], policies=[])
        assert [a["sha256"] for a in m["arms"]] == [a["sha256"] for a in manifest["arms"]], "arms differ"
        manifest["merged_from"].append(d)
        manifest["policies"] += m["policies"]
        top = -1
        for r in map(json.loads, open(os.path.join(d, "states.jsonl"))):
            top = max(top, r["id"])
            r["id"] += offset
            fs.write(json.dumps(r) + "\n")
        for b in map(json.loads, open(os.path.join(d, "branches.jsonl"))):
            b["state"] += offset
            fb.write(json.dumps(b) + "\n")
        offset += top + 1
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
