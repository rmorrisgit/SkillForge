// A recording is identified by its retrieval address, not by its basename, model or episode number.
const FILE = /^[A-Za-z0-9][A-Za-z0-9._-]*\.json$/;

export function recordingUrl(value) {
    if (typeof value !== "string") return null;
    const scoped = /^\/api\/library\/replay\/((?:(?:imported|reference|local):)?[A-Za-z0-9][A-Za-z0-9._-]*)\/([A-Za-z0-9][A-Za-z0-9._-]*\.json)$/.exec(value);
    if (scoped) return `/api/library/replay/${scoped[1].includes(":") ? scoped[1] : `imported:${scoped[1]}`}/${scoped[2]}`;
    const game = /^\/api\/games\/([A-Za-z0-9][A-Za-z0-9._-]*)\/([A-Za-z0-9][A-Za-z0-9._-]*\.json)$/.exec(value);
    if (game) return value; // Legacy run-name URL: its owner is resolved against the catalogue below.
    return value.startsWith("/replays/") && FILE.test(value.slice(9)) ? value : null;
}

export function recordingRef(row, owner = null) {
    if (!row) return null;
    const query = new URLSearchParams(String(row.url || "").split("?")[1] || "");
    const explicit = row.fetch_url || row.recording_id || query.get("replay_url");
    const file = query.get("replay") || row.file || "";
    const id = explicit ? recordingUrl(explicit) : (recordingUrl(row.url) || (FILE.test(file) ? `/replays/${file}` : null));
    if (!id) return null;
    const ownerId = row.owner_id ?? owner?.id ?? null;
    return { ...row, recording_id: id, fetch_url: id, file: row.file || id.split("/").pop(),
             owner_id: ownerId, owner_name: row.owner_name ?? owner?.name ?? null,
             owner_display_name: row.owner_display_name ?? owner?.display_name ?? row.owner_name ?? owner?.name ?? null };
}

export function catalogueRecordings(entries) {
    const records = new Map();
    for (const owner of entries || []) {
        for (const row of owner.replays || []) {
            const ref = recordingRef(row, owner);
            if (!ref) continue;
            const old = records.get(ref.recording_id);
            // A global indexed recording may also appear under a bundled example. Prefer its verified owner.
            if (!old || (!old.classification && ref.classification)) records.set(ref.recording_id, ref);
        }
    }
    return [...records.values()];
}

export function findRecording(records, key) {
    const id = recordingUrl(key);
    const legacy = /^\/api\/games\/([^/]+)\/([^/]+)$/.exec(id || "");
    if (legacy) {
        const [_, run, file] = legacy;
        return records.find(r => r.recording_id === `/api/library/replay/local:${run}/${file}`)
            || records.find(r => r.recording_id === `/api/library/replay/reference:${run}/${file}`) || null;
    }
    if (id) return records.find(r => r.recording_id === id) || null;
    const matches = records.filter(r => r.file === key);
    return matches.length === 1 ? matches[0] : null;
}

export function replayWatchHref(row) {
    const ref = recordingRef(row);
    if (!ref) return null;
    return ref.fetch_url.startsWith("/replays/")
        ? `/?mode=replay&replay=${encodeURIComponent(ref.file)}`
        : `/?mode=replay&replay_url=${encodeURIComponent(ref.fetch_url)}`;
}

export function ownerRecordings(records, model, owners = []) {
    if (!model) return [];
    if (model.id) return (records || []).filter(r => r.owner_id === model.id && replayWatchHref(r));
    if (!model.name) return [];
    const matches = (owners || []).filter(e => e.name === model.name);
    if (matches.length !== 1) return [];
    const ownerId = matches[0].id;
    return (records || []).filter(r => r.owner_id === ownerId && replayWatchHref(r));
}

export function sameCheckpoint(replay, row) {
    if (replay.suite !== row.suite || (row.evalHash && replay.eval_hash !== row.evalHash)) return false;
    if (row.checkpoint == null || replay.checkpoint == null || String(row.checkpoint) !== String(replay.checkpoint)) return false;
    return row.at == null || (replay.timesteps != null && Number(replay.timesteps) === Number(row.at));
}
