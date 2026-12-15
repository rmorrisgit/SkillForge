# Public-only deployment

SkillForge can run as a read-only public site that serves only the **Replays** (`/`), **Models** (`/models`) and **Discoveries** (`/discoveries`) pages.

## Turning it on

Set `SKILLFORGE_PUBLIC=1` (also `true`, `yes` or `on`), or pass `--public`:

```
SKILLFORGE_PUBLIC=1 python -m lab.server
python -m lab.server --public --port 8080
```

Without either, the server runs in full Lab mode exactly as before.

## What public mode allows

The rules are in `lab/public_mode.py`. Anything not listed is denied.

- **Pages and files:** the three public pages and the files they load: the viewer scripts and styles, `public/*`, the WASM cores, `replays/*.json`, Chart.js under `vendor/`, `favicon.svg` and `heatoverlay.js`. `/healthz` returns `ok`.
- **APIs (GET only):** `library`, `library/<id>`, `library/reward-objectives`, `library/replay/<id>/<file>.json`, `skills`, `skills/{detail,source,code,evaluation}`, `capsets`, `capsets/detail`, `compare`, `games/<run>[/<file>.json]`, `heatmaps[/<run>/<file>]`, `replay/rewards`.

## What it denies

- **Lab pages and scripts:** `experiments.html`, `library.html`, `runs.html`, `lab.js` and the rest answer 404. So does every other API route, including `state`, `info`, `jobs`, `discovery`, `workspace`, `console`, `capabilities`, `configs`, and the library and skills exports.
- **Writes:** every POST, PUT, DELETE, PATCH and OPTIONS request answers 405. Nothing can queue, start, stop or reorder a training, evaluation, discovery, heatmap or replay job, or import, archive or delete anything.
- **Lab button:** the Replays page is served without its Lab link. The shared navigation shows the link only when `/api/state` answers, which it never does in this mode.
- **Response headers:** public mode adds `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: same-origin`.

## Runtime

- **Dependencies:** `requirements-public.txt` lists numpy only. torch, gymnasium and stable-baselines3 are not needed; `tests/test_public_mode.py` checks that none of them is imported.
- **Address:** the server listens on `0.0.0.0:$PORT`. Override with `--host`, `--port` or `SKILLFORGE_HOST`.
- **Exact reward reconstruction:** the Replays page's Rewards tab can't do exact reconstruction without the training stack, so the endpoint answers 503 and the page shows its existing "unavailable" message.

## Render

`render.yaml` is a Render Blueprint (New > Blueprint, then pick the repository). It sets up:

- **Build:** `pip install -r requirements-public.txt && python deploy/build_public.py`. The build script installs the pinned Zig compiler, builds the two WASM cores, and downloads the pinned, hash-checked Chart.js. These files are git-ignored, so the server can't use committed copies.
- **Start:** `python -m lab.server --public`, with health check `/healthz`.

What the site shows comes from the committed data: `reference_runs/`, `capabilities/` and the replays listed in `pacman_gym/web/replays/index.json`. Render's disk is not persistent, and `runs/` starts empty there.

## Tests

```
python -m unittest tests.test_public_mode
```
