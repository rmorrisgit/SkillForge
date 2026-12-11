// SkillForge Lab · heatmap overlay: one layer of a heatmap (skillforge/heatmap.py, runs/<run>/heatmaps/*.json) drawn on top of
// a game board. Shared by the Runs page (layer names, colors, place names) and the replay viewer (the Replay page and the home page).
// Works as a plain <script> and as an ES module import; either way it defines globalThis.HeatOverlay. The heatmap list comes
// from the Lab server's /api/heatmaps, so the overlay is only offered when a page is served by the Lab.

(function () {
    const ROWS = 31, COLS = 28, TILE = 8;
    const STORE = "skillforge.overlay.";
    const LAYERS = [
        { key: "visits", label: "Where it goes", unit: "steps per game",
          help: "How many steps per game Pac-Man spent on each tile. Bright corridors are his usual routes; dark ones he rarely uses." },
        { key: "deaths", label: "Deaths", unit: "deaths per game",
          help: "Where lives were lost: the tile Pac-Man was on when a ghost caught him." },
        { key: "pellets_left", label: "Pellets left", unit: "of games", pct: true,
          help: "Pellets still uneaten when the game ended (in the level it ended in), as the share of games. These are the spots the policy fails to clear." },
        { key: "close_calls", label: "Close calls", unit: "steps per game",
          help: "Steps with a dangerous ghost (chasing or scattering, not frightened) within 2 tiles of Pac-Man." },
        { key: "reversals", label: "Turn-backs", unit: "per game",
          help: "Times Pac-Man turned back the way he came. Many in one place means dithering back and forth." },
        { key: "stops", label: "Standing still", unit: "steps per game",
          help: "Steps Pac-Man stood still against a wall." },
    ];
    const POLICY_NAMES = { final: "final model", pathfinding: "pathfinding controller", random: "random moves" };

    function steps(v) {
        if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 === 0 ? 0 : 2).replace(/\.?0+$/, "") + "M";
        return v >= 1e3 ? (v / 1e3).toFixed(0) + "k" : String(v);
    }

    function policyName(p) {
        if (POLICY_NAMES[p]) return POLICY_NAMES[p];
        const m = /^ckpt(\d+)$/.exec(p || "");
        return m ? `checkpoint ${steps(Number(m[1]))}` : p;
    }

    function games(n) { return `${n} game${n === 1 ? "" : "s"}`; }

    function fileLabel(f) { return `${f.run} · ${policyName(f.policy)} · ${f.suite} · ${games(f.episodes)}`; }

    // a rough place name for a tile, so a tile reads without counting rows
    function area(r, c) {
        if (r === 14 && (c <= 5 || c >= 22)) return c <= 5 ? "left tunnel" : "right tunnel";
        if (r >= 12 && r <= 16 && c >= 10 && c <= 17) return "ghost house";
        if (r === 23 && (c === 13 || c === 14)) return "start";
        const v = r <= 9 ? "top" : r <= 20 ? "middle" : "bottom";
        const h = c <= 8 ? "left" : c <= 18 ? "centre" : "right";
        return v === "middle" && h === "centre" ? "centre" : `${v} ${h}`;
    }

    // a classic heatmap ramp: dark red, red, orange, yellow, pale yellow. Each step is lighter than the one before, so "more"
    // still reads as "brighter" on the dark maze (and in grey). a0 + a1 = opacity at the top
    const RAMP = [[100, 0, 0], [190, 10, 10], [240, 40, 20], [255, 140, 0], [255, 230, 90]];
    function heatColor(t, a0 = 0.35, a1 = 0.65) {
        const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1), k = Math.min(RAMP.length - 2, Math.floor(x)), f = x - k;
        const c = RAMP[k].map((v, i) => Math.round(v + (RAMP[k + 1][i] - v) * f));
        return `rgba(${c[0]},${c[1]},${c[2]},${(a0 + a1 * t).toFixed(3)})`;
    }

    function layerOf(key) { return LAYERS.find((x) => x.key === key) || LAYERS[1]; }

    function perGame(h, key) {
        const n = h.episodes || 1;
        return h.layers[key].map((v) => v / n);
    }

    function valueText(v, L) {
        if (L.pct) return `${(100 * v).toFixed(0)}% ${L.unit}`;
        return `${v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2)} ${L.unit}`;
    }

    // the layer as a 224 x 248 image (8 game pixels per tile), on a straight scale (most tiles red, the hottest yellow); a board draws it
    // on the black floor before the walls, pellets and sprites, so the heat can be strong without hiding anything
    const images = new WeakMap();
    function image(h, key) {
        let byKey = images.get(h);
        if (!byKey) images.set(h, (byKey = new Map()));
        if (byKey.has(key)) return byKey.get(key);
        const values = perGame(h, key), max = Math.max(0, ...values);
        const canvas = document.createElement("canvas");
        canvas.width = COLS * TILE; canvas.height = ROWS * TILE;
        const ctx = canvas.getContext("2d");
        for (let i = 0; i < values.length; i++) {
            if (!max || values[i] <= 0) continue;
            ctx.fillStyle = heatColor(Math.min(1, values[i] / max), 0.75, 0.25);
            ctx.fillRect((i % COLS) * TILE, Math.floor(i / COLS) * TILE, TILE, TILE);
        }
        const out = { canvas, values, max, layer: layerOf(key), h };
        byKey.set(key, out);
        return out;
    }

    // draw an image() onto a board whose context is in game pixels with the maze's top-left corner at (0, 0)
    function draw(ctx, overlay) {
        if (!overlay) return;
        ctx.save();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(overlay.canvas, 0, 0);
        ctx.restore();
    }

    async function getJson(path) {
        const res = await fetch(path);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
    }

    const loaded = new Map();
    async function load(run, file) {
        const k = `${run}/${file}`;
        if (!loaded.has(k)) loaded.set(k, getJson(`/api/heatmaps/${encodeURIComponent(run)}/${encodeURIComponent(file)}`)
            .catch((e) => { loaded.delete(k); throw e; }));
        return loaded.get(k);
    }

    // the heatmap that best fits a run: its own model at that checkpoint, then its own model, then anything of that run
    function pick(files, run, checkpoint) {
        const policy = checkpoint === undefined || checkpoint === null ? null : checkpoint === "final" ? "final" : `ckpt${checkpoint}`;
        const mine = files.filter((f) => f.run === run);
        const most = (list) => list.slice().sort((a, b) => (b.episodes || 0) - (a.episodes || 0))[0];
        return most(mine.filter((f) => policy && f.policy === policy)) || most(mine.filter((f) => f.kind !== "reference"))
            || most(mine) || null;
    }

    // Controls on a page: a checkbox, a heatmap picker, a layer picker and a legend. onChange() runs whenever the overlay
    // to draw changes (current() is then the new one, or null when the overlay is off or nothing is loaded).
    // store: where the page keeps its on/off and layer choice (pages with their own heatmap keep their own);
    // defaultOn: whether it starts switched on before the user has chosen.
    function controls({ on, file, layer, legend, note, onChange, store = STORE, defaultOn = false }) {
        let files = [], run = null, checkpoint = null, overlay = null, chosen = false;
        const savedOn = localStorage.getItem(store + "on");
        on.checked = savedOn === null ? defaultOn : savedOn === "1";
        layer.replaceChildren(...LAYERS.map((L) => new Option(L.label, L.key)));
        layer.value = layerOf(localStorage.getItem(store + "layer") || "deaths").key;

        function fillFiles() {
            const keep = file.value;
            file.replaceChildren();
            if (!files.length) { file.append(new Option("no heatmaps yet", "")); file.disabled = true; return; }
            file.disabled = false;
            const groups = [["This run", files.filter((f) => f.run === run)], [run ? "Other runs" : "Heatmaps", files.filter((f) => f.run !== run)]];
            for (const [name, list] of groups) {
                if (!list.length) continue;
                const g = document.createElement("optgroup"); g.label = name;
                for (const f of list) g.append(new Option(fileLabel(f), `${f.run}/${f.file}`));
                file.append(g);
            }
            const best = pick(files, run, checkpoint);
            // nothing of this run (or a game that does not name its run): show no heatmap rather than another run's, which would
            // look like this game's. The list still offers every heatmap, so another run can be picked on purpose to compare.
            if (!best) file.prepend(new Option(run ? "none: no heatmap of this run" : "none", ""));
            const has = (v) => [...file.options].some((o) => o.value === v);
            // keep the user's choice while it still exists and still belongs to the same run as the board, else the best fit
            if (chosen && has(keep) && (!best || keep.startsWith(run + "/"))) file.value = keep;
            else { file.value = best ? `${best.run}/${best.file}` : ""; chosen = false; }
        }

        function showLegend() {
            legend.replaceChildren();
            if (note) note.textContent = "";
            if (!on.checked) return;
            if (!files.length) {
                if (note) note.textContent = "No heatmaps yet. The Lab makes them when a run finishes "
                                             + "(or: python -m skillforge.heatmap runs/<run>).";
                return;
            }
            if (!overlay) {
                if (note && !file.value) note.textContent = run
                    ? `${run} has no heatmap here yet. Pick another run's in the list to compare.`
                    : "This game does not say which run it is from. Pick a heatmap in the list to compare.";
                return;
            }
            const L = overlay.layer, ramp = document.createElement("span");
            ramp.className = "overlay-ramp";
            ramp.style.background = `linear-gradient(90deg,${Array.from({ length: 11 }, (_, i) => heatColor(i / 10, 0.75, 0.25)).join(",")})`;
            legend.append(L.pct ? "0%" : "0", ramp, overlay.max ? valueText(overlay.max, L) : "nothing recorded");
            if (note && overlay.h.run !== run) note.textContent = run
                ? `This heatmap is from another run (${overlay.h.run}), not ${run}.`
                : `This heatmap is from ${overlay.h.run}; this game does not say which run it is from.`;
        }

        async function update() {
            overlay = null;
            const k = file.value;
            if (on.checked && k) {
                const [r, f] = k.split("/");
                try { overlay = image(await load(r, f), layer.value); }
                catch (e) { if (note) note.textContent = `Cannot load heatmap ${k}: ${e.message}`; }
                if (file.value !== k) return;            // a newer choice is loading
            }
            showLegend();
            onChange();
        }

        async function refresh() {
            try { files = (await getJson("/api/heatmaps")).files || []; }
            catch { files = []; }
            fillFiles();
            await update();
        }

        on.addEventListener("change", () => { localStorage.setItem(store + "on", on.checked ? "1" : "0"); on.checked ? refresh() : update(); });
        layer.addEventListener("change", () => { localStorage.setItem(store + "layer", layer.value); update(); });
        file.addEventListener("change", () => { chosen = true; update(); });

        return {
            refresh,
            current: () => overlay,
            // the board now shows this run (and model checkpoint, when known): offer its heatmaps first
            setRun(name, ck) {
                if (name === run && ck === checkpoint) return;
                if (name !== run || (ck ?? null) !== checkpoint) chosen = false;   // another model: show its heatmap
                run = name; checkpoint = ck ?? null;
                fillFiles(); update();
            },
        };
    }

    globalThis.HeatOverlay = { ROWS, COLS, LAYERS, POLICY_NAMES, policyName, games, fileLabel, area, heatColor, layerOf, perGame,
                               valueText, image, draw, load, pick, controls };
})();
