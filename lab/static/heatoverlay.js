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

    // Controls on a page: a checkbox, a layer picker, a picker of the board's run's heatmaps (`file`) and a legend. The picker starts on
    // the heatmap of the model on the board (pick()). onChange() runs whenever the overlay
    // to draw changes (current() is then the new one, or null when the overlay is off or nothing is loaded).
    // store: where the page keeps its on/off and layer choice (pages with their own heatmap keep their own);
    // defaultOn: whether it starts switched on before the user has chosen.
    // name (optional): an element that names the heatmap being drawn (run · model · suite · games, and its file).
    function controls({ on, file, fileWrap = null, layer, legend, note, name, onChange, store = STORE, defaultOn = false }) {
        let files = [], run = null, runDisplayName = null, checkpoint = null, evalContext = null, overlay = null, chosenSource = null, reqSeq = 0;

        function protocolMatches(f, ctx) {
            if (!ctx) return true;
            if (ctx.evalHash && f.eval_hash && f.eval_hash !== ctx.evalHash) return false;
            if (ctx.maxEpisodeSteps && f.max_episode_steps && Number(f.max_episode_steps) !== Number(ctx.maxEpisodeSteps)) return false;
            if (ctx.extendedEvaluation && !f.eval_hash && !f.max_episode_steps) return false;
            return true;
        }
        const savedOn = localStorage.getItem(store + "on");
        let wantOn = savedOn === null ? defaultOn : savedOn === "1";          // the user's on/off choice; the box itself is off until a heatmap is chosen
        // the layer picker starts on a blank placeholder (nothing is chosen for the user); a layer the user chose on an earlier visit and the
        // page keeps (store) is restored
        const placeholder = new Option("Select heatmap\u2026", "");
        placeholder.disabled = true;
        layer.replaceChildren(placeholder, ...LAYERS.map((L) => new Option(L.label, L.key)));
        const savedLayer = localStorage.getItem(store + "layer");
        let wantLayer = LAYERS.some((L) => L.key === savedLayer) ? savedLayer : "";   // the user's layer choice, kept while a run has no heatmap
        layer.value = wantLayer;

        // No heatmap of this run: the layer picker says so and is disabled, like the overlay checkbox. With one, the picker is enabled
        // (on "Select heatmap…" until a layer is chosen) and the checkbox only once a layer is chosen.
        function syncOverlayBox() {
            const available = Boolean(file.value);
            placeholder.textContent = available ? "Select heatmap\u2026" : "No heatmap available";
            layer.disabled = !available;
            layer.value = available ? wantLayer : "";
            const ready = available && Boolean(layer.value);
            on.disabled = !ready;
            on.checked = ready && wantOn;
        }

        // The list offers only the heatmaps of the run on the board (its final model, its checkpoints, other suites and its reference
        // policies), never another run's, which would look like this game's. It starts on the best fit (pick()); hidden when there is none.
        function fillFiles() {
            const keep = file.value;
            const runFiles = run ? files.filter((f) => f.run === run) : [];
            const mine = runFiles.filter((f) => protocolMatches(f, evalContext));
            const order = (f) => (f.policy === "final" ? -1 : /^ckpt(\d+)$/.test(f.policy || "") ? Number(f.policy.slice(4)) : Infinity);
            mine.sort((a, b) => (a.kind === "reference") - (b.kind === "reference") || order(b) - order(a) || String(a.suite).localeCompare(String(b.suite)) || String(b.created || "").localeCompare(String(a.created || "")));
            const keyCounts = new Map();
            for (const f of mine) {
                const k = `${f.policy}|${f.suite}|${f.episodes}`;
                keyCounts.set(k, (keyCounts.get(k) || 0) + 1);
            }
            const optionLabel = (f) => {
                const base = `${policyName(f.policy)} · ${f.suite} · ${games(f.episodes)}`;
                const dup = (keyCounts.get(`${f.policy}|${f.suite}|${f.episodes}`) || 0) > 1;
                if (!dup) return base;
                const tag = f.created || f.heatmap_id || f.file;
                return `${base} · ${tag}`;
            };
            file.replaceChildren(...mine.map((f) => new Option(optionLabel(f), `${f.run}/${f.file}`)));
            if (fileWrap) fileWrap.hidden = !mine.length;
            file.hidden = !mine.length;
            file.disabled = mine.length < 2;
            file.title = mine.length ? `Evaluation heatmaps of ${runDisplayName || run} (${mine.length})` : "";
            const best = pick(mine, run, checkpoint);
            // Preserve the user's evaluation source if it remains valid for this model (exact file on same model,
            // or same policy+suite on another model); otherwise fall back to the new model's best fit.
            if (keep && mine.some((f) => `${f.run}/${f.file}` === keep)) {
                file.value = keep;
            } else if (chosenSource) {
                const match = mine.find((f) => f.policy === chosenSource.policy && f.suite === chosenSource.suite);
                file.value = match ? `${match.run}/${match.file}` : (best ? `${best.run}/${best.file}` : "");
            } else {
                file.value = best ? `${best.run}/${best.file}` : "";
            }
            syncOverlayBox();
        }

        function showLegend(errorText = "") {
            legend.replaceChildren();
            if (note) note.textContent = "";
            if (name) { name.textContent = ""; name.title = ""; }
            if (errorText) {
                if (note) note.textContent = errorText;
                return;
            }
            if (!file.value) {
                if (note && run) {
                    const hasAnyForRun = files.some((f) => f.run === run);
                    if (hasAnyForRun && evalContext?.extendedEvaluation && evalContext?.maxEpisodeSteps) {
                        note.textContent = `No heatmap available for this evaluation protocol (${Number(evalContext.maxEpisodeSteps).toLocaleString("en-US")} max steps).`;
                    } else if (hasAnyForRun && evalContext?.evalHash) {
                        note.textContent = "No heatmap available for this evaluation protocol.";
                    } else {
                        note.textContent = "No heatmap available for this model.";
                    }
                }
                return;
            }
            if (!on.checked) return;
            if (!overlay) return;
            const L = overlay.layer, ramp = document.createElement("span");
            ramp.className = "overlay-ramp";
            ramp.style.background = `linear-gradient(90deg,${Array.from({ length: 11 }, (_, i) => heatColor(i / 10, 0.75, 0.25)).join(",")})`;
            legend.append(L.pct ? "0%" : "0", ramp, overlay.max ? valueText(overlay.max, L) : "nothing recorded");
            // which of the run's heatmaps is drawn: the replay's own model when it has one, else the run's best match
            const f = files.find((x) => `${x.run}/${x.file}` === file.value);
            const want = checkpoint === null ? null : checkpoint === "final" ? "final" : `ckpt${checkpoint}`;
            if (name && f) {
                const dup = files.filter((x) => x.run === f.run && x.policy === f.policy && x.suite === f.suite && x.episodes === f.episodes).length > 1;
                const tag = dup ? ` · ${f.created || f.heatmap_id || f.file}` : "";
                const label = `${runDisplayName || f.run} · ${policyName(f.policy)} · ${f.suite} · ${games(f.episodes)}${tag}`;
                name.textContent = `Heatmap: ${label}`;
                name.title = `runs/${f.run}/heatmaps/${f.file}`;
            }
            if (!note) return;
            note.textContent = (f ? f.run !== run : overlay.h.run !== run) ? `This heatmap is from another run (${f ? f.run : overlay.h.run}), not ${runDisplayName || run}.`
                : f && want && f.policy !== want ? (chosenSource ? `Not this replay's model (${policyName(want)}).`
                    : `No heatmap of this replay's ${policyName(want)} yet; showing the ${policyName(f.policy)}'s.`)
                : "";
        }

        async function update() {
            const seq = ++reqSeq;
            const hadOverlay = Boolean(overlay);
            overlay = null;
            syncOverlayBox();
            const k = file.value, lkey = layer.value;
            if (!on.checked || !k || !lkey) {
                showLegend();
                onChange();
                return;
            }
            // Clear any previous model's overlay immediately while the new heatmap loads.
            if (hadOverlay) onChange();
            const [r, f] = k.split("/");
            let errText = "";
            try {
                const h = await load(r, f);
                if (seq !== reqSeq || !on.checked || file.value !== k || layer.value !== lkey) return;
                if (h?.layers && Array.isArray(h.layers[lkey])) overlay = image(h, lkey);
                else errText = `Heatmap layer "${layerOf(lkey).label}" is unavailable for this evaluation source.`;
            } catch (e) {
                if (seq !== reqSeq) return;
                errText = `Cannot load heatmap ${k}: ${e.message}`;
            }
            showLegend(errText);
            onChange();
        }

        async function refresh(prefetched = null) {
            try {
                const data = prefetched && typeof prefetched === "object" ? prefetched : await getJson("/api/heatmaps");
                files = Array.isArray(data?.files) ? data.files : [];
            } catch { files = []; }
            fillFiles();
            await update();
        }

        on.addEventListener("change", () => {
            wantOn = on.checked;
            localStorage.setItem(store + "on", wantOn ? "1" : "0");
            update();
        });
        layer.addEventListener("change", () => {
            wantLayer = layer.value;
            localStorage.setItem(store + "layer", layer.value);
            if (layer.value) {
                wantOn = true;
                localStorage.setItem(store + "on", "1");
            }
            update();
        });
        file.addEventListener("change", () => {
            const f = files.find((x) => `${x.run}/${x.file}` === file.value);
            chosenSource = f ? { policy: f.policy, suite: f.suite, key: file.value } : null;
            update();
        });
        syncOverlayBox();

        return {
            refresh,
            current: () => overlay,
            // the board now shows this run (and model checkpoint, when known): offer its compatible heatmaps only
            setRun(name, ck, displayName = null, nextEvalContext = null) {
                const nextRun = name || null, nextCk = ck ?? null, nextDisp = displayName || null;
                const prevKey = evalContext ? `${evalContext.evalHash || ""}|${evalContext.maxEpisodeSteps || ""}|${Boolean(evalContext.extendedEvaluation)}` : "";
                const nextKey = nextEvalContext ? `${nextEvalContext.evalHash || ""}|${nextEvalContext.maxEpisodeSteps || ""}|${Boolean(nextEvalContext.extendedEvaluation)}` : "";
                if (nextRun === run && nextCk === checkpoint && nextDisp === runDisplayName && nextKey === prevKey) return;
                run = nextRun; checkpoint = nextCk; runDisplayName = nextDisp; evalContext = nextEvalContext || null;
                fillFiles();
                update();
            },
        };
    }

    globalThis.HeatOverlay = { ROWS, COLS, LAYERS, POLICY_NAMES, policyName, games, fileLabel, area, heatColor, layerOf, perGame,
                               valueText, image, draw, load, pick, controls };
})();
