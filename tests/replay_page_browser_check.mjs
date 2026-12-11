// Headless browser check of the replay viewer on BOTH of its pages, via the DevTools protocol (Node 22+, no packages):
//   node tests/replay_page_browser_check.mjs <browser.exe> <lab url, e.g. http://127.0.0.1:8031> <standalone url, e.g. http://127.0.0.1:8032> <screenshot dir>
//   Lab page          <lab>/replay.html            the viewer inside the Lab (header, navigation, Lab styling)
//   Lab home page     <lab>/?mode=replay           the standalone page, served by the Lab at its root (heatmap overlay available)
//   Standalone        <standalone>/?mode=replay    the standalone page served on its own by python -m pacman_gym.serve (no Lab)
// All three run the same module (pacman_gym/web/viewer.mjs); the same checks run on each, and the observable state is compared across them.
// Needs a running Lab server and a running pacman_gym.serve. It never queues or starts anything.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, readdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const [browserPath, labBase, soloBase, shotDir] = process.argv.slice(2);
const port = 9347;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "rp_cdp_"))}`, "--window-size=1440,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0, passed = 0;
const kill = () => { if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); else proc.kill(); };
setTimeout(() => { console.log("TIMEOUT: the browser check did not finish in 6 minutes"); kill(); process.exit(2); }, 360000).unref();
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`); if (ok) passed++; else failed++; };

// the replay to open: the 5th argument, else the research checkout's bundled replay, else the first replay in pacman_gym/web/replays/
const replayFiles = readdirSync(join(ROOT, "pacman_gym", "web", "replays")).filter((n) => n.endsWith(".json") && !n.startsWith("index"));
const isHybridReplay = (f) => { try { const j = JSON.parse(readFileSync(join(ROOT, "pacman_gym", "web", "replays", f), "utf8")); return !!(j.hybrid || j.telemetry?.hybrid || j.telemetry?.decisions); } catch { return false; } };
// the checks below expect a standard (five-action) replay: prefer one without skill telemetry
const BUNDLED = process.argv[6] || (replayFiles.includes("speedrun_seed3_600000_det_noop30_ep2.json") ? "speedrun_seed3_600000_det_noop30_ep2.json"
    : replayFiles.find((f) => !isHybridReplay(f)) || replayFiles[0]);
if (!BUNDLED) {
    console.log("NEEDS: a replay in pacman_gym/web/replays/ (record one from a trained model: python -m skillforge.replay record runs/<run>, or Record replay in the Lab); nothing was checked");
    kill(); process.exit(3);
}
const IDS = ["tabs", "mode-baseline", "mode-replay", "hud", "c", "baseline-panel", "fast", "replay-panel", "replay-select", "replay-file", "replay-meta", "play", "restart",
    "speed", "timeline", "heat-row", "heat-on", "heat-layer", "heat-file", "heat-legend", "heat-note", "replay-action", "replay-skill", "probs", "replay-extra",
    "replay-verify", "replay-result", "activity", "act-toggle", "act-info-line", "act-info", "act-summary", "act-modes", "act-mode-moves", "act-mode-moments",
    "act-mode-skills", "act-note", "act-feed", "act-earlier", "act-rows", "act-empty", "act-latest"];
// a replay that carries skill telemetry (hybrid), if this checkout has one
const webReplays = join(ROOT, "pacman_gym", "web", "replays");
let hybridReplay = null;
for (const f of readdirSync(webReplays).filter((n) => n.endsWith(".json") && !n.startsWith("index"))) {
    try { const j = JSON.parse(readFileSync(join(webReplays, f), "utf8")); if (j.hybrid || j.telemetry?.hybrid || j.telemetry?.decisions) { hybridReplay = f; break; } } catch { /* ignore */ }
}

try {
    let targets = null;
    for (let i = 0; i < 50 && !targets; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); } }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r));
    let id = 0; const pending = new Map(); let errors = [], bad = [];
    ws.addEventListener("message", (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
        if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
        if (m.method === "Network.responseReceived" && m.params.response.status >= 400) bad.push(`${m.params.response.status} ${m.params.response.url.replace(/^https?:\/\/[^/]+/, "")}`);
        if (m.method === "Network.loadingFailed" && !m.params.canceled) bad.push(`failed ${m.params.errorText}`);
    });
    const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
    const js = async (expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }); return r.exceptionDetails ? `EXC ${r.exceptionDetails.text}` : r.result?.value; };
    const waitFor = async (expression, ms = 20000) => { for (let t = 0; t < ms; t += 200) { if (await js(expression)) return true; await sleep(200); } return false; };
    const shot = async (name) => { const s = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false }); writeFileSync(join(shotDir, name), Buffer.from(s.data, "base64")); };
    const open = async (url, ready) => { errors = []; bad = []; await send("Page.navigate", { url }); await sleep(500); if (ready) return waitFor(ready, 25000); return true; };
    await send("Runtime.enable"); await send("Page.enable"); await send("Network.enable");
    await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
    const ds = (k) => js(`document.body.dataset.${k} ?? ""`);
    const text = (i) => js(`document.getElementById(${JSON.stringify(i)}).textContent`);
    const click = (i) => js(`document.getElementById(${JSON.stringify(i)}).click()`);
    const seek = (v) => js(`(() => { const t = document.getElementById('timeline'); t.value = ${v}; t.dispatchEvent(new Event('input')); })()`);
    const speed = (v) => js(`(() => { const s = document.getElementById('speed'); s.value = '${v}'; s.dispatchEvent(new Event('change')); })()`);

    const pages = [
        { key: "lab", label: "Lab Replay page", url: (q) => `${labBase}/replay.html${q}`, inLab: true, heat: true, replays: `${labBase}/replays/` },
        { key: "labviewer", label: "Standalone page via the Lab (/)", url: (q) => `${labBase}/${q}`, inLab: false, heat: true, replays: `${labBase}/replays/` },
        { key: "solo", label: "Standalone page on its own", url: (q) => `${soloBase}/${q}`, inLab: false, heat: false, replays: `${soloBase}/replays/` },
    ];
    const observed = {};

    for (const P of pages) {
        const L = P.label;
        // ---- opening a bundled replay by direct link -----------------------------------------------------------------------
        const q = P.key === "lab" ? `?replay=${BUNDLED}` : `?mode=replay&replay=${BUNDLED}`;
        const ok = await open(P.url(q), "document.body.dataset.replayVerified");
        check(`${L}: a direct replay link opens and verifies in WASM`, ok && (await ds("replayVerified")) === "ok", String(await ds("replayVerified")));
        check(`${L}: the activity log was built`, await waitFor("document.body.dataset.activity === 'ok' || document.body.dataset.activity === 'hybrid'", 15000), String(await ds("activity")));
        check(`${L}: opens on the replay tab`, (await js("!document.getElementById('replay-panel').hidden && document.getElementById('baseline-panel').hidden")) === true);
        check(`${L}: the replay in the URL is the one selected`, (await js("document.getElementById('replay-select').value")) === BUNDLED);
        check(`${L}: every viewer element is present`, (await js(`${JSON.stringify(IDS)}.filter((i) => !document.getElementById(i))`)).length === 0,
            JSON.stringify(await js(`${JSON.stringify(IDS)}.filter((i) => !document.getElementById(i))`)));
        const options = await js("document.getElementById('replay-select').options.length");
        check(`${L}: the replay list is loaded`, options >= Math.min(5, replayFiles.length), String(options));
        check(`${L}: metadata, training line, probabilities and action text are shown`, (await js(`(() => document.getElementById('replay-meta').textContent.length > 40 && document.querySelector('#replay-meta .training') !== null && document.querySelectorAll('#probs .bar').length === 5 && document.getElementById('replay-action').textContent.startsWith('next action'))()`)) === true);
        check(`${L}: the verification line says the recording verifies`, (await text("replay-verify")).startsWith("Recording verified in WASM"));
        const heatVisible = await js("!document.getElementById('heat-row').hidden");
        check(`${L}: heatmap overlay controls ${P.heat ? "are offered (served by the Lab)" : "stay hidden (no Lab behind this page)"}`, P.heat ? heatVisible === true : heatVisible === false, String(heatVisible));

        // ---- layout and styling ----------------------------------------------------------------------------------------------
        const lay = await js(`(() => { const r = (i) => document.getElementById(i).getBoundingClientRect(); const c = r('c'), a = r('activity'), p = r('replay-panel');
            return JSON.stringify({ canvas: [Math.round(c.width), Math.round(c.height)], actLeft: Math.round(a.left), canvasRight: Math.round(c.right), panelW: Math.round(p.width),
              speedW: Math.round(r('speed').width), font: getComputedStyle(document.getElementById('hud')).fontFamily, bg: getComputedStyle(document.getElementById('c').parentElement).backgroundColor,
              header: !!document.querySelector('header.top nav a.active'), active: document.querySelector('header.top nav a.active')?.textContent ?? null,
              actVisible: !document.getElementById('activity').hidden, scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth }); })()`);
        const l = JSON.parse(lay);
        check(`${L}: the board is drawn full size (448 px) with the Activity panel beside it`, l.canvas[0] === 448 && l.actVisible && l.actLeft >= l.canvasRight, lay);
        check(`${L}: controls keep the viewer's own compact look (Lab form styling does not stretch them)`, l.speedW < 120 && /monospace|Consolas|Courier/i.test(l.font), `speed select ${l.speedW}px, ${l.font}`);
        check(`${L}: no horizontal overflow`, l.scrollW <= l.innerW + 1, `${l.scrollW} > ${l.innerW}`);
        if (P.inLab) check(`${L}: Lab header with Replay highlighted in the navigation`, l.header && l.active === "Replay", String(l.active));
        else check(`${L}: no Lab header on the standalone page`, !l.header);
        await shot(`replay_${P.key}_loaded.png`);

        // ---- playback to the end, with the recording compared against the engine ------------------------------------------
        await speed("20"); await click("play");
        check(`${L}: playback runs to the end and matches the recording`, await waitFor("Number(document.body.dataset.replayEnds || 0) > 0", 90000) && (await ds("replayEnd")) === "match", String(await ds("replayEnd")));
        const n = Number(await js("document.getElementById('timeline').max"));
        const endHud = await text("hud");
        check(`${L}: the HUD shows the end of the game`, /END$/.test(endHud), endHud);
        check(`${L}: the result line reports the recorded outcome`, (await text("replay-result")).startsWith("Playback end matches the recording"));
        check(`${L}: Activity shows every key moment at the end`, await js(`document.body.dataset.activityShown === document.body.dataset.activityTotal`));

        // ---- timeline, probabilities, activity panel modes -----------------------------------------------------------------
        await seek(Math.floor(n / 2));
        const mid = await text("hud"); const act = await text("replay-action");
        check(`${L}: seeking updates the HUD and the chosen action`, /^step \d+\/\d+/.test(mid) && /^step \d+: /.test(act), `${mid} | ${act}`);
        check(`${L}: the policy's probabilities are drawn with one chosen bar`, (await js("document.querySelectorAll('#probs .bar').length === 5 && document.querySelectorAll('#probs .bar.chosen').length === 1")) === true);
        check(`${L}: summary cells are shown`, (await js("document.querySelectorAll('#act-summary > div').length")) >= 3);
        observed[`${P.key}.mid`] = JSON.stringify({ hud: mid, act, probs: await js("[...document.querySelectorAll('#probs span')].map((e) => e.textContent).join(',')"),
            summary: await js("[...document.querySelectorAll('#act-summary > div')].map((e) => e.textContent).join('|')"), meta: await text("replay-meta"),
            rows: await js("document.querySelectorAll('#act-rows .arow').length"), verify: await text("replay-verify") });
        await click("act-mode-moments");
        check(`${L}: Key moments view lists events`, (await js("document.body.dataset.activityMode")) === "moments" && (await js("document.querySelectorAll('#act-rows .arow.event').length")) > 0);
        await click("act-mode-moves");
        check(`${L}: Moves view lists moves`, (await js("document.body.dataset.activityMode")) === "moves" && (await js("document.querySelectorAll('#act-rows .arow.move').length")) > 0);
        const hyb = (await ds("activity")) === "hybrid";
        check(`${L}: the Skills view is available exactly for hybrid replays`, (await js("document.getElementById('act-mode-skills').disabled")) === !hyb);
        const target = await js(`(() => { const r = document.querySelectorAll('#act-rows .arow'); const row = r[r.length >> 1]; const k = Number(row.dataset.k); row.click(); return k; })()`);
        check(`${L}: clicking an activity row seeks there and pauses`, (await js("Number(document.getElementById('timeline').value)")) === target && (await text("play")) === "Play", String(target));
        await click("act-toggle");
        check(`${L}: the Activity panel collapses`, (await js("document.getElementById('activity').classList.contains('collapsed') && getComputedStyle(document.getElementById('act-body')).display === 'none'")) === true);
        await click("act-toggle");
        check(`${L}: and expands again`, (await js("getComputedStyle(document.getElementById('act-body')).display !== 'none'")) === true);

        // ---- restart, speed, a different bundled replay, opening a file -------------------------------------------------------
        await click("restart");
        check(`${L}: Restart plays from the start`, await waitFor("Number(document.getElementById('timeline').value) < 40 && document.getElementById('play').textContent === 'Pause'", 5000));
        await click("play");
        const other = await js("[...document.getElementById('replay-select').options].map((o) => o.value).find((v) => v !== " + JSON.stringify(BUNDLED) + ")");
        await js(`(() => { const s = document.getElementById('replay-select'); s.value = ${JSON.stringify(other)}; s.dispatchEvent(new Event('change')); })()`);
        check(`${L}: another listed replay loads and verifies`, await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(other)} && document.body.dataset.replayVerified === 'ok'`, 20000), other);
        const bundledText = await js(`fetch(${JSON.stringify(P.replays + BUNDLED)}).then((r) => r.text())`);
        await js(`(() => { const dt = new DataTransfer(); dt.items.add(new File([${JSON.stringify(bundledText)}], "opened_from_disk.json", { type: "application/json" }));
            const i = document.getElementById('replay-file'); i.files = dt.files; i.dispatchEvent(new Event('change')); })()`);
        check(`${L}: opening a replay file from disk works`, await waitFor("document.body.dataset.replayFile === 'opened_from_disk.json' && document.body.dataset.replayVerified === 'ok'", 20000));
        await js(`(() => { const dt = new DataTransfer(); dt.items.add(new File(["{\\"format\\": \\"nope\\"}"], "bad.json")); const i = document.getElementById('replay-file'); i.files = dt.files; i.dispatchEvent(new Event('change')); })()`);
        check(`${L}: a malformed file is reported and the loaded replay stays`, await waitFor("document.body.dataset.replayError && document.body.dataset.replayError.includes('cannot open replay')", 5000) && (await text("replay-verify")).includes("previously loaded replay"));

        // ---- pathfinding baseline and its 10x switch -----------------------------------------------------------------------
        await click("mode-baseline");
        check(`${L}: the pathfinding baseline mode plays`, await waitFor("/^game \\d+ +score \\d+/.test(document.getElementById('hud').textContent) && !document.getElementById('baseline-panel').hidden && document.getElementById('replay-panel').hidden && document.getElementById('activity').hidden", 5000));
        const s1 = await js("Number(document.getElementById('hud').textContent.match(/score (\\d+)/)[1])"); await click("fast"); await sleep(2500);
        const s2 = await js("Number(document.getElementById('hud').textContent.match(/score (\\d+)/)[1])");
        check(`${L}: the baseline advances (10x speed ticked)`, s2 > s1, `${s1} -> ${s2}`);
        await shot(`replay_${P.key}_baseline.png`);
        await click("mode-replay");
        check(`${L}: back to Replays`, (await js("!document.getElementById('replay-panel').hidden && !document.getElementById('activity').hidden")) === true);

        // ---- a skill (hybrid) replay, when this checkout has one -------------------------------------------------------------
        if (hybridReplay) {
            await open(P.url(P.key === "lab" ? `?replay=${hybridReplay}` : `?mode=replay&replay=${hybridReplay}`), "document.body.dataset.replayVerified");
            check(`${L}: the skill replay verifies and its Skills view is enabled`, (await ds("replayVerified")) === "ok" && (await waitFor("document.body.dataset.activity === 'hybrid'", 15000)) &&
                (await js("document.getElementById('act-mode-skills').disabled")) === false, hybridReplay);
            await seek(40); await click("act-mode-skills");
            check(`${L}: the Skills view lists skill selections and availability is shown`, (await js("document.body.dataset.activityMode")) === "skills" && (await text("replay-skill")).includes("skills available at this step"));
            await shot(`replay_${P.key}_skills.png`);
        } else console.log("SKIP  no hybrid/skill replay in pacman_gym/web/replays to check the Skills view");

        // ---- replay_url: only Library API replays are accepted ----------------------------------------------------------------
        if (P.heat) {
            await open(P.url(P.key === "lab" ? `?replay_url=${encodeURIComponent("http://evil.example/x.json")}` : `?mode=replay&replay_url=${encodeURIComponent("http://evil.example/x.json")}`), "document.body.dataset.replayList");
            await sleep(800);
            check(`${L}: a replay_url outside /api/library/replay/ is ignored`, (await ds("replayError")) === "" && !bad.some((b) => b.includes("evil.example")));
            const imported = (await (await fetch(labBase + "/api/library")).json()).entries.find((e) => e.source === "imported" && e.replays.length);
            if (imported) {
                const u = imported.replays[0].url;
                check(`${L}: Library links point to the integrated Replay page`, u.startsWith("/replay.html?replay_url="), u);
                const m = u.match(/replay_url=(.*)$/)[1];
                await open(P.url(P.key === "lab" ? `?replay_url=${m}` : `?mode=replay&replay_url=${m}`), "document.body.dataset.replayVerified");
                check(`${L}: an imported experiment's replay opens via replay_url`, (await ds("replayVerified")) === "ok");
            }
        }
        // ---- heatmap overlay, when the Lab has heatmaps -----------------------------------------------------------------------------
        if (P.heat) {
            await open(P.url(P.key === "lab" ? `?replay=${BUNDLED}` : `?mode=replay&replay=${BUNDLED}`), "document.body.dataset.replayVerified");
            await sleep(500);
            const files = await js("document.getElementById('heat-file').options.length");
            if (files > 0) {
                await js("(() => { const c = document.getElementById('heat-on'); c.checked = true; c.dispatchEvent(new Event('change')); })()");
                await sleep(1500);
                check(`${L}: the heatmap overlay draws on the board`, (await js("document.getElementById('heat-legend').textContent.length > 0 || document.getElementById('heat-note').textContent.length > 0")) === true,
                    String(await text("heat-note")).slice(0, 80));
                await shot(`replay_${P.key}_heatmap.png`);
            } else console.log(`SKIP  ${L}: no heatmaps in runs/ for the overlay (controls are shown, list empty)`);
        }
        check(`${L}: no console errors and no failed requests`, errors.length === 0 && bad.filter((b) => !/heatoverlay\.js|api\/heatmaps|api\/state/.test(b) || P.heat).length === 0, `${errors.join(" | ").slice(0, 300)} ${bad.join(" | ").slice(0, 300)}`);
    }

    // ---- the three pages show the same state for the same replay at the same step -------------------------------------------------
    check("Same replay, same step: HUD, action, probabilities, summary, metadata, activity rows and verification are identical on all three pages",
        observed["lab.mid"] === observed["labviewer.mid"] && observed["lab.mid"] === observed["solo.mid"], observed["lab.mid"] === observed["solo.mid"] ? "" : `\n${observed["lab.mid"]}\n${observed["solo.mid"]}`);

    // ---- Lab specifics ------------------------------------------------------------------------------------------------------
    await open(`${labBase}/replay.html`, "document.body.dataset.replayList");
    check("Lab Replay page without parameters opens on replays", (await js("!document.getElementById('replay-panel').hidden")) === true);
    await open(`${labBase}/replay.html?mode=baseline`, "document.getElementById('hud')");
    check("Lab Replay page honours ?mode=baseline", (await js("!document.getElementById('baseline-panel').hidden")) === true);
    await open(`${labBase}/`, "document.getElementById('hud')");
    check("The home page / without parameters still opens on the pathfinding baseline", (await js("!document.getElementById('baseline-panel').hidden && document.getElementById('replay-panel').hidden")) === true);
    for (const p of ["/experiments.html", "/discovery.html", "/library.html", "/skills.html", "/compare.html", "/runs.html", "/replay.html"]) {
        await open(labBase + p, "document.querySelector('header nav')");
        check(`Nav ${p}: Replay links to the integrated page in the same tab`, (await js("(() => { const a = [...document.querySelectorAll('header nav a')].find((x) => x.textContent === 'Replay'); return a.getAttribute('href') + '|' + (a.target || ''); })()")) === "/replay.html|");
    }
    await open(`${labBase}/library.html`, "document.querySelector('#list .entry, #list > *')");
    const libLinks = await js("(async () => { const d = await (await fetch('/api/library')).json(); return JSON.stringify(d.entries.flatMap((e) => e.replays.map((r) => r.url)).filter((u) => !u.startsWith('/replay.html?'))); })()");
    check("Library: every replay link points to /replay.html", libLinks === "[]", String(libLinks).slice(0, 200));
    await shot("replay_nav_library.png");
} catch (e) {
    check("the check ran to completion", false, String(e?.stack ?? e));
} finally { kill(); }
console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
