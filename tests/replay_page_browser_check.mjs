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
setTimeout(() => { console.log("TIMEOUT: the browser check did not finish in 15 minutes"); kill(); process.exit(2); }, 900000).unref();
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`); if (ok) passed++; else failed++; };

// Fixture discovery: prefer legacy replays in pacman_gym/web/replays/ if present, otherwise resolve from the unified
// /api/library catalogue (curated reference_runs/ recordings) without copying or duplicating artifacts.
const webReplays = join(ROOT, "pacman_gym", "web", "replays");
const replayFiles = readdirSync(webReplays).filter((n) => n.endsWith(".json") && !n.startsWith("index"));
const isHybridReplay = (f) => { try { const j = JSON.parse(readFileSync(join(webReplays, f), "utf8")); return !!(j.hybrid || j.telemetry?.hybrid || j.telemetry?.decisions); } catch { return false; } };
const legacyPrimary = process.argv[6] || (replayFiles.includes("speedrun_seed3_600000_det_noop30_ep2.json") ? "speedrun_seed3_600000_det_noop30_ep2.json"
    : replayFiles.find((f) => !isHybridReplay(f)) || replayFiles[0] || null);
let primaryRec = legacyPrimary ? { kind: "file", file: legacyPrimary, recording_id: legacyPrimary, query: `?replay=${legacyPrimary}` } : null;
let hybridRec = null, lineageRec = null, lineageMeta = null;
let catalogueCount = replayFiles.length;
for (const f of replayFiles) {
    try {
        const j = JSON.parse(readFileSync(join(webReplays, f), "utf8"));
        if (!hybridRec && (j.hybrid || j.telemetry?.hybrid || j.telemetry?.decisions)) {
            hybridRec = { kind: "file", file: f, recording_id: f, query: `?replay=${f}` };
        }
        const st = j.source?.training;
        if (!lineageRec && st?.lineage_status === "complete" && st?.inherited_ppo_steps > 0 && st?.cumulative_ppo_steps != null) {
            lineageRec = { kind: "file", file: f, recording_id: f, query: `?replay=${f}` };
            lineageMeta = { cum: st.cumulative_ppo_steps, cur: st.timesteps, inh: st.inherited_ppo_steps };
        }
    } catch { /* ignore */ }
}
if (!primaryRec || !hybridRec || !lineageRec) {
    try {
        const lib = await (await fetch(`${labBase}/api/library`)).json();
        const entries = (lib.entries || []).filter((e) => e.source === "reference" || e.source === "local");
        const catRecs = entries.flatMap((e) => (e.replays || []).map((r) => ({
            entry: e, file: r.file, recording_id: r.recording_id, fetch_url: r.fetch_url,
            query: `?replay_url=${encodeURIComponent(r.fetch_url)}`, isHybrid: e.classification?.policy === "hybrid",
            lineage: e.lineage, training: r.training || {}, timesteps: r.timesteps,
        })));
        catalogueCount = Math.max(catalogueCount, catRecs.length);
        if (!primaryRec) {
            const std = catRecs.find((r) => !r.isHybrid) || catRecs[0];
            if (std) primaryRec = { kind: "url", file: std.file, recording_id: std.recording_id, fetch_url: std.fetch_url, query: std.query };
        }
        if (!hybridRec) {
            const hy = catRecs.find((r) => r.isHybrid);
            if (hy) hybridRec = { kind: "url", file: hy.file, recording_id: hy.recording_id, fetch_url: hy.fetch_url, query: hy.query };
        }
        if (!lineageRec) {
            const lin = catRecs.find((r) => r.lineage?.status === "complete" && r.lineage?.inherited_ppo_steps > 0 && r.lineage?.cumulative_ppo_steps != null);
            if (lin) {
                lineageRec = { kind: "url", file: lin.file, recording_id: lin.recording_id, fetch_url: lin.fetch_url, query: lin.query };
                lineageMeta = { cum: lin.lineage.cumulative_ppo_steps, cur: lin.timesteps ?? lin.lineage.current_ppo_steps, inh: lin.lineage.inherited_ppo_steps };
            }
        }
    } catch { /* ignore */ }
}
if (!primaryRec) {
    console.log("NEEDS: a replay in /api/library or pacman_gym/web/replays/; nothing was checked");
    kill(); process.exit(3);
}
const IDS = ["landing-screen", "landing-banner", "enter-prompt", "viewer-shell", "hud", "c", "baseline-panel", "fast",
    "replay-panel", "replay-select", "replay-meta", "play", "restart", "speed", "speed-note",
    "timeline-box", "time-elapsed", "time-total", "timeline-step", "timeline-tip", "timeline",
    "heat-row", "heat-on", "heat-layer", "heat-file", "heat-legend", "heat-note", "replay-action", "replay-skill", "probs", "replay-extra",
    "replay-verify", "replay-result", "activity", "act-toggle", "act-info-line", "act-info", "act-summary", "act-modes", "act-mode-moves", "act-mode-moments",
    "act-mode-skills", "act-note", "act-feed", "act-earlier", "act-rows", "act-empty", "act-latest"];
const EXPECTED_BANNER = ["█▀▀ █▄▀ █ █   █   █▀▀ █▀█ █▀█ █▀▀ █▀▀", "▀▀█ █▀▄ █ █   █   █▀  █ █ █▀▄ █ █ █▀▀", "▀▀▀ ▀ ▀ ▀ ▀▀▀ ▀▀▀ ▀   ▀▀▀ ▀ ▀ ▀▀▀ ▀▀▀"].join("\n");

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
    const waitFor = async (expression, ms = 20000) => { for (let t = 0; t < ms; t += 200) { const v = await js(expression); if (v && !(typeof v === "string" && v.startsWith("EXC "))) return true; await sleep(200); } return false; };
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
        ...(primaryRec.kind === "file"
            ? [{ key: "solo", label: "Standalone page on its own", url: (q) => `${soloBase}/${q}`, inLab: false, heat: false, replays: `${soloBase}/replays/` }]
            : []),
    ];
    if (primaryRec.kind !== "file") {
        console.log("SKIP  Standalone page on its own (replay loop): curated recordings are served via /api/library on the Lab server (no legacy files in pacman_gym/web/replays/)");
    }
    const observed = {};

    for (const P of pages) {
        const L = P.label;
        // ---- opening a replay by direct link (bypasses landing screen even without ?mode=replay) -------------------
        const q = primaryRec.query;
        const ok = await open(P.url(q), "document.body.dataset.replayVerified");
        check(`${L}: a direct replay link bypasses landing, opens and verifies in WASM`, ok && (await ds("replayVerified")) === "ok" && (await ds("viewerMode")) === "replay", String(await ds("replayVerified")));
        check(`${L}: the activity log was built`, await waitFor("document.body.dataset.activity === 'ok' || document.body.dataset.activity === 'hybrid'", 15000), String(await ds("activity")));
        check(`${L}: opens directly on the replay viewer (landing and baseline hidden)`, (await js("!document.getElementById('replay-panel').hidden && document.getElementById('baseline-panel').hidden && document.getElementById('landing-screen').hidden")) === true);
        check(`${L}: the replay in the URL is the one selected`, (await js("document.getElementById('replay-select').value")) === primaryRec.recording_id || (await ds("loadedRecordingId")) === primaryRec.recording_id);
        check(`${L}: every viewer element is present`, (await js(`${JSON.stringify(IDS)}.filter((i) => !document.getElementById(i))`)).length === 0,
            JSON.stringify(await js(`${JSON.stringify(IDS)}.filter((i) => !document.getElementById(i))`)));
        check(`${L}: file upload control and baseline tab are removed from primary UI`,
            (await js("!document.getElementById('replay-file') && !document.getElementById('mode-baseline') && !document.getElementById('replays').textContent.toLowerCase().includes('open a replay file')")) === true);
        const options = await js("document.getElementById('replay-select').options.length");
        check(`${L}: the replay list is loaded`, options >= Math.min(5, catalogueCount), String(options));
        check(`${L}: About panel with the recorded game, probabilities and action text are shown`, (await js(`(() => document.getElementById('replay-meta').textContent.length > 40 && document.querySelector('#replay-meta .ab-recorded .ab-stat.big') !== null && document.querySelectorAll('#probs .bar').length === 5 && document.getElementById('probs-step').textContent.startsWith('Next: step 1'))()`)) === true);
        check(`${L}: Action Probabilities box has its label, help icons, three facts and percentages, and uses "No option" instead of "noop"`,
            (await js(`(() => {
                const lbl = document.querySelector('#probs-box .probs-label')?.textContent?.trim();
                const tip = document.querySelector('#probs-box .probs-head .sfv-tip-pop')?.textContent?.trim();
                const facts = [...document.querySelectorAll('#replay-action .ra-k')].map((e) => e.firstChild.textContent);      // the label, without its help icon
                const names = [...document.querySelectorAll('#probs .p-name')].map((e) => e.textContent);
                const vals = [...document.querySelectorAll('#probs .p-val')].map((e) => e.textContent);
                return lbl === 'Action Probabilities' && !!tip && facts.join('|') === 'Policy Selected|Executed Action|Value Estimate'
                    && vals.length === 5 && vals.every((v) => /^\\d+\\.\\d%$/.test(v)) && names[0] === 'No option' && !names.includes('noop')
                    && !!document.querySelector('#replay-action .ra-k .sfv-tip-pop')?.textContent;
            })()`)) === true);
        const probsH0 = await js("document.getElementById('probs-box').offsetHeight");
        if (!P.inLab) {
            const logoPos = JSON.parse(await js("JSON.stringify((() => { const el = document.getElementById('brand-splash'), r = el.getBoundingClientRect(); return { tag: el.tagName, href: el.getAttribute('href'), text: el.textContent.trim(), left: Math.round(r.left), top: Math.round(r.top) }; })())"));
            check(`${L}: top-left SkillForge logo links to / in Lab logo position without "Lab"`, logoPos.tag === "A" && logoPos.href === "/" && logoPos.text === "SkillForge" && logoPos.left <= 24 && logoPos.top <= 20, JSON.stringify(logoPos));
        }
        check(`${L}: timeline shows 00:00 elapsed, MM:SS total duration, and Step 0 / N`,
            (await text("time-elapsed")) === "00:00" && /^\d{2}:\d{2}(:\d{2})?$/.test(await text("time-total")) && (await text("time-total")) !== "00:00" && /^Step 0 \/ [\d,]+$/.test(await text("timeline-step")),
            `${await text("time-elapsed")} / ${await text("time-total")} | ${await text("timeline-step")}`);
        check(`${L}: the verification line says the recording verifies`, (await text("replay-verify")).startsWith("Recording verified in WASM"));
        const heatVisible = await js("!document.getElementById('heat-row').hidden");
        check(`${L}: heatmap overlay controls ${P.heat ? "are offered (served by the Lab)" : "stay hidden (no Lab behind this page)"}`, P.heat ? heatVisible === true : heatVisible === false, String(heatVisible));

        // ---- layout and styling ----------------------------------------------------------------------------------------------
        const lay = await js(`(() => { const r = (i) => document.getElementById(i).getBoundingClientRect(); const c = r('c'), a = r('activity'), p = r('replay-panel');
            return JSON.stringify({ canvas: [Math.round(c.width), Math.round(c.height)], actLeft: Math.round(a.left), actTop: Math.round(a.top), canvasRight: Math.round(c.right), canvasBottom: Math.round(c.bottom), panelW: Math.round(p.width),
              speedW: Math.round(r('speed').width), font: getComputedStyle(document.getElementById('hud')).fontFamily, bg: getComputedStyle(document.getElementById('c').parentElement).backgroundColor,
              header: !!document.querySelector('header.top nav a.active'), active: document.querySelector('header.top nav a.active')?.textContent ?? null,
              actVisible: !document.getElementById('activity').hidden, scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth }); })()`);
        const l = JSON.parse(lay);
        check(`${L}: the board is drawn at least full size (>= 448 px) with the Activity panel visible and non-overlapping`,
            l.canvas[0] >= 448 && l.actVisible && (P.inLab ? (l.actLeft >= l.canvasRight || l.actTop >= l.canvasBottom) : l.actLeft >= l.canvasRight), lay);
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
        check(`${L}: at the end of playback elapsed time equals total duration`, (await text("time-elapsed")) === (await text("time-total")) && (await text("timeline-step")).includes(n.toLocaleString("en-US")),
            `${await text("time-elapsed")} vs ${await text("time-total")} | ${await text("timeline-step")}`);
        check(`${L}: the result line reports the recorded outcome`, (await text("replay-result")).startsWith("Playback end matches the recording"));
        check(`${L}: Activity shows every key moment at the end`, await js(`document.body.dataset.activityShown === document.body.dataset.activityTotal`));

        // ---- timeline, hover preview, speed-independence, probabilities, activity panel modes ------------------------------
        const midStep = Math.floor(n / 2);
        await seek(midStep);
        const mid = await text("hud"); const act = await text("probs-step");
        const midTime = await text("time-elapsed");
        const midStepTxt = await text("timeline-step");
        check(`${L}: seeking updates the HUD, elapsed game time, step counter and chosen action`,
            /^step \d+\/\d+/.test(mid) && /^Step \d+ · (Stochastic|Deterministic) selection$/.test(act) && /^\d{2}:\d{2}(:\d{2})?$/.test(midTime) && midTime !== "00:00" && midStepTxt.startsWith(`Step ${midStep.toLocaleString("en-US")} /`),
            `${midTime} | ${midStepTxt}`);
        const probsHMid = await js("document.getElementById('probs-box').offsetHeight");
        check(`${L}: Action Probabilities box height stays stable between step 0 and playback`, probsHMid === probsH0, `${probsH0}px -> ${probsHMid}px`);
        // hover tooltip on seek bar
        const hoverTip = await js(`(() => {
            const tl = document.getElementById('timeline'), r = tl.getBoundingClientRect();
            tl.dispatchEvent(new MouseEvent('mousemove', { clientX: r.left + r.width * 0.25, clientY: r.top + r.height / 2, bubbles: true }));
            const tip = document.getElementById('timeline-tip');
            const shown = !tip.hidden, txt = tip.textContent;
            tl.dispatchEvent(new MouseEvent('mouseleave', { bubbles: true }));
            return JSON.stringify({ shown, txt, hiddenAfter: tip.hidden });
        })()`);
        const ht = JSON.parse(hoverTip);
        check(`${L}: hovering the seek bar previews timestamp and step, and hides on leave`,
            ht.shown && /^\d{2}:\d{2}(:\d{2})? · Step [\d,]+$/.test(ht.txt) && ht.hiddenAfter, hoverTip);
        // elapsed game time is independent of playback speed
        await speed("0.25"); const tSlow = await text("time-elapsed");
        await speed("20"); const tFast = await text("time-elapsed");
        check(`${L}: elapsed game time is independent of playback speed`, tSlow === midTime && tFast === midTime, `${tSlow} / ${tFast} vs ${midTime}`);
        // single-step controls (-1 / +1) and timeline event markers
        await click("step-fwd");
        const afterFwd = await js("Number(document.getElementById('timeline').value)");
        await click("step-back");
        const afterBack = await js("Number(document.getElementById('timeline').value)");
        check(`${L}: +1 and -1 single-step buttons advance and step back cleanly`, afterFwd === midStep + 1 && afterBack === midStep, `${midStep} -> ${afterFwd} -> ${afterBack}`);
        check(`${L}: timeline event markers are rendered for key moments`, (await js("document.querySelectorAll('#timeline-markers .tl-mark').length")) > 0);
        check(`${L}: the policy's probabilities are drawn with one chosen bar`, (await js("document.querySelectorAll('#probs .bar').length === 5 && document.querySelectorAll('#probs .bar.chosen').length === 1")) === true);
        check(`${L}: summary cells are shown in compact terminal style without individual card boxes`,
            (await js(`(() => {
                const rows = [...document.querySelectorAll('#act-summary > div')];
                if (rows.length < 3) return false;
                const cs = getComputedStyle(rows[0]);
                return cs.backgroundColor === 'rgba(0, 0, 0, 0)' && cs.borderTopWidth === '0px' && cs.borderLeftWidth === '0px';
            })()`)) === true);
        if (P.heat) {
            const rightOrder = await js(`(() => {
                const rc = document.getElementById('right-col');
                const hr = document.getElementById('heat-row');
                const ac = document.getElementById('activity');
                if (!rc || hr.hidden || ac.hidden) return false;
                const hb = hr.getBoundingClientRect(), ab = ac.getBoundingClientRect();
                return rc.contains(hr) && rc.contains(ac) && hb.bottom <= ab.top + 2;
            })()`);
            check(`${L}: Heatmap panel sits in the right sidebar directly above Activity`, rightOrder === true);
        }
        const metaSnapshot = await js(`(() => {
            const box = document.getElementById('replay-meta');
            if (!box) return { shared: "", engine: null };
            const clone = box.cloneNode(true);
            let engine = null;
            for (const f of clone.querySelectorAll('.ab-fact')) {
                const k = f.querySelector('.ab-k')?.textContent?.trim();
                if (k === 'Engine') {
                    engine = f.querySelector('.ab-v')?.textContent?.trim() ?? "";
                    f.remove();
                }
            }
            return { shared: clone.textContent.trim(), engine };
        })()`);
        check(`${L}: About panel shows Engine in Lab only`,
            P.inLab ? (metaSnapshot.engine === "Strict" || metaSnapshot.engine === "Legacy") : metaSnapshot.engine === null,
            String(metaSnapshot.engine));
        observed[`${P.key}.mid`] = JSON.stringify({ hud: mid, act, probs: await js("[...document.querySelectorAll('#probs span')].map((e) => e.textContent).join(',')"),
            summary: await js("[...document.querySelectorAll('#act-summary > div')].map((e) => e.textContent).join('|')"), meta: metaSnapshot.shared,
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

        // ---- restart, speed, pausing, and selecting another listed replay --------------------------------------------------
        await click("restart");
        check(`${L}: Restart plays from the start`, await waitFor("Number(document.getElementById('timeline').value) < 40 && document.getElementById('play').textContent === 'Pause'", 5000));
        await click("play");
        const pausedStep = await js("Number(document.getElementById('timeline').value)");
        const pausedTime = await text("time-elapsed");
        await sleep(300);
        check(`${L}: pausing freezes elapsed game time and step`, (await js("Number(document.getElementById('timeline').value)")) === pausedStep && (await text("time-elapsed")) === pausedTime);
        await seek(0);
        check(`${L}: seeking to 0 resets elapsed time to 00:00 and step to 0`, (await text("time-elapsed")) === "00:00" && (await text("timeline-step")).startsWith("Step 0 /"));
        const other = await js("[...document.getElementById('replay-select').options].map((o) => o.value).find((v) => v !== " + JSON.stringify(primaryRec.recording_id) + ")");
        if (other) {
            await js(`(() => { const s = document.getElementById('replay-select'); s.value = ${JSON.stringify(other)}; s.dispatchEvent(new Event('change')); })()`);
            check(`${L}: another listed replay loads and verifies`, await waitFor(`(document.body.dataset.loadedRecordingId === ${JSON.stringify(other)} || document.body.dataset.replayFile === ${JSON.stringify(other)}) && document.body.dataset.replayVerified === 'ok'`, 20000), other);
        }

        // ---- preserved pathfinding baseline via ?mode=baseline (research/diagnostics/testing) ------------------------------
        await open(P.url("?mode=baseline"), "/^game \\d+ +score \\d+/.test(document.getElementById('hud').textContent)");
        check(`${L}: ?mode=baseline preserves the pathfinding baseline`,
            (await js("!document.getElementById('baseline-panel').hidden && document.getElementById('replay-panel').hidden && document.getElementById('activity').hidden && document.getElementById('landing-screen').hidden")) === true);
        const s1 = await js("Number(document.getElementById('hud').textContent.match(/score (\\d+)/)[1])"); await click("fast"); await sleep(2500);
        const s2 = await js("Number(document.getElementById('hud').textContent.match(/score (\\d+)/)[1])");
        check(`${L}: the preserved baseline advances (10x speed ticked)`, s2 > s1, `${s1} -> ${s2}`);
        await shot(`replay_${P.key}_baseline.png`);

        // ---- verified training lineage display in sidebar and metadata (when a fine-tuned replay exists) ------------------
        if (lineageRec) {
            await open(P.url(lineageRec.query), "document.body.dataset.replayVerified");
            const cumStr = lineageMeta.cum.toLocaleString("en-US"), curStr = lineageMeta.cur.toLocaleString("en-US"), inhStr = lineageMeta.inh.toLocaleString("en-US");
            const rowTxt = await js(`(document.querySelector('.rrow[data-recording-id=${JSON.stringify(lineageRec.recording_id)}]') || document.querySelector('.rrow[data-file=${JSON.stringify(lineageRec.file)}]'))?.textContent ?? ""`);
            const metaTxt = await text("replay-meta");
            const metaTips = await js(`[...document.querySelectorAll('#replay-meta [title]')].map((e) => e.getAttribute('title')).join(' | ')`);
            check(`${L}: replay sidebar shows verified Cumulative PPO`,
                rowTxt.includes(`${cumStr} PPO steps`) && !rowTxt.includes(`${curStr} PPO steps`), rowTxt.slice(0, 140));
            check(`${L}: the About panel shows Cumulative PPO steps and inherited/current breakdown (verified lineage)`,
                metaTxt.includes("Cumulative PPO") && metaTxt.includes(`${cumStr} steps`) && metaTips.includes(`${inhStr} inherited + ${curStr} this run`), metaTxt.slice(0, 200));
        }

        // ---- a skill (hybrid) replay, when this checkout has one -------------------------------------------------------------
        if (hybridRec) {
            await open(P.url(hybridRec.query), "document.body.dataset.replayVerified");
            check(`${L}: the skill replay verifies and its Skills view is enabled`, (await ds("replayVerified")) === "ok" && (await waitFor("document.body.dataset.activity === 'hybrid'", 15000)) &&
                (await js("document.getElementById('act-mode-skills').disabled")) === false, hybridRec.recording_id);
            await seek(40); await click("act-mode-skills");
            check(`${L}: the Skills view lists skill selections; the availability line is shown in the Lab only`, (await js("document.body.dataset.activityMode")) === "skills" &&
                (P.inLab ? (await text("replay-skill")).includes("skills available at this step") : (await text("replay-skill")) === ""));
            check(`${L}: Hybrid replay dynamically adds skill summary metrics`,
                (await js("document.querySelectorAll('#act-summary > div').length")) >= 6 &&
                /skill % decisions/.test(await text("act-summary")) &&
                /skill % env steps/.test(await text("act-summary")));
            await shot(`replay_${P.key}_skills.png`);
        } else console.log("SKIP  no hybrid/skill replay available to check the Skills view");

        // ---- replay_url: only Library API replays are accepted ----------------------------------------------------------------
        if (P.heat) {
            await open(P.url(`?replay_url=${encodeURIComponent("http://evil.example/x.json")}`), "document.body.dataset.replayList");
            await sleep(800);
            // rejected before any request: the viewer names the unsupported URL instead of silently ignoring it, and never fetches it
            check(`${L}: a replay_url outside the Lab's replay APIs is rejected and never fetched`,
                (await ds("replayError")).includes("unsupported replay URL") && !bad.some((b) => b.includes("evil.example")), await ds("replayError"));
            const imported = (await (await fetch(labBase + "/api/library")).json()).entries.find((e) => e.source === "imported" && e.replays.length);
            if (imported) {
                const u = imported.replays[0].url;
                check(`${L}: Library links point to the integrated Replay page`, u.startsWith("/replay.html?replay_url="), u);
                const m = u.match(/replay_url=(.*)$/)[1];
                await open(P.url(`?replay_url=${m}`), "document.body.dataset.replayVerified");
                check(`${L}: an imported experiment's replay opens via replay_url`, (await ds("replayVerified")) === "ok");
            }
        }
        // ---- heatmap overlay, when the Lab has heatmaps -----------------------------------------------------------------------------
        if (P.heat) {
            await open(P.url(primaryRec.query), "document.body.dataset.replayVerified");
            await sleep(500);
            const files = await js("document.getElementById('heat-file').options.length");
            if (files > 0) {
                await js("(() => { const l = document.getElementById('heat-layer'); if (!l.value) { l.value = 'visits'; l.dispatchEvent(new Event('change')); } const c = document.getElementById('heat-on'); c.checked = true; c.dispatchEvent(new Event('change')); })()");
                await sleep(1500);
                check(`${L}: the heatmap overlay draws on the board`, (await js("document.getElementById('heat-legend').textContent.length > 0 || document.getElementById('heat-note').textContent.length > 0")) === true,
                    String(await text("heat-note")).slice(0, 80));
                await shot(`replay_${P.key}_heatmap.png`);
            } else console.log(`SKIP  ${L}: no heatmaps in runs/ for the overlay (controls are shown, list empty)`);
        }
        check(`${L}: no console errors and no failed requests`, errors.length === 0 && bad.filter((b) => !/heatoverlay\.js|api\/heatmaps|api\/state/.test(b) || P.heat).length === 0, `${errors.join(" | ").slice(0, 300)} ${bad.join(" | ").slice(0, 300)}`);
    }

    // ---- the pages show the same state for the same replay at the same step (excluding intentional Lab-only Engine row) ----
    const sameState = observed["lab.mid"] === observed["labviewer.mid"] && (primaryRec.kind !== "file" || observed["lab.mid"] === observed["solo.mid"]);
    check("Same replay, same step: HUD, action, probabilities, summary, shared metadata, activity rows and verification are identical across pages",
        sameState, sameState ? "" : `\n${observed["lab.mid"]}\n${observed["labviewer.mid"]}`);

    // ---- Lab specifics and arcade landing page ------------------------------------------------------------------------------
    await open(`${labBase}/replay.html`, "document.body.dataset.replayList");
    check("Lab Replay page without parameters opens on replays (bypasses landing)",
        (await js("!document.getElementById('replay-panel').hidden && document.getElementById('landing-screen').hidden")) === true);
    await open(`${labBase}/replay.html?mode=baseline`, "/^game \\d+/.test(document.getElementById('hud').textContent)");
    check("Lab Replay page honours ?mode=baseline", (await js("!document.getElementById('baseline-panel').hidden")) === true);

    // Arcade landing page on / (Lab root) — fresh browser session (clear sessionStorage first)
    await open(`${labBase}/`, "document.body.dataset.viewerMode");
    await js("sessionStorage.clear()");
    await open(`${labBase}/`, "document.body.dataset.viewerMode === 'landing'");
    check("The home page / opens on the arcade splash screen in a fresh session (baseline does not auto-run)",
        (await js("!document.getElementById('landing-screen').hidden && document.getElementById('viewer-shell').hidden && document.getElementById('baseline-panel').hidden")) === true);
    check("Splash screen displays the exact compact pixel SkillForge SVG logo, description, and ENTER button",
        (await js("(() => { const s = document.getElementById('landing-banner'); return s?.tagName.toLowerCase() === 'svg' && s.getAttribute('aria-label') === 'SkillForge' && s.querySelectorAll('path').length === 10; })()")) === true &&
        (await text("landing-desc")).includes("A RESEARCH PLATFORM FOR LLM-DRIVEN CAPABILITY") &&
        (await js("document.getElementById('landing-credits') === null")) === true &&
        (await text("enter-prompt")).trim() === "ENTER");
    check("Splash screen keeps Workspace accessible in the top-right corner when served by Lab",
        await waitFor("!document.getElementById('to-workspace').hidden", 5000) &&
        (await js("(() => { const r = document.getElementById('to-workspace').getBoundingClientRect(); return r.top < 40 && r.right > window.innerWidth - 40; })()")) === true);
    await shot("landing_desktop.png");
    // Small-screen responsive check on landing page
    for (const width of [480, 360]) {
        await send("Emulation.setDeviceMetricsOverride", { width, height: 700, deviceScaleFactor: 1, mobile: false });
        await sleep(200);
        const m = JSON.parse(await js(`JSON.stringify((() => {
            const b = document.getElementById('landing-banner').getBoundingClientRect();
            const e = document.getElementById('enter-prompt').getBoundingClientRect();
            const w = document.getElementById('to-workspace').getBoundingClientRect();
            return { sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth, bw: b.width, bh: b.height, et: e.top, bb: b.bottom, wr: w.right };
        })())`));
        check(`Splash screen at ${width}px: banner scales cleanly without overflow and prompt sits below it`,
            m.sw <= m.cw + 1 && m.bw <= m.cw && m.et >= m.bb && m.wr <= m.cw + 1, JSON.stringify(m));
        if (width === 360) await shot("landing_mobile_360.png");
    }
    await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
    await sleep(150);
    // Clicking the splash background does nothing; clicking ENTER enters the replay viewer
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: 100, y: 100, button: "left", clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: 100, y: 100, button: "left", clickCount: 1 });
    await sleep(200);
    check("Splash screen: clicking background does not dismiss the splash",
        (await js("document.body.dataset.viewerMode === 'landing' && !document.getElementById('landing-screen').hidden")) === true);
    await js("document.getElementById('enter-prompt').click()");
    check("Splash screen: clicking ENTER opens the replay viewer",
        await waitFor("document.body.dataset.viewerMode === 'replay' && (document.body.dataset.replayList === 'ok' || document.body.dataset.replayVerified === 'ok')", 20000) &&
        (await js("document.getElementById('landing-screen').hidden && !document.getElementById('replay-panel').hidden")) === true);
    // Session persistence: navigating to / in the same session skips the splash screen, while refreshing / shows it again
    await open(`${labBase}/`, "document.body.dataset.viewerMode === 'replay'");
    check("Splash screen: navigating to / in the same session opens replay viewer directly",
        await waitFor("document.body.dataset.replayList === 'ok' || document.body.dataset.replayVerified === 'ok'", 20000) &&
        (await js("document.getElementById('landing-screen').hidden && !document.getElementById('replay-panel').hidden")) === true);
    await send("Page.reload");
    await sleep(500);
    check("Splash screen: refreshing / shows the splash screen again",
        await waitFor("document.body.dataset.viewerMode === 'landing'", 10000) &&
        (await js("!document.getElementById('landing-screen').hidden && document.getElementById('viewer-shell').hidden")) === true);
    // Keyboard entry: in a fresh session, pressing Enter opens replay viewer
    await js("sessionStorage.clear()");
    await open(`${labBase}/`, "document.body.dataset.viewerMode === 'landing'");
    await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    check("Splash screen: pressing Enter opens the replay viewer",
        await waitFor("document.body.dataset.viewerMode === 'replay' && (document.body.dataset.replayList === 'ok' || document.body.dataset.replayVerified === 'ok')", 20000));
    // Workspace button on splash navigates independently to Lab, and returning via top-left SkillForge logo bypasses splash
    await js("sessionStorage.clear()");
    await open(`${labBase}/`, "document.body.dataset.viewerMode === 'landing'");
    await waitFor("!document.getElementById('to-workspace').hidden", 5000);
    await click("to-workspace");
    check("Splash screen: clicking Workspace navigates independently to the Lab",
        await waitFor("location.pathname === '/experiments.html'", 10000));
    // Also verify returning via top-left logo bypasses splash even if the session started directly in the Lab
    await js("sessionStorage.clear()");
    await open(`${labBase}/experiments.html`, "document.querySelector('header.top a.brand')");
    await js("document.querySelector('header.top a.brand').click()");
    await sleep(500);
    check("Returning from Lab via top-left SkillForge logo opens replay viewer directly without splash",
        await waitFor("location.pathname === '/' && document.body.dataset.viewerMode === 'replay' && (document.body.dataset.replayList === 'ok' || document.body.dataset.replayVerified === 'ok')", 60000) &&
        (await js("document.getElementById('landing-screen').hidden")) === true);
    // Direct replay link bypasses splash even in a fresh session, and clicking the top-left SkillForge logo goes to top of replays (/) without splash
    await js("sessionStorage.clear()");
    await open(`${labBase}/${primaryRec.query}`, "document.body.dataset.replayVerified === 'ok'");
    check("Direct replay link bypasses splash screen even in a fresh session",
        (await js("document.body.dataset.viewerMode === 'replay' && document.getElementById('landing-screen').hidden")) === true);
    await click("brand-splash");
    await sleep(500);
    check("Clicking the top-left SkillForge logo navigates to / (top page of replays) without showing splash",
        await waitFor("location.pathname === '/' && location.search === '' && document.body.dataset.viewerMode === 'replay' && (document.body.dataset.replayVerified === 'ok' || document.body.dataset.replayList === 'ok')", 60000) &&
        (await js("document.getElementById('landing-screen').hidden")) === true);
    // Standalone / without Lab opens on splash in a fresh session with Workspace hidden
    await open(`${soloBase}/`, "document.body.dataset.viewerMode");
    await js("sessionStorage.clear()");
    await open(`${soloBase}/`, "document.body.dataset.viewerMode === 'landing'");
    await sleep(400);
    check("Standalone / opens on splash screen with Workspace hidden (no Lab)",
        (await js("!document.getElementById('landing-screen').hidden && document.getElementById('to-workspace').hidden")) === true);
    for (const p of ["/experiments.html", "/discovery.html", "/library.html", "/skills.html", "/compare.html", "/runs.html", "/replay.html"]) {
        await open(labBase + p, "document.querySelector('header nav')");
        check(`Nav ${p}: Replay links to the integrated page in the same tab`, (await js("(() => { const a = [...document.querySelectorAll('header nav a')].find((x) => x.textContent === 'Replay'); return a.getAttribute('href') + '|' + (a.target || ''); })()")) === "/replay.html|");
    }
    await open(`${labBase}/library.html`, "document.querySelector('#list .entry, #list > *')");
    const libLinks = await js("(async () => { const d = await (await fetch('/api/library')).json(); return JSON.stringify(d.entries.flatMap((e) => e.replays.map((r) => r.url)).filter((u) => !u.startsWith('/replay.html?'))); })()");
    check("Library: every replay link points to /replay.html", libLinks === "[]", String(libLinks).slice(0, 200));
    await shot("replay_nav_library.png");

    // ---- full-width leaderboard underneath the entire replay viewer + multi-viewport visual validation -----------------------
    if (hybridRec) {
        await open(`${labBase}/${hybridRec.query}`, "document.body.dataset.replayVerified === 'ok'");
        // the leaderboard reads the whole Model Library; on a loaded machine with many runs that can take well over 20 s
        await waitFor("document.getElementById('leaderboard-section').dataset.loaded === '1'", 90000);
        await seek(40);
        await click("act-mode-skills");
        // Verify leaderboard placement: full width underneath #main, NOT inside a sidebar
        const lbGeo = JSON.parse(await js(`JSON.stringify((() => {
            const m = document.getElementById('main').getBoundingClientRect();
            const lb = document.getElementById('leaderboard-section').getBoundingClientRect();
            const inSide = !!document.getElementById('leaderboard-section').closest('#replays, #activity');
            return { mBottom: Math.round(m.bottom), lbTop: Math.round(lb.top), mW: Math.round(m.width), lbW: Math.round(lb.width), inSide, rows: document.querySelectorAll('#sfv-lb-table tbody tr').length };
        })())`));
        check("Leaderboard sits full-width underneath the entire replay viewer (not in a sidebar)",
            !lbGeo.inSide && lbGeo.lbTop >= lbGeo.mBottom - 2 && lbGeo.lbW >= lbGeo.mW * 0.9 && lbGeo.rows > 0, JSON.stringify(lbGeo));
        // Aggregate Evaluations view: aggregate scope and cumulative PPO vs current run; no engine column, filter or compare boxes
        await click("sfv-lb-tab-agg");
        await sleep(250);
        const aggTxt = await js("document.getElementById('leaderboard-section').textContent");
        const hasScopeTag = await js("!!document.querySelector('#sfv-lb-table .lb-scope')");
        check("Leaderboard Aggregate view shows cumulative/current steps, without scope tags, engine labels or compare boxes",
            !hasScopeTag && !aggTxt.includes("LEGACY") && !aggTxt.includes("STRICT") && (aggTxt.includes("Cumulative PPO") || aggTxt.includes("current run")) &&
            (await js("!document.getElementById('sfv-lb-engine') && !document.querySelector('#sfv-lb-table input[type=checkbox]') && !document.getElementById('sfv-lb-compare')")) === true);
        // pages of 5 or 10 rows
        const pageOk = JSON.parse(await js(`JSON.stringify((() => {
            const sel = document.getElementById('sfv-lb-page-size'), rows = () => document.querySelectorAll('#sfv-lb-table tbody tr').length;
            sel.value = '5'; sel.dispatchEvent(new Event('change'));
            const five = rows(), next = document.getElementById('sfv-lb-next'), firstRank = () => document.querySelector('#sfv-lb-table tbody td')?.textContent;
            const canNext = !next.disabled; if (canNext) next.click();
            const second = firstRank();
            sel.value = '10'; sel.dispatchEvent(new Event('change'));
            return { five, canNext, second, ten: rows(), back: firstRank() };
        })())`));
        check("Leaderboard pages by 5 or 10 rows", pageOk.five <= 5 && pageOk.ten <= 10 && pageOk.back === "1" && (!pageOk.canNext || pageOk.second === "6"), JSON.stringify(pageOk));
        // the model name opens the Models page
        check("Leaderboard model names link to the Models page",
            (await js("[...document.querySelectorAll('#sfv-lb-table a.lb-name')].every((a) => a.getAttribute('href').startsWith('/models.html?id='))")) === true);
        await js("document.getElementById('leaderboard-section').scrollIntoView()");
        await sleep(200);
        await shot("showcase_leaderboard_agg.png");
        // Switch to Individual Replays view (its tab says these are single games; rows carry no scope badge), and Watch opens replay in viewer
        await click("sfv-lb-tab-games");
        await sleep(250);
        const gameTxt = await js("document.getElementById('leaderboard-section').textContent");
        check("Leaderboard Individual Replays view shows single-game scores under its own tab, without a SINGLE GAME badge on each row",
            !gameTxt.includes("SINGLE GAME") && gameTxt.includes("Replay Score"));
        await shot("showcase_leaderboard_games.png");
        // Watch a different replay directly from the leaderboard
        const watched = await js(`(() => {
            const btn = [...document.querySelectorAll('#sfv-lb-table .lb-watch-btn')].find((b) => b.textContent.trim() === 'Watch');
            if (!btn) return false;
            btn.click();
            return true;
        })()`);
        if (watched) {
            check("Leaderboard Watch button opens the associated replay directly in the viewer",
                await waitFor(`document.body.dataset.loadedRecordingId !== ${JSON.stringify(hybridRec.recording_id)} && document.body.dataset.replayVerified === 'ok'`, 15000));
        }
        // Multi-viewport visual & overflow validation (1920, 1440, 1152, 800, 360)
        await open(`${labBase}/${hybridRec.query}`, "document.body.dataset.replayVerified === 'ok'");
        await seek(40);
        await click("act-mode-skills");
        await waitFor("document.querySelectorAll('#sfv-lb-table tbody tr').length > 0", 15000);
        for (const [vp, w, h] of [["1920", 1920, 1080], ["1440", 1440, 1000], ["1152", 1152, 900], ["800", 800, 900], ["360", 360, 800]]) {
            await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: w <= 480 });
            await sleep(250);
            const m = JSON.parse(await js("JSON.stringify([document.documentElement.scrollWidth, document.documentElement.clientWidth])"));
            check(`Showcase viewer + leaderboard at ${vp}px: no horizontal overflow`, m[0] <= m[1] + 1, `${m[0]} vs ${m[1]}`);
            await shot(`showcase_${vp}.png`);
        }
        await send("Emulation.clearDeviceMetricsOverride");
    }
} catch (e) {
    check("the check ran to completion", false, String(e?.stack ?? e));
} finally { kill(); }
console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
