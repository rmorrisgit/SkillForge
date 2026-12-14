// Real-time headless browser check of the demo page via the DevTools protocol (Node 22+, no packages).
// usage: node browser_check.mjs <browser.exe> <baseline url> <screenshot.png>
//            [<bundled replay-mode url> <fixture-list replay-mode url> <replay screenshot.png> <upload.json> <tampered.json> <invalid.json>]
// Baseline mode (?mode=baseline): preserved pathfinding baseline plays and increases best score.
// Landing screen (/): arcade banner and PRESS ENTER button open replay mode via click or Enter key.
// Replay mode (the demo page with ?mode=replay or direct ?replay=): the bundled list as shipped (possibly empty),
// and a served fixture list holding valid, tampered, invalid, hybrid and no-telemetry replays. Every playable replay
// is played through the page's controls at 20x to the end, then sought back to the middle and played to the end again;
// the page compares the engine state at the end with the recorded outcome and final state digest each time. For every
// replay the Activity panel is exercised as well (seek, restart, speed, pause, click-to-seek, follow/scroll, mode switch, collapse).
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, url, shotPath, bundledUrl, listUrl, replayShotPath, uploadPath, tamperedPath, invalidPath, hybridPath, plainPath] = process.argv.slice(2);
const port = 9333;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "pm_cdp_"))}`, "--window-size=480,600", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
try {
    let targets = null;
    for (let i = 0; i < 50 && !targets; i++) {
        try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); }
    }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r));
    console.log(`connected to ${page.url}`);
    let id = 0; const pending = new Map(); const errors = [];
    ws.addEventListener("message", (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
        if (m.method === "Runtime.exceptionThrown") { errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); }
        if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") { errors.push(m.params.args.map((a) => a.value ?? a.description).join(" ")); }
    });
    const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
    const hud = async () => (await send("Runtime.evaluate", { expression: "document.getElementById('hud').textContent" })).result.value;
    await send("Runtime.enable");
    await send("Page.enable");
    await send("Page.navigate", { url });
    await sleep(3000);
    console.log(`t=3s  HUD: ${await hud()}`);
    await sleep(10000);
    console.log(`t=13s HUD: ${await hud()}`);
    await send("Runtime.evaluate", { expression: "document.getElementById('fast').click()" });
    await sleep(15000);
    console.log(`t=28s HUD (10x speed for last 15 s): ${await hud()}`);
    const shot = await send("Page.captureScreenshot", { format: "png" });
    writeFileSync(shotPath, Buffer.from(shot.data, "base64"));
    if (bundledUrl) {
        const js = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true })).result.value;
        const waitFor = async (expression, ms) => {
            for (let t = 0; t < ms; t += 200) { const v = await js(expression); if (v) return v; await sleep(200); }
            return null;
        };
        const ds = (k) => js(`document.body.dataset.${k} ?? ""`);
        const text = (id) => js(`document.getElementById(${JSON.stringify(id)}).textContent`);
        const defaultModes = [];
        const openList = async (url) => {
            await send("Page.navigate", { url });
            const list = await waitFor("document.body.dataset.replayList", 15000);
            if (list === "ok") { await waitFor("document.body.dataset.activityMode", 15000); defaultModes.push(await ds("activityMode")); }
            await js("(() => { const s = document.getElementById('speed'); s.value = '20'; s.dispatchEvent(new Event('change')); })()");
            return list;
        };
        // play the loaded replay to the end, seek to the middle, play to the end again; returns one report line
        const playLoaded = async (label, f) => {
            const verified = await ds("replayVerified");
            const runToEnd = async () => {
                const before = Number(await ds("replayEnds") || 0);
                await js("document.getElementById('play').click()");
                await waitFor(`Number(document.body.dataset.replayEnds || 0) > ${before}`, 90000);
                return { end: await ds("replayEnd"), hud: await text("hud"), result: await text("replay-result") };
            };
            const first = await runToEnd();
            const n = Number(await js("document.getElementById('timeline').max"));
            await js(`(() => { const t = document.getElementById('timeline'); t.value = ${Math.floor(n / 2)}; t.dispatchEvent(new Event('input')); })()`);
            const mid = await text("hud");
            const bars = await js("document.querySelectorAll('#probs .bar').length");
            const training = await js("document.querySelector('#replay-meta .ab-recorded')?.textContent ?? 'none'");
            const second = await runToEnd();
            console.log(`${label} ${f}: recording verified=${verified}, playback end=${first.end || "none"}, ` +
                `after seek to ${Math.floor(n / 2)}=${second.end || "none"}, telemetry bars=${bars}`);
            console.log(`  ${training}`);
            console.log(`  end HUD: ${first.hud}`);
            console.log(`  mid HUD: ${mid}`);
            console.log(`  ${first.result}`);
            await safeActivityChecks(label, f);
        };
        // a broken page must produce a FAIL line, not end the whole browser check
        const safeActivityChecks = async (label, f, extra) => {
            try { await activityChecks(label, f, extra); }
            catch (e) { console.log(`activity ${label} ${f}: 0 checks, failed=${JSON.stringify([`check error: ${e.message}`])}`); }
        };
        // Activity panel checks on the loaded replay; prints one line, "failed=[]" when everything held
        const activityChecks = async (label, f, expect_) => {
            const failed = []; let count = 0;
            const expect = (name, ok, detail = "") => { count++; if (!ok) failed.push(detail ? `${name} (${detail})` : name); };
            const seekTo = (v) => js(`(() => { const t = document.getElementById('timeline'); t.value = ${v}; t.dispatchEvent(new Event('input')); })()`);
            const click = (id) => js(`document.getElementById(${JSON.stringify(id)}).click()`);
            const setSpeed = (v) => js(`(() => { const s = document.getElementById('speed'); s.value = '${v}'; s.dispatchEvent(new Event('change')); })()`);
            const state = async () => JSON.parse(await js(`JSON.stringify((() => {
                const rows = [...document.querySelectorAll('#act-rows .arow')], ks = rows.map((r) => Number(r.dataset.k)), t = document.getElementById('timeline');
                return { k: Number(t.value), n: Number(t.max), shown: Number(document.body.dataset.activityShown ?? -1), total: Number(document.body.dataset.activityTotal ?? -1),
                         rows: rows.length, maxK: ks.length ? Math.max(...ks) : -1, lastK: ks.length ? ks[ks.length - 1] : -1,
                         sig: JSON.stringify(rows.map((r) => r.textContent)), play: document.getElementById('play').textContent,
                         first: document.querySelector('#act-summary .v')?.textContent ?? "", mode: document.body.dataset.activityMode };
            })())`));
            const hybrid = (await ds("activity")) === "hybrid";
            const s0 = await state();
            expect("Moves is the panel's view after loading", s0.mode === "moves", s0.mode);
            await setSpeed("2");
            await seekTo(0);
            const n = (await state()).n, mid = Math.floor(n / 2);
            await seekTo(n);
            let s = await state();
            expect("end: every move listed, decision counter at the end", s.shown === s.total && s.total > 0 && s.lastK <= n && s.first === String(n) && s.rows <= 700,
                JSON.stringify({ n, shown: s.shown, total: s.total, lastK: s.lastK, first: s.first }));
            await seekTo(mid); const sigBack = (await state()).sig; s = await state();
            expect("seek back: later entries gone", s.shown < s.total && s.maxK <= mid && s.first === String(mid), JSON.stringify({ mid, shown: s.shown, maxK: s.maxK, first: s.first }));
            await seekTo(0); s = await state();
            expect("seek to start: feed empty", s.shown === 0 && s.rows === 0 && s.first === "0", JSON.stringify(s.shown));
            await seekTo(mid); const sigForward = (await state()).sig;
            expect("same history whether reached by seeking back or forward", sigBack === sigForward);
            // modes
            await click("act-mode-moments"); s = await state();
            expect("key moments: only events up to the position", s.mode === "moments" && s.maxK <= mid && s.shown <= s.total, JSON.stringify({ maxK: s.maxK, mid }));
            await seekTo(n); s = await state();
            expect("key moments: all events at the end, including the outcome", s.shown === s.total && s.total > 0 && s.lastK === n, JSON.stringify({ shown: s.shown, total: s.total }));
            const skillsDisabled = await js("document.getElementById('act-mode-skills').disabled");
            expect("skills view available exactly for hybrid replays", skillsDisabled === !hybrid);
            if (hybrid) {
                await click("act-mode-skills"); s = await state();
                expect("skills view lists selections at the end", s.mode === "skills" && s.shown > 0 && s.shown === s.total, JSON.stringify({ shown: s.shown, total: s.total }));
                const sum = await text("act-summary");
                expect("hybrid summary shows both skill shares", /skill % decisions/.test(sum) && /skill % env steps/.test(sum));
            } else {
                expect("standard replay: no skill figures in the summary", !/skill/.test(await text("act-summary")));
            }
            // the default Moves view: grouped, position-only, nothing ahead of the replay, rows updated as a move grows
            await click("act-mode-moves"); await seekTo(n); s = await state();
            expect("moves: grouped (rows well below decisions) and ending at the end", s.mode === "moves" && s.shown > 0 && s.shown <= 0.6 * n && s.lastK <= n,
                JSON.stringify({ shown: s.shown, n, lastK: s.lastK }));
            await seekTo(mid); const mFwd = await state();
            await seekTo(mid + 1); await seekTo(mid); const mAgain = await state();
            expect("moves: stepping forward and back restores the newest row exactly", mAgain.sig === mFwd.sig);
            const grow = JSON.parse(await js(`JSON.stringify((() => { const r = document.querySelectorAll('#act-rows .arow'); return r.length ? r[r.length - 1].textContent : ""; })())`));
            expect("moves: rows show one chosen action each with its timestamp", /^\d+:\d\d\.\d/.test(grow) && !/policy chose/.test(mFwd.sig), grow.slice(0, 80));
            const mTarget = JSON.parse(await js(`JSON.stringify((() => { const r = document.querySelectorAll('#act-rows .arow'); const row = r[r.length >> 1]; const k = Number(row.dataset.k); row.click(); return k; })())`));
            s = await state();
            expect("moves: clicking a row seeks to its first step and pauses; it becomes the newest row", s.k === mTarget && s.lastK === mTarget && s.play === "Play", JSON.stringify({ mTarget, k: s.k, lastK: s.lastK }));
            // playback: entries follow the position, never run ahead; pausing freezes the feed
            await seekTo(mid); await click("play");
            let ahead = 0, mismatch = 0;
            for (let i = 0; i < 4; i++) { await sleep(200); const t = await state(); if (t.maxK > t.k) ahead++; if (t.first !== String(t.k)) mismatch++; }
            expect("during playback no entry is ahead of the replay and the feed matches the position", ahead === 0 && mismatch === 0, `ahead ${ahead}, mismatch ${mismatch}`);
            await click("play"); const p1 = await state(); await sleep(500); const p2 = await state();
            expect("pausing freezes the feed", p1.play === "Play" && p1.k === p2.k && p1.shown === p2.shown && p2.k > mid, JSON.stringify([p1.k, p2.k, mid]));
            // restart clears the feed
            await click("restart"); s = await state(); await click("play");
            expect("restart clears the feed and replays from the start", s.k <= 3 && s.first === String(s.k) && s.rows <= s.k, JSON.stringify({ k: s.k, rows: s.rows }));
            // another replay position at 0.25x and 20x gives the same entries for the same position
            await setSpeed("0.25"); await seekTo(mid); await click("play"); await sleep(400); await click("play");
            const slow = await state(); await setSpeed("20"); await seekTo(slow.k); const fast = await state();
            expect("same position, same feed at 0.25x and 20x", slow.sig === fast.sig && slow.shown === fast.shown);
            // follow the latest entry until the user scrolls back
            await setSpeed("20"); await seekTo(mid);
            const bottom = () => js("(() => { const b = document.getElementById('act-feed'); return b.scrollHeight - b.scrollTop - b.clientHeight < 30; })()");
            expect("feed follows the latest entry", await bottom());
            await js("(() => { const b = document.getElementById('act-feed'); b.scrollTop = 0; b.dispatchEvent(new Event('scroll')); })()");
            await click("play"); await sleep(500); await click("play");
            const held = JSON.parse(await js("JSON.stringify((() => { const b = document.getElementById('act-feed'); return [b.scrollTop, document.getElementById('act-latest').hidden]; })())"));
            expect("scrolled back: feed stays put and offers 'jump to latest'", held[0] < 60 && held[1] === false, JSON.stringify(held));
            await click("act-latest");
            expect("jump to latest returns to the newest entry", await bottom());
            // collapse and expand
            await click("act-toggle");
            expect("panel collapses", (await js("document.getElementById('activity').classList.contains('collapsed') && getComputedStyle(document.getElementById('act-body')).display === 'none'")) === true);
            await click("act-toggle");
            expect("panel expands again", (await js("getComputedStyle(document.getElementById('act-body')).display !== 'none'")) === true);
            // what the panel says about the telemetry it has
            const info = await text("act-info");
            expect("panel states the evaluation mode and what is recorded", /evaluation:/.test(info) && /action probabilities:/.test(info) && /action mask:/.test(info));
            if (expect_) { await seekTo(mid); await expect_(expect, await state(), info); }
            await seekTo(n);
            console.log(`activity ${label} ${f}: ${count} checks, failed=${JSON.stringify(failed)}`);
        };
        // The game stays centred in the viewport whatever the panel does; the panel sits to its right on wide screens, below it on narrow ones
        const layoutChecks = async () => {
            const failed = []; let count = 0;
            const expect = (name, ok, detail = "") => { count++; if (!ok) failed.push(detail ? `${name} (${detail})` : name); };
            const geo = async () => JSON.parse(await js(`JSON.stringify((() => {
                const r = (id) => { const b = document.getElementById(id).getBoundingClientRect(); return { l: b.left, r: b.right, t: b.top, b: b.bottom, w: b.width }; };
                const a = document.getElementById('activity');
                return { iw: window.innerWidth, vw: document.documentElement.clientWidth, sw: document.documentElement.scrollWidth, canvas: r('c'), stage: r('stage'),
                         act: a.hidden ? null : r('activity'), play: r('play'), probs: r('probs') };
            })())`));
            const centre = (g) => (g.canvas.l + g.canvas.r) / 2 - g.vw / 2;
            expect("Moves is the default view after loading a page", defaultModes.length > 0 && defaultModes.every((m) => m === "moves"), JSON.stringify(defaultModes));
            for (const width of [1440, 1280, 1152, 1000, 800, 600]) {
                await send("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: false });
                await sleep(250);
                const g = await geo();
                expect(`${width}px: game centred`, Math.abs(centre(g)) <= 1, `off by ${centre(g).toFixed(1)}px`);
                expect(`${width}px: no horizontal overflow`, g.sw <= g.vw, `${g.sw} > ${g.vw}`);
                expect(`${width}px: controls and probability bars under the game`, g.play.t > g.canvas.b && g.probs.t > g.canvas.b);
                if (g.iw >= 1152) expect(   // the CSS breakpoint is on the window width, scrollbar included
                    `${width}px: panel to the right of the game, top-aligned, proportional width`,
                    g.act && g.act.l >= g.stage.r && g.act.r <= g.vw && Math.abs(g.act.t - g.canvas.t) < 30 && g.act.w <= 420, JSON.stringify(g.act));
                else expect(`${width}px: panel stacked under the game`, g.act && g.act.t >= g.stage.b - 1 && g.act.r <= g.vw, JSON.stringify({ act: g.act, stage: g.stage }));
                if (width === 1280 || width === 800) {
                    await js("document.getElementById('act-toggle').click()"); await sleep(150);
                    const c = await geo();
                    expect(`${width}px: collapsing the panel does not move the game`, Math.abs(centre(c) - centre(g)) <= 0.5 && Math.abs(c.canvas.t - g.canvas.t) <= 0.5);
                    await js("document.getElementById('act-toggle').click()"); await sleep(150);
                }
            }
            await send("Emulation.clearDeviceMetricsOverride");
            console.log(`activity layout: ${count} checks, failed=${JSON.stringify(failed)}`);
        };
        const playList = async () => {
            // the bundled replays; this machine's own recordings (data-local, from index.local.json) vary per machine and are not checked here
            const files = JSON.parse(await js("JSON.stringify([...document.getElementById('replay-select').options].filter(o => !o.dataset.local).map(o => o.value))") ?? "[]");
            for (const f of files) {
                await js(`(() => { const s = document.getElementById('replay-select'); s.value = ${JSON.stringify(f)}; s.dispatchEvent(new Event('change')); })()`);
                await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(f)} && document.body.dataset.replayVerified`, 15000);
                await playLoaded("replay", f);
            }
            return files.length;
        };
        const selectListed = async (fname) => {
            await js(`(() => { const s = document.getElementById('replay-select'); s.value = ${JSON.stringify(fname)}; s.dispatchEvent(new Event('change')); })()`);
        };
        // 0. landing screen on / (strips query string from bundledUrl; fresh session)
        const landingUrl = bundledUrl.replace(/\?.*$/, "");
        await js("sessionStorage.clear()");
        await send("Page.navigate", { url: landingUrl });
        await waitFor("document.body.dataset.viewerMode === 'landing'", 15000);
        const landingOk = await js("!document.getElementById('landing-screen').hidden && document.getElementById('viewer-shell').hidden && !document.getElementById('replay-file') && document.getElementById('enter-prompt').textContent.trim() === 'CLICK ANYWHERE OR PRESS ENTER'");
        await js("document.getElementById('landing-screen').click()");
        const enteredReplay = await waitFor("document.body.dataset.viewerMode === 'replay' && document.body.dataset.replayList", 15000);
        console.log(`landing: ok=${Boolean(landingOk)} entered=${Boolean(enteredReplay)}`);
        // 1. the bundled list as shipped (may be empty)
        const bundled = await openList(bundledUrl);
        const n = bundled === "ok" ? await playList() : 0;
        console.log(`bundled replays: list=${bundled || "none"}, ${n} played, message: ${await text("replay-meta")}`);
        if (n) await layoutChecks();
        // layout: selector labels, metadata lines, and no horizontal overflow at narrow widths
        // the bundled entries only: this machine's own recordings (index.local.json, marked data-local) carry free-form titles
        const labels = JSON.parse(await js("JSON.stringify([...document.getElementById('replay-select').options].filter(o => !o.dataset.local).map(o => o.textContent))") ?? "[]");
        const metaLines = await js("document.querySelectorAll('#replay-meta div').length");
        const overflow = [];
        for (const width of [480, 360]) {
            await send("Emulation.setDeviceMetricsOverride", { width, height: 700, deviceScaleFactor: 1, mobile: false });
            await sleep(300);
            const m = JSON.parse(await js("JSON.stringify([document.documentElement.scrollWidth, document.documentElement.clientWidth])"));
            overflow.push(`${width}px: scrollWidth=${m[0]} clientWidth=${m[1]}`);
        }
        await send("Emulation.clearDeviceMetricsOverride");
        console.log(`layout: labels=${JSON.stringify(labels)} max label length=${Math.max(0, ...labels.map((l) => l.length))} ` +
            `meta lines=${metaLines}; ${overflow.join("; ")}`);
        // 2. a served list with test fixtures (valid, tampered, invalid, hybrid, no-telemetry)
        const listed = await openList(listUrl);
        const name = (p) => p.split(/[\\/]/).pop();
        await waitFor("document.body.dataset.replayFile === 'listed.json' && document.body.dataset.replayVerified", 15000);
        await playLoaded("replay", "listed.json");
        console.log(`fixture list: list=${listed || "none"}, 1 played`);
        // 3. additional registered fixture replays: valid, tampered (must fail verification), and invalid JSON
        await selectListed(name(uploadPath));
        await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(name(uploadPath))} && document.body.dataset.replayVerified`, 15000);
        await playLoaded("upload", name(uploadPath));
        await selectListed(name(tamperedPath));
        await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(name(tamperedPath))}`, 15000);
        console.log(`upload ${name(tamperedPath)}: recording verified=${await ds("replayVerified")}, message: ${await text("replay-verify")}`);
        const errs = Number(await ds("replayErrors") || 0);
        await selectListed(name(invalidPath));
        await waitFor(`Number(document.body.dataset.replayErrors || 0) > ${errs}`, 15000);
        console.log(`upload ${name(invalidPath)}: rejected=${Number(await ds("replayErrors") || 0) > errs}, ` +
            `still loaded=${await ds("replayFile")}, message: ${await ds("replayError")}`);
        // 4. a synthetic hybrid replay (test fixture) and one without telemetry, selected from the fixture list
        if (hybridPath) {
            await selectListed(name(hybridPath));
            await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(name(hybridPath))} && document.body.dataset.replayVerified && document.body.dataset.activity`, 15000);
            await safeActivityChecks("hybrid", name(hybridPath), async (expect, s) => {
                expect("hybrid rows name the skill and the primitive action it executed", /Fixture Alpha/.test(s.sig) && /\bran /.test(s.sig));
                const probs = await text("probs");
                expect("hybrid probability panel names the skills", /Fixture Alpha/.test(probs) && /fixture_beta@v2/.test(probs), probs.slice(0, 80));
            });
            // a screenshot of the populated panel, for review
            await js("document.getElementById('speed').value = '20'");
            await js(`(() => { const t = document.getElementById('timeline'); t.value = Math.floor(t.max * 0.4); t.dispatchEvent(new Event('input')); })()`);
            await js("document.getElementById('act-mode-skills').click()");
            await sleep(300);
            const rshot = await send("Page.captureScreenshot", { format: "png" });
            writeFileSync(replayShotPath, Buffer.from(rshot.data, "base64"));
        }
        if (plainPath) {
            await selectListed(name(plainPath));
            await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(name(plainPath))} && document.body.dataset.replayVerified && document.body.dataset.activity`, 15000);
            await safeActivityChecks("no-telemetry", name(plainPath), async (expect, s, info) => {
                expect("no telemetry: moves listed without any probability", s.rows > 0 && !/%/.test(s.sig) && /not recorded/.test(info));
                expect("no telemetry: the probability panel says so", /no action-probability telemetry/.test(await text("probs")));
            });
        }
        if (!hybridPath) {
            const rshot = await send("Page.captureScreenshot", { format: "png" });
            writeFileSync(replayShotPath, Buffer.from(rshot.data, "base64"));
        }
    }
    console.log(`page errors: ${errors.length ? errors.join(" | ") : "none"}`);
    ws.close();
} finally {
    // kill the whole browser process tree (Edge/Chrome child processes outlive the parent otherwise)
    if (process.platform === "win32") { spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); }
    else { proc.kill(); }
}
