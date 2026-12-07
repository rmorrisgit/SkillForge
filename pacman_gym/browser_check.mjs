// Real-time headless browser check of the demo page via the DevTools protocol (Node 22+, no packages).
// usage: node browser_check.mjs <browser.exe> <url> <screenshot.png>
//            [<bundled replay-mode url> <fixture-list replay-mode url> <replay screenshot.png> <upload.json> <tampered.json> <invalid.json>]
// Replay mode (the demo page with ?mode=replay): the bundled list as shipped (possibly empty), a served list holding a
// test fixture, and files opened through the page's file input (a valid replay, a tampered one, one that is not a
// replay). Every playable replay is played through the page's controls at 20x to the end, then sought back to the
// middle and played to the end again; the page compares the engine state at the end with the recorded outcome and
// final state digest each time.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, url, shotPath, bundledUrl, listUrl, replayShotPath, uploadPath, tamperedPath, invalidPath] = process.argv.slice(2);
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
        const openList = async (url) => {
            await send("Page.navigate", { url });
            const list = await waitFor("document.body.dataset.replayList", 15000);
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
            const training = await js("document.querySelector('#replay-meta .training')?.textContent ?? 'none'");
            const second = await runToEnd();
            console.log(`${label} ${f}: recording verified=${verified}, playback end=${first.end || "none"}, ` +
                `after seek to ${Math.floor(n / 2)}=${second.end || "none"}, telemetry bars=${bars}`);
            console.log(`  ${training}`);
            console.log(`  end HUD: ${first.hud}`);
            console.log(`  mid HUD: ${mid}`);
            console.log(`  ${first.result}`);
        };
        const playList = async () => {
            const files = JSON.parse(await js("JSON.stringify([...document.getElementById('replay-select').options].map(o => o.value))") ?? "[]");
            for (const f of files) {
                await js(`(() => { const s = document.getElementById('replay-select'); s.value = ${JSON.stringify(f)}; s.dispatchEvent(new Event('change')); })()`);
                await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(f)} && document.body.dataset.replayVerified`, 15000);
                await playLoaded("replay", f);
            }
            return files.length;
        };
        const upload = async (path) => {
            const { root } = await send("DOM.getDocument");
            const { nodeId } = await send("DOM.querySelector", { nodeId: root.nodeId, selector: "#replay-file" });
            await send("DOM.setFileInputFiles", { nodeId, files: [path] });
        };
        // 1. the bundled list as shipped (may be empty)
        const bundled = await openList(bundledUrl);
        const n = bundled === "ok" ? await playList() : 0;
        console.log(`bundled replays: list=${bundled || "none"}, ${n} played, message: ${await text("replay-meta")}`);
        // layout: selector labels, metadata lines, and no horizontal overflow at narrow widths
        const labels = JSON.parse(await js("JSON.stringify([...document.getElementById('replay-select').options].map(o => o.textContent))") ?? "[]");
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
        // 2. a served list with a test fixture
        const listed = await openList(listUrl);
        console.log(`fixture list: list=${listed || "none"}, ${listed === "ok" ? await playList() : 0} played`);
        // 3. opened files: a valid replay, a tampered one (must fail verification), and a file that is not a replay
        const name = (p) => p.split(/[\\/]/).pop();
        await upload(uploadPath);
        await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(name(uploadPath))} && document.body.dataset.replayVerified`, 15000);
        await playLoaded("upload", name(uploadPath));
        await upload(tamperedPath);
        await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(name(tamperedPath))}`, 15000);
        console.log(`upload ${name(tamperedPath)}: recording verified=${await ds("replayVerified")}, message: ${await text("replay-verify")}`);
        const errs = Number(await ds("replayErrors") || 0);
        await upload(invalidPath);
        await waitFor(`Number(document.body.dataset.replayErrors || 0) > ${errs}`, 15000);
        console.log(`upload ${name(invalidPath)}: rejected=${Number(await ds("replayErrors") || 0) > errs}, ` +
            `still loaded=${await ds("replayFile")}, message: ${await ds("replayError")}`);
        const rshot = await send("Page.captureScreenshot", { format: "png" });
        writeFileSync(replayShotPath, Buffer.from(rshot.data, "base64"));
    }
    console.log(`page errors: ${errors.length ? errors.join(" | ") : "none"}`);
    ws.close();
} finally {
    // kill the whole browser process tree (Edge/Chrome child processes outlive the parent otherwise)
    if (process.platform === "win32") { spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); }
    else { proc.kill(); }
}
