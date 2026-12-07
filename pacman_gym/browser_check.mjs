// Real-time headless browser check of the demo page via the DevTools protocol (Node 22+, no packages).
// usage: node browser_check.mjs <browser.exe> <url> <screenshot.png> [<replay-mode url> <replay screenshot.png>]
// With a replay-mode url (the page served from the repository root, ?mode=replay), every listed replay is played
// through the page's controls at 20x to the end, then sought back to the middle and played to the end again; the
// page compares the engine state at the end with the recorded outcome and final state digest each time.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, url, shotPath, replayUrl, replayShotPath] = process.argv.slice(2);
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
    if (replayUrl) {
        const js = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true })).result.value;
        const waitFor = async (expression, ms) => {
            for (let t = 0; t < ms; t += 200) { const v = await js(expression); if (v) return v; await sleep(200); }
            return null;
        };
        const ds = (k) => js(`document.body.dataset.${k} ?? ""`);
        await send("Page.navigate", { url: replayUrl });
        const count = Number(await waitFor("document.body.dataset.replaysLoaded", 15000));
        console.log(`replay list: ${count} replays`);
        const files = JSON.parse(await js("JSON.stringify([...document.getElementById('replay-select').options].map(o => o.value))") ?? "[]");
        await js("(() => { const s = document.getElementById('speed'); s.value = '20'; s.dispatchEvent(new Event('change')); })()");
        for (const f of files) {
            await js(`(() => { const s = document.getElementById('replay-select'); s.value = ${JSON.stringify(f)}; s.dispatchEvent(new Event('change')); })()`);
            await waitFor(`document.body.dataset.replayFile === ${JSON.stringify(f)} && document.body.dataset.replayVerified`, 15000);
            const verified = await ds("replayVerified");
            const runToEnd = async () => {
                const before = Number(await ds("replayEnds") || 0);
                await js("document.getElementById('play').click()");
                await waitFor(`Number(document.body.dataset.replayEnds || 0) > ${before}`, 60000);
                return { end: await ds("replayEnd"), hud: await js("document.getElementById('hud').textContent"),
                         result: await js("document.getElementById('replay-result').textContent") };
            };
            const first = await runToEnd();
            const n = Number(await js("document.getElementById('timeline').max"));
            await js(`(() => { const t = document.getElementById('timeline'); t.value = ${Math.floor(n / 2)}; t.dispatchEvent(new Event('input')); })()`);
            const mid = await js("document.getElementById('hud').textContent");
            const second = await runToEnd();
            console.log(`replay ${f}: recording verified=${verified}, playback end=${first.end || "none"}, ` +
                `after seek to ${Math.floor(n / 2)}=${second.end || "none"}`);
            console.log(`  end HUD: ${first.hud}`);
            console.log(`  mid HUD: ${mid}`);
            console.log(`  ${first.result}`);
        }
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
