// Real-time headless browser check of the demo page via the DevTools protocol (Node 22+, no packages).
// usage: node browser_check.mjs <browser.exe> <url> <screenshot.png>
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, url, shotPath] = process.argv.slice(2);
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
    console.log(`page errors: ${errors.length ? errors.join(" | ") : "none"}`);
    ws.close();
} finally {
    // kill the whole browser process tree (Edge/Chrome child processes outlive the parent otherwise)
    if (process.platform === "win32") { spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); }
    else { proc.kill(); }
}
