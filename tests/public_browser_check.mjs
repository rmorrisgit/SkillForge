// Headless browser smoke test of the public-only deployment (Node 22+, zero npm packages):
//   node tests/public_browser_check.mjs <browser.exe> <base_url>        (a server started with SKILLFORGE_PUBLIC=1 or --public)
// Loads the Replays, Models and Discoveries pages and checks that each renders, throws no script error, requests nothing the public server
// refuses, has no link into the Lab (not even a hidden one), and that a leaderboard Watch button opens the replay in place.
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base, outFile] = process.argv.slice(2);          // outFile (optional): every line is also appended there, synchronously
if (!browserPath || !base) {
    console.error("Usage: node tests/public_browser_check.mjs <browser.exe> <base_url> [results.txt]");
    process.exit(2);
}
if (outFile) writeFileSync(outFile, "");
// with an output file nothing goes to stdout (a terminal nobody reads can block console writes); without one, stdout only
const log = (line) => { if (outFile) appendFileSync(outFile, line + "\n"); else console.log(line); };
const port = 9366;
const userDir = mkdtempSync(join(tmpdir(), "public_cdp_"));
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${userDir}`, "--window-size=1440,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const check = (name, ok, detail = "") => {
    log(`${ok ? "PASS" : "FAIL"}  ${name}${detail && !ok ? "  (" + detail + ")" : ""}`);
    if (!ok) failed++;
};
const cleanup = () => {
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" });
    else proc.kill();
    try { rmSync(userDir, { recursive: true, force: true }); } catch { /* ignore */ }
};
const watchdog = setTimeout(() => { log("TIMEOUT"); cleanup(); process.exit(2); }, 240000);   // kept referenced: it also keeps the process alive

const LAB_PAGE = /\/(experiments|library|runs|overview|compare|evaluation|discovery|skills|replay|capabilities)\.html/;

try {
    let targets = null;
    for (let i = 0; i < 60 && !targets; i++) {
        try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(150); }
    }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    ws.onclose = (ev) => { log(`ERROR browser connection closed (code ${ev.code})`); cleanup(); process.exit(2); };
    let seq = 0;
    const pending = new Map(), errors = [], badResponses = [], urls = new Map();
    ws.onmessage = (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) {
            const { res, rej } = pending.get(m.id);
            pending.delete(m.id);
            if (m.error) rej(new Error(m.error.message)); else res(m.result);
        }
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params?.exceptionDetails?.exception?.description || m.params?.exceptionDetails?.text);
        if (m.method === "Network.requestWillBeSent") urls.set(m.params.requestId, m.params.request.url);
        if (m.method === "Network.responseReceived" && m.params.response.status >= 400) {
            badResponses.push(`${m.params.response.status} ${new URL(m.params.response.url).pathname}`);
        }
        if (m.method === "Network.loadingFailed" && !m.params.canceled) badResponses.push(`failed ${urls.get(m.params.requestId)}`);
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
        const id = ++seq;
        pending.set(id, { res, rej });
        ws.send(JSON.stringify({ id, method, params }));
    });
    const evalJs = async (expression) => {
        // a 10 s cap per evaluation, so a busy or navigating page cannot stall the whole check
        const r = await Promise.race([send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }),
            sleep(10000).then(() => { throw new Error("evaluation timed out"); })]);
        if (r.exceptionDetails) throw new Error(r.exceptionDetails.text);
        return r.result?.value;
    };
    const waitFor = async (expr, ms = 20000) => {
        if (process.env.SF_TRACE) log("  ... " + expr.replace(/\s+/g, " ").slice(0, 70));
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            try { const v = await evalJs(expr); if (v) return v; } catch { /* page still loading */ }
            await sleep(200);
        }
        return null;
    };
    const visit = async (path) => {
        errors.length = 0; badResponses.length = 0;
        await send("Page.navigate", { url: `${base}${path}` });
        await sleep(500);
    };
    // nothing a public page asks for may be refused (/favicon.ico: the browser's own guess beside the declared favicon.svg; the Lab has none either)
    const unexpected = () => badResponses.filter((r) => r !== "404 /favicon.ico");
    const labLinks = `[...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href')).filter(h => ${LAB_PAGE}.test(h))`;
    const labLinkVisible = `(() => { const a = document.getElementById('to-workspace'); return !!a && !a.hidden && a.offsetParent !== null; })()`;

    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");

    // --- Replays (/) --------------------------------------------------------------------------------------------------------------
    await visit("/?mode=replay");
    const list = await waitFor(`(() => { const s = document.body.dataset.replayList; return s ? { state: s, loaded: document.body.dataset.replaysLoaded,
        rows: document.querySelectorAll('#replay-list .rrow').length, note: document.getElementById('replay-list').innerText.slice(0, 120) } : null; })()`);
    check("Replays: replay list finished loading", !!list, JSON.stringify(list));
    check("Replays: the list is either empty with the public message or has openable rows",
        !!list && ((list.state === "empty" && /No replays have been published yet/.test(list.note)) || (list.state === "ok" && list.rows > 0)),
        JSON.stringify(list));
    if (list?.state === "ok") {
        // the public page opens on the list (nothing autoplays without ?replay=): choose the first replay
        await evalJs(`document.querySelector('#replay-list .rrow')?.click()`);
        const verified = await waitFor(`document.body.dataset.replayVerified`, 30000);
        check("Replays: the first replay loads and verifies in the WASM engine", verified === "ok", String(verified));
    }
    const lb = await waitFor(`(() => { const t = document.querySelector('#leaderboard-section'); if (!t) return null;
        const rows = t.querySelectorAll('tbody tr').length, empty = /No |no /.test(t.innerText); return rows || empty ? { rows } : null; })()`, 25000);
    check("Replays: leaderboard rendered", !!lb, JSON.stringify(lb));
    for (const view of ["sfv-lb-tab-agg", "sfv-lb-tab-games"]) {
        await evalJs(`document.getElementById('${view}')?.click()`);
        await sleep(600);
        const links = await evalJs(labLinks);
        check(`Replays: leaderboard (${view}) has no link into the Lab`, links.length === 0, JSON.stringify(links));
        const watchTargets = await evalJs(`[...document.querySelectorAll('#leaderboard-section .lb-watch-btn')].length`);
        log(`      ${view}: ${watchTargets} Watch button(s)`);
    }
    // a Watch button must open in the viewer, never navigate to a Lab page
    const before = await evalJs("location.pathname");
    await evalJs(`document.querySelector('#leaderboard-section .lb-watch-btn')?.click()`);
    await sleep(1200);
    check("Replays: a Watch click stays on the Replays page", (await evalJs("location.pathname")) === before);
    check("Replays: no visible Lab link", !(await evalJs(labLinkVisible)));
    check("Replays: no script errors", errors.length === 0, errors.join(" | "));
    check("Replays: no refused or failed requests", unexpected().length === 0, unexpected().join(", "));

    // --- Models -------------------------------------------------------------------------------------------------------------------
    await visit("/models.html");
    const models = await waitFor(`(() => { const n = document.querySelectorAll('#sf-model-list > *').length;
        const title = document.querySelector('.sf-model-detail-title')?.textContent; return n && title ? { n, title } : null; })()`);
    check("Models: model list and selected model render", !!models, JSON.stringify(models));
    await evalJs(`document.getElementById('sf-view-reward-objectives')?.click()`);
    const modal = await waitFor(`document.querySelectorAll('#sf-ro-modal .sf-ro-table tbody tr').length`);
    check("Models: Reward Objectives modal loads its table", modal > 0, String(modal));
    await evalJs(`document.querySelector('.sf-ro-close')?.click()`);
    await evalJs(`document.querySelector('.sf-model-tabs [data-tab="charts"]')?.click()`);
    const charts = await waitFor(`document.querySelectorAll('canvas').length`, 20000);
    check("Models: Training charts tab draws charts (Chart.js served)", charts > 0, String(charts));
    check("Models: no link into the Lab", (await evalJs(labLinks)).length === 0);
    check("Models: no visible Lab link", !(await evalJs(labLinkVisible)));
    check("Models: no script errors", errors.length === 0, errors.join(" | "));
    check("Models: no refused or failed requests", unexpected().length === 0, unexpected().join(", "));

    // --- Discoveries --------------------------------------------------------------------------------------------------------------
    await visit("/discoveries.html");
    const disc = await waitFor(`(() => { const n = document.querySelectorAll('.sf-icon-slot').length; return n ? { n } : null; })()`);
    check("Discoveries: capability icons render", !!disc, JSON.stringify(disc));
    await evalJs(`document.querySelector('.sf-icon-slot')?.click()`);
    const detail = await waitFor(`/Download \\.py/.test(document.body.innerText)`, 15000);
    check("Discoveries: a capability's detail and source load", !!detail);
    check("Discoveries: no link into the Lab", (await evalJs(labLinks)).length === 0);
    check("Discoveries: no visible Lab link", !(await evalJs(labLinkVisible)));
    check("Discoveries: no script errors", errors.length === 0, errors.join(" | "));
    check("Discoveries: no refused or failed requests", unexpected().length === 0, unexpected().join(", "));

    // --- a Lab page is not there --------------------------------------------------------------------------------------------------
    await visit("/experiments.html");
    check("Lab page /experiments.html is not served", badResponses.includes("404 /experiments.html"), badResponses.join(", "));
} catch (e) {
    log("ERROR " + (e.stack || e));
    failed++;
} finally {
    cleanup();
}
log(failed ? `\n${failed} check(s) failed` : "\nall checks passed");
clearTimeout(watchdog);
process.exit(failed ? 1 : 0);
