// Headless browser regression check for bundled reference_runs/ across all Lab pages and the Public Leaderboard
// (Node 22+, zero npm packages, Chrome/Edge DevTools Protocol):
//   node tests/reference_runs_browser_check.mjs <browser.exe> <lab url, e.g. http://127.0.0.1:8039>
// Read-only: queues and trains nothing.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base] = process.argv.slice(2);
if (!browserPath || !base) {
    console.error("Usage: node tests/reference_runs_browser_check.mjs <browser.exe> <lab_url>");
    process.exit(2);
}

const port = 9359;
const userDir = mkdtempSync(join(tmpdir(), "ref_cdp_"));
const proc = spawn(browserPath, [
    "--headless=new", "--disable-gpu", "--no-first-run",
    `--remote-debugging-port=${port}`, `--user-data-dir=${userDir}`,
    "--window-size=1440,1000", "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let passed = 0, failed = 0;
const check = (name, ok, detail = "") => {
    console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`);
    if (ok) passed++; else failed++;
};
const cleanup = () => {
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" });
    else proc.kill();
    try { rmSync(userDir, { recursive: true, force: true }); } catch { /* ignore */ }
};
setTimeout(() => { console.log("TIMEOUT"); cleanup(); process.exit(2); }, 180000).unref();

const EXPECTED = [
    "std_profile_combined_s1",
    "strict_pipeline_reference_s1",
    "strict_v2_a2_joint_auxprim_15k_50k_s1",
    "strict_v2_a2_joint_auxprim_15k_plus100k_s1",
];

try {
    let targets = null;
    for (let i = 0; i < 50 && !targets; i++) {
        try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); }
        catch { await sleep(150); }
    }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    let seq = 0;
    const pending = new Map();
    const pageErrors = [];
    ws.onmessage = (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) {
            const { res, rej } = pending.get(m.id);
            pending.delete(m.id);
            if (m.error) rej(new Error(m.error.message)); else res(m.result);
        }
        if (m.method === "Runtime.exceptionThrown") {
            pageErrors.push(m.params?.exceptionDetails?.text || "runtime exception");
        }
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
        const id = ++seq;
        pending.set(id, { res, rej });
        ws.send(JSON.stringify({ id, method, params }));
    });
    const evalJs = async (expression) => {
        const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
        if (r.exceptionDetails) throw new Error(r.exceptionDetails.text);
        return r.result?.value;
    };
    const goto = async (path) => {
        pageErrors.length = 0;
        await send("Page.navigate", { url: `${base}${path}` });
        await sleep(300);
    };
    const waitFor = async (expr, ms = 12000) => {
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            try { const v = await evalJs(expr); if (v) return v; } catch { /* retry */ }
            await sleep(150);
        }
        return null;
    };

    await send("Page.enable");
    await send("Runtime.enable");

    // 1. Model Library
    await goto("/library.html");
    const libNames = await waitFor(`(() => {
        const rows = [...document.querySelectorAll('#list tbody tr, .lib-row, [data-id]')];
        const text = document.body.innerText;
        return ${JSON.stringify(EXPECTED)}.every(n => text.includes(n)) ? true : null;
    })()`);
    check("Model Library lists all 4 reference runs", !!libNames);
    const hasRefTab = await evalJs(`document.body.innerText.includes("Reference runs")`);
    check("Model Library shows Reference runs tab", hasRefTab);
    check("Model Library zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 2. Training page: load reference model settings
    await goto("/experiments.html?load=reference%3Astd_profile_combined_s1");
    const trainLoaded = await waitFor(`(() => {
        const name = document.querySelector('#name')?.value || '';
        const txt = document.body.innerText;
        return name.includes('_retrain') && txt.includes('Valid:') ? name : null;
    })()`);
    check("Training page loads reference model settings cleanly", !!trainLoaded, trainLoaded || "not loaded");
    check("Training page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 3. Runs page (Training stats + Games tab read-only notice)
    await goto("/runs.html?run=strict_v2_a2_joint_auxprim_15k_50k_s1");
    const runsInfo = await waitFor(`(() => {
        const rows = [...document.querySelectorAll('#run-list .run-row')].map(b => b.dataset.run);
        if (rows.length < 4) return null;
        return { rows, unique: new Set(rows).size, tags: document.querySelectorAll('#run-list .tag').length };
    })()`);
    check("Runs page discovers all reference runs without duplicates",
        !!runsInfo && runsInfo.rows.length === runsInfo.unique && EXPECTED.every((n) => runsInfo.rows.includes(n)),
        runsInfo ? `${runsInfo.rows.length} rows (${runsInfo.unique} unique), ${runsInfo.tags} reference tags` : "timeout");
    await goto("/runs.html?run=strict_v2_a2_joint_auxprim_15k_50k_s1&tab=room");
    const roMsg = await waitFor(`document.body.innerText.includes("Bundled reference run (read-only)") ? true : null`);
    check("Runs Games tab shows read-only notice for reference run", !!roMsg);
    check("Runs page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 4. Compare page
    await goto("/compare.html?runs=reference%3Astrict_v2_a2_joint_auxprim_15k_plus100k_s1,reference%3Astrict_v2_a2_joint_auxprim_15k_50k_s1");
    const cmpOk = await waitFor(`(() => {
        const opts = [...document.querySelectorAll('#source-filter option')].map(o => o.value);
        const vis = document.querySelector('#final-panel')?.style.display !== 'none';
        return opts.includes('reference') && vis ? true : null;
    })()`);
    check("Compare page filters and compares reference runs", !!cmpOk);
    check("Compare page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 5. Evaluation page
    await goto("/evaluation.html");
    const evalOpts = await waitFor(`(() => {
        const eRuns = [...document.querySelectorAll('#e-run option')].map(o => o.value);
        const hRuns = [...document.querySelectorAll('#h-run option')].map(o => o.value);
        return eRuns.includes('std_profile_combined_s1') && hRuns.includes('strict_pipeline_reference_s1')
            ? { eRuns, hRuns } : null;
    })()`);
    check("Evaluation page lists Standard PPO and Hybrid PPO reference runs",
        !!evalOpts && evalOpts.eRuns.includes("std_profile_combined_s1") && evalOpts.hRuns.length >= 3,
        evalOpts ? `std=${evalOpts.eRuns.length}, hyb=${evalOpts.hRuns.length}` : "timeout");
    check("Evaluation page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 6. Replay page (viewer + WASM verification + Record replay dropdown)
    await goto("/replay.html");
    const replayOk = await waitFor(`(() => {
        const opts = [...document.querySelectorAll('#replay-select option')].map(o => ({ v: o.value, t: o.textContent }));
        const ver = document.querySelector('#replay-verify')?.textContent || '';
        const rpRuns = [...document.querySelectorAll('#rp-run option')].map(o => o.value);
        return opts.length >= 2 && /verified/i.test(ver) && rpRuns.includes('std_profile_combined_s1')
            ? { count: opts.length, ver, rpRuns: rpRuns.length } : null;
    })()`, 15000);
    check("Replay page lists and WASM-verifies bundled reference replays",
        !!replayOk, replayOk ? `${replayOk.count} replays, verify="${replayOk.ver}", record_runs=${replayOk.rpRuns}` : "timeout");
    check("Replay page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 7. Public Leaderboard
    await goto("/?mode=replay#leaderboard-section");
    const lbOk = await waitFor(`(() => {
        const tbl = document.querySelector('#sfv-lb-table');
        if (!tbl) return null;
        const txt = tbl.innerText;
        const rows = [...tbl.querySelectorAll('tbody tr')];
        return rows.length >= 3 && txt.includes('strict_v2_a2_joint_auxprim_15k_plus100k_s1')
            ? { rows: rows.length } : null;
    })()`, 25000);
    check("Public Leaderboard displays reference runs", !!lbOk, lbOk ? `${lbOk.rows} rows` : "timeout");
    check("Public Leaderboard zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    ws.close();
} finally {
    cleanup();
}

console.log(`\nSummary: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
