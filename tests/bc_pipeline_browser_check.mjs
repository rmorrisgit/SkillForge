// Headless browser regression check for the BC -> PPO Training page integration (Node 22+, zero npm packages):
//   node tests/bc_pipeline_browser_check.mjs <browser.exe> <lab url>
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base] = process.argv.slice(2);
if (!browserPath || !base) {
    console.error("Usage: node tests/bc_pipeline_browser_check.mjs <browser.exe> <lab_url>");
    process.exit(2);
}

const port = 9361;
const userDir = mkdtempSync(join(tmpdir(), "bc_cdp_"));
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
setTimeout(() => { console.log("TIMEOUT"); cleanup(); process.exit(2); }, 120000).unref();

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
        await sleep(350);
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

    // 1. Training page: three init options, BC disabled for Standard PPO
    await goto("/experiments.html");
    const initState = await waitFor(`(() => {
        const radios = [...document.querySelectorAll('input[name="init-mode"]')].map(r => r.value);
        const bc = document.querySelector('#init-bc-radio');
        return radios.length === 3 && bc ? { radios, bcDisabled: bc.disabled } : null;
    })()`);
    check("Training page shows all 3 initialization options and disables BC for Standard PPO",
        !!initState && initState.radios.join(",") === "scratch,existing,bc" && initState.bcDisabled === true,
        JSON.stringify(initState));

    // 2. Switch to Single-step Hybrid PPO -> BC enabled; click Load strict v2 preset
    await evalJs(`(() => {
        document.querySelector('input[name="ppo-type"][value="hybrid_single_step"]').click();
        document.querySelector('#init-bc-radio').click();
        document.querySelector('#bc-load-preset').click();
    })()`);
    const presetOk = await waitFor(`(() => {
        const cmd = document.querySelector('#command span')?.textContent || '';
        const val = document.querySelector('#validation')?.innerText || '';
        const pairs = document.querySelector('#bc-demo-pairs')?.value;
        const epochs = document.querySelector('#bc-epochs')?.value;
        return cmd.includes('skillforge.hybrid_pipeline') && val.includes('Valid: BC → PPO pipeline ready')
            ? { pairs, epochs, advHidden: document.querySelector('#bc-advanced')?.open === false } : null;
    })()`);
    check("Load strict v2 preset validates BC -> PPO pipeline cleanly", !!presetOk && presetOk.pairs === "15000" && presetOk.epochs === "12",
        JSON.stringify(presetOk));
    check("Training page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 3. Reload reference:strict_pipeline_reference_s1 into Training page
    await goto("/experiments.html?load=reference%3Astrict_pipeline_reference_s1");
    const reloaded = await waitFor(`(() => {
        const mode = document.querySelector('input[name="init-mode"]:checked')?.value;
        const pairs = document.querySelector('#bc-demo-pairs')?.value;
        const val = document.querySelector('#validation')?.innerText || '';
        return mode === 'bc' && pairs === '15000' && val.includes('Valid: BC → PPO pipeline ready') ? { mode, pairs } : null;
    })()`);
    check("Reloading strict_pipeline_reference_s1 restores BC -> PPO mode and settings", !!reloaded, JSON.stringify(reloaded));
    check("Reload zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 4. Model Library displays BC pipeline metrics for strict_pipeline_reference_s1
    await goto("/library.html?id=reference%3Astrict_pipeline_reference_s1");
    const libPipe = await waitFor(`(() => {
        const t = document.body.textContent || '';
        return t.includes('Behaviour cloning → PPO pipeline') && t.includes('15,000 pairs') && t.includes('epoch 6') ? true : null;
    })()`);
    check("Model Library displays pipeline demos, BC epoch and validation metrics", !!libPipe);
    check("Model Library zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 5. Runs page displays BC pipeline metrics for strict_pipeline_reference_s1
    await goto("/runs.html?run=strict_pipeline_reference_s1");
    const runsPipe = await waitFor(`(() => {
        const t = document.body.innerText;
        return t.includes('Demonstrations: 15,000 pairs') && t.includes('BC selected epoch: 6') ? true : null;
    })()`);
    check("Runs page displays pipeline demonstrations and BC metrics", !!runsPipe);
    check("Runs page zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    ws.close();
} finally {
    cleanup();
}

console.log(`\nSummary: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
