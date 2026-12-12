// Headless browser check of the six workspace areas via the DevTools protocol (Node 22+, no packages).
//   node tests/workspace_browser_check.mjs <browser.exe> <lab base url, e.g. http://127.0.0.1:8013> <screenshot dir> [hybrid replay file]
// Needs a running Lab server. It never queues or starts training or discovery. It saves one configuration
// (configs/experiments/browser-check-tmp.json) and imports one discovery run package (runs/_library/discovery/...) and removes both at the end.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync, existsSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const [browserPath, base, shotDir, hybridReplay] = process.argv.slice(2);
const NAV = ["Overview", "Model Library", "Skill Library", "Discovery", "Training", "Runs", "Evaluation", "Compare", "Replay"];   // the grouped sidebar (Workspace, Development, Analysis)
const port = 9345;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "ws_cdp_"))}`, "--window-size=1440,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const cleanup = [];
const kill = () => { if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); else proc.kill(); };
setTimeout(() => { console.log("TIMEOUT: the browser check did not finish in 5 minutes"); kill(); process.exit(2); }, 300000).unref();
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`); if (!ok) failed++; };
const get = async (path) => (await fetch(base + path)).json();
// The check works on any workspace that holds what it inspects; it picks those items itself instead of naming particular runs:
// a hybrid PPO run and a standard PPO run (Model Library entries), a recorded discovery run and a standard replay. Create them first, for example
// with one short standard run, one demo-mock discovery, a capability set and one short hybrid run (see GETTING_STARTED.md).
const policyOf = (e) => e.classification?.policy;
const libEntries = (await get("/api/library")).entries;
const HYBRID_RUN = libEntries.find((e) => policyOf(e) === "hybrid");
const STANDARD_RUN = libEntries.find((e) => policyOf(e) === "standard");
const replayIndex = async (name) => { try { const r = await fetch(`${base}/replays/${name}`); return r.ok ? ((await r.json()).replays || []) : []; } catch { return []; } };
const STANDARD_REPLAY = [...await replayIndex("index.json"), ...await replayIndex("index.local.json")].map((r) => r.file).find((f) => f && f !== hybridReplay);
{
    const runs = (await get("/api/discovery/runs")).runs || [];
    const missing = [!HYBRID_RUN && "a hybrid PPO run", !STANDARD_RUN && "a standard PPO run", !runs.length && "a recorded discovery run", !STANDARD_REPLAY && "a standard replay"].filter(Boolean);
    if (missing.length) { console.log(`NEEDS: ${missing.join(", ")} in this workspace; nothing was checked. tests/lab_browser_check.mjs checks any workspace, including an empty one.`); kill(); process.exit(3); }
}
try {
    let targets = null;
    for (let i = 0; i < 50 && !targets; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); } }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r));
    let id = 0; const pending = new Map(); let errors = [], badRequests = [];
    ws.addEventListener("message", (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
        if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
        if (m.method === "Network.responseReceived" && m.params.response.status >= 400 && !/index\.local\.json$/.test(m.params.response.url))
            badRequests.push(`${m.params.response.status} ${m.params.response.url.replace(base, "")}`);
        if (m.method === "Network.loadingFailed" && !m.params.canceled) badRequests.push(`failed ${m.params.errorText}`);
    });
    const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
    const js = async (expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }); return r.result?.value; };
    const waitFor = async (expression, ms = 15000) => { for (let t = 0; t < ms; t += 200) { if (await js(expression)) return true; await sleep(200); } return false; };
    const shot = async (name) => { const s = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false }); writeFileSync(join(shotDir, name), Buffer.from(s.data, "base64")); };
    const open = async (path, ready) => { errors = []; badRequests = []; await send("Page.navigate", { url: base + path }); await sleep(400); if (ready) await waitFor(ready, 20000); };
    const clean = (area) => { check(`${area}: no console errors`, errors.length === 0, errors.join(" | ").slice(0, 400)); check(`${area}: no failed requests`, badRequests.length === 0, badRequests.join(" | ").slice(0, 400)); };
    const input = (sel, value) => js(`(() => { const i = document.querySelector(${JSON.stringify(sel)}); i.value = ${JSON.stringify(value)}; i.dispatchEvent(new Event('input', { bubbles: true })); i.dispatchEvent(new Event('change', { bubbles: true })); })()`);
    const click = (sel) => js(`(() => { const b = document.querySelector(${JSON.stringify(sel)}); b.click(); b.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
    await send("Runtime.enable"); await send("Page.enable"); await send("Network.enable");
    await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
    const before = await get("/api/state");
    const queued = (st) => st.train_jobs.length + st.discovery_jobs.length + st.eval_jobs.length;

    // ---- navigation on every page -------------------------------------------------------------------------------------
    for (const [path, active] of [["/experiments.html", "Training"], ["/discovery.html", "Discovery"], ["/library.html", "Model Library"], ["/skills.html", "Skill Library"],
                                  ["/compare.html", "Compare"], ["/runs.html", "Runs"], ["/replay.html", "Replay"]]) {
        await open(path, "document.querySelector('header nav')");
        check(`Nav ${path}: the areas in order`, JSON.stringify(await js("[...document.querySelectorAll('header nav a')].map((a) => a.textContent)")) === JSON.stringify(NAV));
        check(`Nav ${path}: active area is ${active}`, (await js("document.querySelector('header nav a.active')?.textContent")) === active);
    }

    // ---- Experiments ------------------------------------------------------------------------------------------------
    await open("/experiments.html", "document.getElementById('validation').textContent.includes('Valid')");
    check("Experiments: standard PPO validates", await js("document.getElementById('validation').textContent.includes('Standard PPO')"));
    check("Experiments: the command is shown", await js("document.getElementById('command').textContent.includes('-m skillforge.train --objective')"));
    await shot("ws_experiments_standard.png");
    await click('input[name="ppo-type"][value="hybrid_single_step"]');
    check("Experiments: hybrid shows the manifest picker", await waitFor("!document.getElementById('hybrid-fields').hidden && document.getElementById('manifest').options.length > 0"));
    check("Experiments: a non-production manifest needs the opt-in", await waitFor("document.getElementById('validation').textContent.includes('not a production manifest')"));
    await click("#allow-nonprod");
    check("Experiments: hybrid PPO validates with the opt-in", await waitFor("document.getElementById('validation').textContent.includes('Hybrid PPO with')"));
    check("Experiments: the hybrid command sets the manifest and the stationary mask", await js("(() => { const c = document.getElementById('command').textContent; return c.includes('hybrid.manifest=') && c.includes('mask.mode') && c.includes('hybrid.allow_non_production=true'); })()"));
    await shot("ws_experiments_hybrid.png");
    await js("document.getElementById('save-box').open = true");
    await input("#save-name", "browser-check-tmp");
    await input("#save-desc", "browser check (removed afterwards)");
    const savedTmp = join(ROOT, "configs", "experiments", "browser-check-tmp.json");
    if (!existsSync(savedTmp)) cleanup.push(savedTmp);                                  // never remove a configuration that was there before
    await click("#save-config");
    check("Experiments: configuration saved", await waitFor("[...document.getElementById('saved').options].some((o) => o.value === 'browser-check-tmp')"));
    await open("/experiments.html?config=browser-check-tmp", "document.getElementById('run-kind').textContent.includes('saved configuration')");
    check("Experiments: loading a saved configuration restores hybrid PPO", await waitFor("document.querySelector('input[name=\"ppo-type\"][value=\"hybrid_single_step\"]').checked && document.getElementById('allow-nonprod').checked"));
    check("Experiments: the loaded configuration validates", await waitFor("document.getElementById('validation').textContent.includes('Hybrid PPO with')"));
    await shot("ws_experiments_saved.png");
    clean("Experiments");

    // ---- Discovery --------------------------------------------------------------------------------------------------
    await open("/discovery.html", "document.querySelectorAll('input[name=\"mode\"]').length === 6 && document.getElementById('preset').options.length > 0");
    check("Discovery: autonomous shows no mode-specific inputs", await js("[...document.querySelectorAll('.mode-block')].every((b) => b.hidden)"));
    check("Discovery: a local model is offered", await js("document.getElementById('model').options.length > 0 && document.getElementById('model').value !== ''"),
        await js("document.getElementById('llm-status').textContent"));
    check("Discovery: autonomous run validates", await waitFor("document.getElementById('validation').textContent.includes('Valid')"), await js("document.getElementById('validation').textContent"));
    await shot("ws_discovery_autonomous.png");
    for (const [mode, block] of [["failure", "failure"], ["knowledge", "knowledge"], ["human", "human"]]) {
        await click(`input[name="mode"][value="${mode}"]`);
        check(`Discovery: ${mode} shows only its own inputs`, await waitFor(`[...document.querySelectorAll('.mode-block')].every((b) => b.hidden === !b.dataset.mode.split(' ').includes('${block}'))`));   // a block may serve several approaches
    }
    await input("#objective-file", "configs/objectives/avoid_ghost_flee.json");
    check("Discovery: human-directed objective from the catalogue validates", await waitFor("document.getElementById('validation').textContent.includes('Valid') && document.getElementById('command').textContent.includes('--objective-file configs/objectives/avoid_ghost_flee.json')"));
    await click('input[name="cap-type"][value="predictive"]');
    check("Discovery: predictive switches to the predictive configuration", await waitFor("document.getElementById('preset').value === 'configs/discovery_predictive.toml' && document.getElementById('knowledge').value === 'KP'"));
    check("Discovery: predictive run validates and starts from --config configs/discovery_predictive.toml", await waitFor("document.getElementById('validation').textContent.includes('predictive') && document.getElementById('command').textContent.includes('--config configs/discovery_predictive.toml')"),
        await js("document.getElementById('validation').textContent"));
    check("Discovery: predictive library is the preset's own", await js("document.getElementById('library').value === 'runs/predictive_llm_library'"));
    await shot("ws_discovery_predictive.png");
    check("Discovery: the library tools are not on this page (Skill Library › a library's Management)", await js("!document.getElementById('mf-command') && !document.getElementById('rf-command')"));
    check("Discovery: recorded runs listed", await waitFor("document.querySelectorAll('#runs tbody tr td.mono').length > 0"));
    await js("document.querySelector('#runs tbody tr').click()");
    check("Discovery: run detail shows stage, rejections and export", await waitFor("!document.getElementById('run-detail').hidden && document.getElementById('run-detail').textContent.includes('Export run')"));
    await shot("ws_discovery_run.png");
    // export one run and import it back (the import goes to runs/_library/discovery and is removed below)
    const firstRun = (await get("/api/discovery/runs")).runs[0].dir;
    const pkg = await (await fetch(`${base}/api/skills/run-export?run=${encodeURIComponent(firstRun)}`)).arrayBuffer();
    check("Sharing: discovery run exported", pkg.byteLength > 1000, `${pkg.byteLength} bytes`);
    const importDir = join(ROOT, "runs", "_library", "discovery");
    const importedBefore = new Set(existsSync(importDir) ? readdirSync(importDir) : []);      // only a folder this import created is ever removed
    const imp = await (await fetch(`${base}/api/skills/run-import`, { method: "POST", headers: { "Content-Type": "application/zip" }, body: pkg })).json();
    check("Sharing: discovery run imported", !!imp.run && imp.status === "imported_unverified", JSON.stringify(imp).slice(0, 200));
    const created = imp.run ? join(ROOT, ...imp.run.split("/")) : null;
    if (created && !importedBefore.has(imp.run.split("/").pop()) && existsSync(created)) cleanup.push(created);
    await open("/discovery.html", "document.querySelectorAll('#runs tbody tr td.mono').length > 0");
    check("Sharing: the imported run is listed and marked imported", imp.run && await waitFor(`(async () => { const d = await api('discovery/run?dir=${encodeURIComponent(imp.run)}'); return d.imported === true; })()`));
    clean("Discovery");

    // ---- Skill Library › a library's Management and the human-reference view: the discovery CLI's library tools -------
    await open("/skills.html?tab=libraries", "document.querySelectorAll('#lib-grid .lib-item').length > 0");
    await js("document.querySelector('#lib-grid .lib-item').click()");
    await waitFor("document.querySelectorAll('#sk-m-tabs button').length === 4");
    await js("document.querySelector('#sk-m-tabs [data-tab=management]').click(); document.querySelector('[data-mgmt=manifest]').click()");
    check("Skill Library: manifest snapshot plan is the discovery CLI", await waitFor("document.getElementById('mg-manifest-cmd') && document.getElementById('mg-manifest-cmd').textContent.includes('skillforge.discovery library snapshot')"));
    await open("/skills.html?view=references", "!!document.getElementById('rf-command')");
    check("Skill Library: human-reference library plan", await waitFor("document.getElementById('rf-command').textContent.includes('predictive-references')"));
    clean("Skill Library (library tools)");

    // ---- Library ----------------------------------------------------------------------------------------------------
    await open("/library.html", "document.querySelectorAll('.lib-item').length > 0");
    check("Library: experiments listed (local, imported, bundled)", (await js("document.querySelectorAll('.lib-item').length")) >= libEntries.filter((e) => e.environment === "pacman").length && libEntries.length >= 2);
    await shot("ws_library.png");
    clean("Library (experiments)");
    await open("/skills.html", "document.querySelectorAll('#list .lib-item').length > 0 || document.querySelector('#list .empty')");
    check("Library: skills listed with a capability type filter", await js("document.getElementById('f-capability_kind').options.length > 1"));
    await shot("ws_library_skills.png");
    clean("Library (skills)");

    // ---- Compare ----------------------------------------------------------------------------------------------------
    const compareId = (e) => (e.source === "local" ? e.name : e.id);          // compare.js keys local runs by folder name, others by library id
    await open(`/compare.html?runs=${encodeURIComponent(compareId(HYBRID_RUN))},${encodeURIComponent(compareId(STANDARD_RUN))}`, "document.querySelectorAll('#cost-table tbody tr').length === 2");
    const cost = await js("document.getElementById('cost-table').textContent");
    check("Compare: standard and hybrid PPO side by side", /hybrid/i.test(cost) && /standard/i.test(cost), cost.slice(0, 200));
    check("Compare: training duration and throughput", await js("[...document.querySelectorAll('#cost-table tbody tr')].every((r) => /\\d/.test(r.children[2].textContent) && /\\d/.test(r.children[3].textContent))"));
    check("Compare: per-capability usage and availability", await js("document.querySelectorAll('#skill-table tbody tr').length >= 1"));
    check("Compare: standard PPO shows no capability values instead of zeros", await js("[...document.querySelectorAll('#cost-table tbody tr')].find((r) => /standard/i.test(r.children[1].textContent)).children[6].textContent === '—'"));
    await js("document.getElementById('cost-panel').scrollIntoView()");
    await shot("ws_compare.png");
    clean("Compare");

    // ---- Runs: the job monitor (formerly on the Live page) ---------------------------------------------------------
    await open("/runs.html", "document.getElementById('jobs-table').textContent.length > 0");
    check("Runs: job monitor with queue controls", await js("!!document.getElementById('q-train') && !!document.getElementById('q-discovery') && document.getElementById('jobs-table').textContent.length > 0"));
    await shot("ws_runs_jobs.png");
    clean("Runs (jobs)");

    // ---- Replay -----------------------------------------------------------------------------------------------------
    await open(`/?mode=replay&replay=${encodeURIComponent(STANDARD_REPLAY)}`, "document.body.dataset.replayVerified");
    check("Replay: recorded replay verifies in WASM", (await js("document.body.dataset.replayVerified")) === "ok");
    const recordedDeaths = (await (await fetch(`${base}/replays/${encodeURIComponent(STANDARD_REPLAY)}`)).json()).outcome?.deaths;
    // the Activity panel (pacman_gym/web/activity.mjs) lists the entries the playback has reached: go to the end, then to Key moments
    await js("(() => { const t = document.getElementById('timeline'); t.value = t.max; t.dispatchEvent(new Event('input')); })()");
    await sleep(300);
    const nMoves = await js("document.querySelectorAll('#act-rows .arow').length");
    await js("document.getElementById('act-mode-moments').click()");
    await sleep(300);
    const nMoments = await js("document.querySelectorAll('#act-rows .arow').length");
    const lives = await js("[...document.querySelectorAll('#act-rows .arow')].filter((r) => r.textContent.includes('Life lost')).length");
    check("Replay: activity log derived from the recording", nMoves > 0 && lives === recordedDeaths, `${nMoves} move rows, ${lives} lives lost, ${recordedDeaths} recorded`);
    check("Replay: key moments show fewer entries than moves", nMoments > 0 && nMoments < nMoves, `${nMoves} -> ${nMoments}`);
    const step = await js("(() => { const d = document.querySelector('#act-rows .arow'); d.click(); return Number(d.dataset.k); })()");
    await sleep(300);
    check("Replay: clicking an entry moves the timeline there", Number(await js("document.getElementById('timeline').value")) === step, `step ${step}`);
    check("Replay: no hybrid lines for a standard replay", (await js("document.getElementById('replay-skill').textContent")) === "");
    await shot("ws_replay_standard.png");
    clean("Replay (standard)");
    if (hybridReplay) {
        await open(`/?mode=replay&replay=${encodeURIComponent(hybridReplay)}`, "document.body.dataset.replayVerified");
        check("Replay: hybrid replay verifies in WASM", (await js("document.body.dataset.replayVerified")) === "ok");
        await js("(() => { const t = document.getElementById('timeline'); t.value = 40; t.dispatchEvent(new Event('input')); })()");
        await sleep(300);
        check("Replay: hybrid replay shows the policy's choice and skill availability", await js("document.getElementById('replay-action').textContent.includes('policy chose') && document.getElementById('replay-skill').textContent.includes('skills available')"));
        check("Replay: probability bars include the skill", await js("document.querySelectorAll('#probs .bar').length === 6"));
        check("Replay: hybrid activity log offers the Skills view", await js("document.body.dataset.activity === 'hybrid' && !document.getElementById('act-mode-skills').disabled"));
        await shot("ws_replay_hybrid.png");
        clean("Replay (hybrid)");
    }
    check("Nothing was queued or started", queued(await get("/api/state")) === queued(before));
    ws.close();
} catch (e) {
    console.log("ERROR", e.stack || e);
    failed++;
} finally {
    for (const p of cleanup) if (existsSync(p)) { rmSync(p, { recursive: true, force: true }); console.log(`removed ${p}`); }
    kill();
}
console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
