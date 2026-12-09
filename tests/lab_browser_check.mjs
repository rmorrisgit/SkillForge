// Headless browser check of the Lab pages via the DevTools protocol (Node 22+, no packages).
//   node tests/lab_browser_check.mjs <browser.exe> <lab base url, e.g. http://127.0.0.1:8012> <screenshot dir>
// Needs a running Lab server (python -m lab.server --port 8012). It never queues or starts training. The import step
// stores one imported experiment under runs/_library/imported/ and prints its folder so it can be deleted.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base, shotDir] = process.argv.slice(2);
const port = 9344;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "lab_cdp_"))}`, "--window-size=1400,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
setTimeout(() => { console.log("TIMEOUT: the browser check did not finish in 4 minutes"); if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); process.exit(2); }, 240000).unref();
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`); if (!ok) failed++; };
try {
    let targets = null;
    for (let i = 0; i < 50 && !targets; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); } }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r));
    let id = 0; const pending = new Map(); let errors = [];
    ws.addEventListener("message", (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
        if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    });
    const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
    const js = async (expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }); return r.result.value; };
    const waitFor = async (expression, ms = 10000) => { for (let t = 0; t < ms; t += 200) { if (await js(expression)) return true; await sleep(200); } return false; };
    const shot = async (name) => { const s = await send("Page.captureScreenshot", { format: "png" }); writeFileSync(join(shotDir, name), Buffer.from(s.data, "base64")); };
    const open = async (path, ready) => { errors = []; await send("Page.navigate", { url: base + path }); await sleep(300); if (ready) await waitFor(ready, 15000); };
    await send("Runtime.enable"); await send("Page.enable"); await send("DOM.enable");
    await send("Emulation.setDeviceMetricsOverride", { width: 1400, height: 1000, deviceScaleFactor: 1, mobile: false });
    const jobsBefore = (await (await fetch(base + "/api/state")).json()).train_jobs.length;

    // ---- Lab page ------------------------------------------------------------------------------------------------
    await open("/", "document.querySelectorAll('.ex-row').length > 0");
    check("Lab: five example rows", (await js("document.querySelectorAll('.ex-row').length")) === 5);
    check("Lab: examples panel is directly above the Queue panel", await js(`(() => { const e = document.getElementById('examples'); const q = [...document.querySelectorAll('section.panel')].find((s) => s.querySelector('h2')?.textContent.startsWith('Queue')); return e.nextElementSibling === q; })()`));
    const h = await js("document.getElementById('examples').getBoundingClientRect().height");
    check("Lab: examples panel is compact", h < 480, `${Math.round(h)} px`);
    check("Lab: Queue heading is visible without scrolling", await js(`(() => { const q = [...document.querySelectorAll('section.panel h2')].find((x) => x.textContent.startsWith('Queue')); return q.getBoundingClientRect().top < innerHeight; })()`));
    check("Lab: each row has Load settings, Watch replay, View details", await js(`[...document.querySelectorAll('.ex-row')].every((r) => ['Load settings','Watch replay','View details'].every((t) => [...r.querySelectorAll('button,a')].some((x) => x.textContent === t)))`));
    check("Lab: Browse Library link", await js("!!document.querySelector('#examples a[href=\"/library.html\"]')"));
    check("Lab: example names", JSON.stringify(await js("[...document.querySelectorAll('.ex-title b')].map((b) => b.textContent)")) ===
        JSON.stringify(["Score — seed 1, final model", "Speedrun — seed 3, 600K checkpoint", "Balanced — seed 1, 1M checkpoint", "Speedrun — seed 2, final model", "Speedrun — seed 1, entropy coefficient 0.01, final model"]));
    await shot("lab_examples.png");
    await js("document.getElementById('examples-toggle').click()");
    check("Lab: panel collapses", await js("document.getElementById('examples-body').hidden === true"));
    await js("document.getElementById('examples-toggle').click()");
    check("Lab: panel expands again", await js("document.getElementById('examples-body').hidden === false"));
    check("Lab: nav order", JSON.stringify(await js("[...document.querySelectorAll('header nav a')].map((a) => a.textContent)")) === JSON.stringify(["Lab", "Compare", "Live", "Library", "Replay viewer"]));

    // automatic replay after training: the option and the queue entry's Watch replay link (rendered from a made-up finished job)
    check("Lab: 'Automatically save replay after training' is ticked by default", await js("document.getElementById('auto-replay')?.checked === true && document.getElementById('auto-replay').parentElement.textContent.includes('Automatically save replay after training')"));
    const fakeJob = (replay) => `{id: 9001, kind: "train", name: "demo_run", command: "x", info: {objective: "score", timesteps: 1000, seed: 1}, status: "done", exit_code: 0, error: null, created: 1, started: 1, finished: 2, replay: ${replay}}`;
    const href = await js(`(() => { renderQueue([${fakeJob('{status: "done", file: "demo_run_final_sto_fixed_3.json", error: null}')}], false); const a = [...document.querySelectorAll('#queue a')].find((x) => x.textContent === "Watch replay"); return a ? a.getAttribute("href") : null; })()`);
    check("Lab: a finished run shows a Watch replay link to the viewer", href === "/viewer/?mode=replay&replay=demo_run_final_sto_fixed_3.json", String(href));
    await shot("lab_queue_replay_done.png");
    const failedText = await js(`(() => { renderQueue([${fakeJob('{status: "failed", file: null, error: "recording exited with code 1"}')}], false); return { link: !![...document.querySelectorAll('#queue a')].find((x) => x.textContent === "Watch replay"), status: document.querySelector('#queue .badge').textContent, text: document.getElementById('queue').textContent }; })()`);
    check("Lab: a failed recording leaves the run 'done' and says why", failedText.status === "done" && !failedText.link && failedText.text.includes("Training finished successfully") && failedText.text.includes("recording exited with code 1"));
    await shot("lab_queue_replay_failed.png");
    const recording = await js(`(() => { renderQueue([${fakeJob('{status: "running", file: null, error: null}')}], false); return document.getElementById('queue').textContent; })()`);
    check("Lab: a recording in progress is shown", recording.includes("Recording a replay of the final model"));
    await js("refreshState()");

    // load settings from the first example
    await js("document.querySelector('.ex-row button.primary').click()");
    check("Lab: loading settings fills the form", await waitFor("document.getElementById('name').value.endsWith('_retrain') && document.getElementById('loaded').hidden === false"));
    check("Lab: objective/timesteps/seed", await js("document.getElementById('objective').value === 'score' && document.getElementById('timesteps').value === '1000000' && document.getElementById('seed').value === '1'"));
    check("Lab: masking and normalization in advanced settings", await js("document.getElementById('adv-mask.mode').value === '\"stationary\"' && document.getElementById('adv-normalize.reward').value === 'true' && document.getElementById('adv-ppo.gae_lambda').value === '0.95'"));
    check("Lab: command and validation updated", await waitFor("document.getElementById('command').textContent.includes('--name score_1M_maskstationary_seed1_retrain') && document.getElementById('validation').textContent.includes('Valid')"));
    check("Lab: banner reports a reproduction", await waitFor("document.getElementById('loaded').textContent.includes('reproduce it')"));
    check("Lab: nothing queued by loading", (await (await fetch(base + "/api/state")).json()).train_jobs.length === jobsBefore);
    await shot("lab_loaded.png");
    // edit after loading: the banner must notice the changed hash
    await js("(() => { const i = document.getElementById('adv-ppo.ent_coef'); i.value = '0.02'; i.dispatchEvent(new Event('input', { bubbles: true })); })()");
    check("Lab: editing a setting updates the hash notice", await waitFor("document.getElementById('loaded').textContent.includes('different experiment')"));
    // seed 3 checkpoint budget
    await js("(() => { const s = document.querySelectorAll('.ex-row')[1].querySelector('select.ex-budget'); s.value = 'checkpoint'; s.dispatchEvent(new Event('change')); document.querySelectorAll('.ex-row')[1].querySelector('button.primary').click(); })()");
    check("Lab: checkpoint budget loads 600000 and is flagged as a different experiment", await waitFor("document.getElementById('timesteps').value === '600000' && document.getElementById('loaded').textContent.includes('different experiment')"));
    check("Lab: errors", errors.length === 0, errors.join(" | "));

    // ---- Library -------------------------------------------------------------------------------------------------
    await open("/library.html", "document.querySelectorAll('.lib-item').length > 0");
    check("Library: bundled examples listed", (await js("document.querySelectorAll('.lib-item').length")) >= 5);
    check("Library: nav order and active tab", JSON.stringify(await js("[...document.querySelectorAll('header nav a')].map((a) => a.textContent)")) === JSON.stringify(["Lab", "Compare", "Live", "Library", "Replay viewer"]) && await js("document.querySelector('header nav a.active').textContent === 'Library'"));
    await js("[...document.querySelectorAll('#tabs button')].find((b) => b.textContent.startsWith('Bundled')).click()");
    check("Library: bundled tab shows exactly five", (await js("document.querySelectorAll('.lib-item').length")) === 5);
    await js("(() => { const s = document.getElementById('f-objective'); s.value = 'speedrun'; s.dispatchEvent(new Event('input')); })()");
    check("Library: objective filter", (await js("document.querySelectorAll('.lib-item').length")) === 3);
    await js("(() => { const s = document.getElementById('f-seed'); s.value = '3'; s.dispatchEvent(new Event('input')); })()");
    check("Library: seed filter", (await js("document.querySelectorAll('.lib-item').length")) === 1);
    await js("document.getElementById('clear-filters').click()");
    await open("/library.html?id=bundled:speedrun_1M_maskstationary_seed3&replay=speedrun_seed3_600000_det_noop30_ep2.json", "document.querySelector('#detail .detail-section')");
    const text = await js("document.getElementById('detail').textContent");
    for (const t of ["Configuration", "Verification", "Training and evaluation", "Replays (single episodes)", "Provenance", "Original configuration available", "7d0bf23cd2c43538", "fdc4ee563c7026d5",
        "replay-only", "single episodes", "not typical", "Train a new model for 600K steps", "Download configuration", "Export experiment", "replay-only bundled example", "not available"]) {
        check(`Library detail contains "${t}"`, text.includes(t));
    }
    check("Library: no stray 'null' text from absent sections", !(await js("document.getElementById('detail').textContent.includes('null')")));
    check("Library: bundled detail has learning curves and a checkpoint table", await js("document.querySelectorAll('#eval-charts .chart svg path').length >= 2 && document.getElementById('detail').textContent.includes('Checkpoint performance')"));
    check("Library: replay aggregate is labelled as not this episode", await js("document.getElementById('detail').textContent.includes('not this episode')"));
    check("Library: model actions disabled with a reason", await js("[...document.querySelectorAll('#detail .action-grid .dim')].length >= 2"));
    await shot("library_detail.png");
    check("Library: errors", errors.length === 0, errors.join(" | "));

    // ---- Import --------------------------------------------------------------------------------------------------
    const zip = Buffer.from(await (await fetch(base + "/api/library/export?id=bundled:balanced_1M_maskstationary_seed1")).arrayBuffer());
    const zipPath = join(mkdtempSync(join(tmpdir(), "lab_zip_")), "balanced.skillforge.zip");
    writeFileSync(zipPath, zip);
    const doc = await send("DOM.getDocument", { depth: -1 });
    const node = await send("DOM.querySelector", { nodeId: doc.root.nodeId, selector: "#import-file" });
    await send("DOM.setFileInputFiles", { files: [zipPath], nodeId: node.nodeId });
    check("Library: import succeeds and selects the new experiment", await waitFor("document.getElementById('import-msg').textContent.includes('Imported as imported:')", 15000));
    check("Library: imported entry is shown with the exporter's provenance", await waitFor("document.getElementById('detail').textContent.includes('Complete exported configuration') || document.getElementById('detail').textContent.includes('Imported from another SkillForge user')"));
    console.log("imported folder: " + (await js("document.getElementById('import-msg').textContent")));
    const bad = Buffer.from("not a zip");
    const res = await fetch(base + "/api/library/import", { method: "POST", body: bad });
    check("Import of garbage is rejected with an error", res.status === 400);

    // an imported experiment whose replay carries the embedded experiment record (optional: needs such a package imported first)
    const withMeta = (await (await fetch(base + "/api/library")).json()).entries.find((e) => e.source === "imported" && e.replays.some((r) => r.experiment));
    if (withMeta) {
        await open(`/library.html?id=${withMeta.id}`, "document.querySelector('#detail .detail-section')");
        const t = await js("document.getElementById('detail').textContent");
        check("Library: replay shows trained vs requested steps", t.includes("trained 1,001,472 steps of 1,000,000 requested"));
        check("Library: aggregate evaluation is labelled as not the replay's episode", t.includes("not this episode"));
        check("Library: artifacts and references listed", t.includes("Artifacts and references") && t.includes("eval_history.csv") && t.includes("model.zip") && t.includes("included in exports"));
        check("Library: valid embedded metadata shows no problems", !(await js("document.getElementById('detail').textContent.includes('embedded metadata problems')")));
        check("Library: errors (replay metadata)", errors.length === 0, errors.join(" | "));
    } else console.log("SKIP  no imported experiment with an embedded replay record");

    // ---- Compare -------------------------------------------------------------------------------------------------
    await open("/compare.html?runs=bundled:speedrun_1M_maskstationary_seed2,bundled:speedrun_1M_maskstationary_ent001_seed1", "document.querySelectorAll('#diff-table tbody tr').length > 0");
    const diff = await js("document.getElementById('diff-table').textContent");
    check("Compare: bundled entries diff shows ppo.ent_coef", diff.includes("ppo.ent_coef"));
    check("Compare: individual replays panel is visible and labelled", await js("document.getElementById('replay-panel').style.display !== 'none' && document.getElementById('replay-panel').textContent.includes('not the model')"));
    check("Compare: bundled examples show their original evaluation curves (no weights needed)", await js("document.querySelectorAll('#charts .chart svg path').length >= 2 && !document.getElementById('charts').textContent.includes('no evaluation')"));
    check("Compare: final results table lists both bundled examples", (await js("document.querySelectorAll('#final-table tbody tr').length")) === 2);
    check("Compare: bundled examples are not called replay-only", await js("!document.getElementById('warnings').textContent.includes('Replay-only')"));
    await shot("compare_bundled.png");
    check("Compare: nav order", JSON.stringify(await js("[...document.querySelectorAll('header nav a')].map((a) => a.textContent)")) === JSON.stringify(["Lab", "Compare", "Live", "Library", "Replay viewer"]));
    check("Compare: errors", errors.length === 0, errors.join(" | "));
    // local runs still work, and different evaluation protocols are not combined
    const runs = (await (await fetch(base + "/api/library")).json()).entries.filter((e) => e.source === "local" && e.artifacts.evaluation_history);
    if (runs.length >= 2) {
        await open(`/compare.html?runs=${runs[0].name},${runs[1].name},bundled:score_1M_maskstationary_seed1`, "document.querySelectorAll('#charts .chart').length > 0");
        check("Compare: local runs and a bundled example together", await js("document.querySelectorAll('#charts .chart svg').length > 0"));
        check("Compare: errors (mixed)", errors.length === 0, errors.join(" | "));
    }
    const other = (await (await fetch(base + "/api/library")).json()).entries.filter((e) => e.source !== "bundled" && e.hashes.evaluation && e.hashes.evaluation !== "7d0bf23cd2c43538");
    if (other.length) {
        await open(`/compare.html?runs=${other[0].source === "local" ? other[0].name : other[0].id},bundled:score_1M_maskstationary_seed1`, "document.getElementById('warnings').textContent.length > 0");
        check("Compare: differing evaluation protocols are flagged and not combined", await js("document.getElementById('warnings').textContent.includes('Evaluation protocols differ') && document.getElementById('protocol-wrap').style.display !== 'none'"));
    } else console.log("SKIP  no local or imported experiment with a different eval_hash to test the protocol warning");

    // ---- Live and replay viewer ---------------------------------------------------------------------------------
    await open("/live.html", "document.getElementById('run')");
    check("Live: loads with Library link and no errors", (await js("!!document.querySelector('header nav a[href=\"/library.html\"]')")) && errors.length === 0, errors.join(" | "));
    await open("/viewer/?mode=replay&replay=speedrun_seed3_600000_det_noop30_ep2.json", "document.body.dataset.replayVerified");
    check("Replay viewer: bundled replay opens and verifies in WASM", (await js("document.body.dataset.replayVerified")) === "ok", String(await js("document.body.dataset.replayVerified")));
    const importedId = (await (await fetch(base + "/api/library")).json()).entries.find((e) => e.source === "imported");
    if (importedId) {
        await open(importedId.replays[0].url, "document.body.dataset.replayVerified");
        check("Replay viewer: replay of an imported experiment opens via replay_url", (await js("document.body.dataset.replayVerified")) === "ok");
        console.log("IMPORTED " + importedId.import_folder_id);
    }
    check("Server state: still nothing queued", (await (await fetch(base + "/api/state")).json()).train_jobs.length === jobsBefore);
    ws.close();
} finally {
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); else proc.kill();
}
console.log(failed ? `${failed} FAILED` : "all browser checks passed");
process.exit(failed ? 1 : 0);
