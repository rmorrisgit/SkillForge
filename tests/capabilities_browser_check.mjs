// Headless browser check of capability workflows (Skill Library › Libraries and Create capability set, and the Evaluation page) via the DevTools protocol (Node 22+, no packages).
//   node tests/capabilities_browser_check.mjs <browser.exe> <lab base url> <screenshot dir> [--evaluate]
// Needs a running Lab server whose runs folder holds at least two capability libraries (one with two versions of different capabilities) and a trained
// standard masked PPO run. It selects versions, checks that a cross-library combination is refused, freezes a manifest from a combination, checks the
// hybrid training plan (never queues training), and with --evaluate queues one small capability-vs-PPO evaluation and waits for its result row.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base, shotDir, flag] = process.argv.slice(2);
const evaluate = flag === "--evaluate";
const port = 9347;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "cap_cdp_"))}`, "--window-size=1600,1100", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const kill = () => { if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); else proc.kill(); };
setTimeout(() => { console.log("TIMEOUT"); kill(); process.exit(2); }, 600000).unref();
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`); if (!ok) failed++; };
{   // this check selects versions of the research library runs/pd_advanced_recovered, which a team distribution does not ship
    const ov = JSON.stringify(await (await fetch(base + "/api/capabilities/overview")).json());
    if (!ov.includes("pd_advanced_recovered")) { console.log("NEEDS: the research capability library runs/pd_advanced_recovered (and two more libraries); nothing was checked"); kill(); process.exit(3); }
}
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
    const waitFor = async (expression, ms = 15000) => { for (let t = 0; t < ms; t += 250) { if (await js(expression)) return true; await sleep(250); } return false; };
    const shot = async (name) => { const s = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true }); writeFileSync(join(shotDir, name), Buffer.from(s.data, "base64")); };
    await send("Runtime.enable");
    await send("Page.enable");

    // Skill Library › Libraries: every library is a catalogue entry
    await send("Page.navigate", { url: base + "/skills.html?tab=libraries" });
    check("Skill Library lists the libraries", await waitFor(`document.querySelectorAll("#lib-grid .lib-item").length >= 3`, 20000),
        await js(`document.querySelectorAll("#lib-grid .lib-item").length + " libraries"`));
    check("no script errors on load", errors.length === 0, errors.join(" | "));
    await js(`document.querySelector('#lib-grid .lib-item[data-lib="pd_advanced_recovered"]').click()`);
    await waitFor(`document.querySelectorAll("#sk-m-tabs button").length === 4`);
    check("identity is shown under the library's technical details", await js(`/lib-[0-9a-f]{16}|no identity yet/.test(document.getElementById("lib-tech").textContent)`));
    await js(`document.querySelector('#sk-m-tabs [data-tab=capabilities]').click()`);
    check("capability names link to the Skill library", await js(`[...document.querySelectorAll('#detail a.cap-name[href^="/skills.html?id=lib%3A"]')].length >= 2`));

    // Create capability set (the Skill Library's view), prefilled from the selected library: one library, its versions
    await js(`document.getElementById("lib-create-set").click()`);
    check("create view opens with the library prefilled", await waitFor(`document.getElementById("cv-lib") && document.getElementById("cv-lib").value === "pd_advanced_recovered"`));
    const ROW = (ref) => `document.querySelector('#cv-table tr[data-key="pd_advanced_recovered|${ref}"]')`;
    const rows = await js(`document.querySelectorAll("#cv-table tbody tr").length`);
    check("every version of the library has a row", rows >= 2, `${rows} rows`);
    check("only this library's versions are offered (a set comes from one library)", await js(`[...document.querySelectorAll("#cv-table tbody input")].every((b) => b.dataset.lib === "pd_advanced_recovered")`));
    await js(`(${ROW("pred_001@v1")}).querySelector("input").click()`);
    await js(`(${ROW("pred_002@v1")}).querySelector("input").click()`);
    check("selection lists the chosen versions", await js(`document.getElementById("cv-review").textContent.includes("pred_001@v1") && document.getElementById("cv-review").textContent.includes("pred_002@v1")`),
        await js(`document.getElementById("cv-review").textContent`));
    if (await js(`document.querySelector("#cv-checks li.bad") !== null && !document.getElementById("cv-non-llm-wrap").hidden`)) await js(`document.getElementById("cv-non-llm").click()`);
    check("create is enabled for one library", await js(`!document.getElementById("cv-build").disabled`));
    await shot("capabilities_selection.png");

    // create: the new set opens in the Skill Library's capability set inspector, which links to Training (nothing is queued)
    await js(`document.getElementById("cv-build").click()`);
    check("capability set created and opened in its inspector", await waitFor(`document.querySelectorAll("#sk-m-tabs button").length === 5 && location.search.includes("set=")`, 20000),
        await js(`document.getElementById("sk-m-title").textContent`));
    check("Configure training carries the set; no training controls on this page", await waitFor(`!!document.querySelector('#sk-detail a[href^="/experiments.html?manifest="]')`)
        && await js(`!document.getElementById("t-queue") && !document.getElementById("t-manifest") && !document.getElementById("train-panel")`));

    // individual evaluation against PPO: the Evaluation page with the capability preselected (the registered capability's Evaluate link)
    await send("Page.navigate", { url: base + "/evaluation.html?library=pd_advanced_recovered&ref=pred_002%40v1" });
    await waitFor(`document.getElementById("e-ver") && document.getElementById("e-ver").value === "pred_002@v1"`, 20000);
    check("evaluate picks the version", await js(`document.getElementById("e-ref").value.endsWith("pred_002@v1") && !document.getElementById("e-queue").disabled`));
    check("a standard PPO run is offered", await js(`document.getElementById("e-run").options.length >= 1`));
    check("no script errors after interaction", errors.length === 0, errors.join(" | "));
    await shot("capabilities_forms.png");
    if (evaluate) {
        await js(`document.getElementById("e-games").value = 2; document.getElementById("e-states").value = 3; document.getElementById("e-queue").click()`);
        check("evaluation job queued", await waitFor(`/queued job/i.test(document.getElementById("e-msg").textContent)`, 15000), await js(`document.getElementById("e-msg").textContent`));
        const jobId = Number((/queued job (\d+)/i.exec(await js(`document.getElementById("e-msg").textContent`)) || [])[1]);
        let done = false;
        for (let t = 0; t < 480 && !done; t++) {
            const st = await (await fetch(base + "/api/state")).json();
            const j = st.eval_jobs.find((x) => x.kind === "capability_eval" && x.id === jobId);
            done = j && (j.status === "done" || j.status === "failed");
            if (done) check("evaluation job finished", j.status === "done", `${j.status}: ${(j.log_tail || []).slice(-3).join(" / ")}`);
            else await sleep(1000);
        }
        if (!done) check("evaluation job finished", false, "not finished in 8 minutes");
        check("its result appears in the evaluations table", await waitFor(`[...document.querySelectorAll("#evals tbody tr")].some((tr) => tr.textContent.includes("pred_002@v1"))`, 20000));
        await js(`[...document.querySelectorAll("#e-cap a")].find((a) => a.textContent === "Show its results").click()`);
        check("Results filters to that implementation", await waitFor(`document.getElementById("ev-count").textContent.match(/^[1-9]\d* for /)`, 10000),
            await js(`document.getElementById("ev-count").textContent`));
        await shot("capabilities_evaluation.png");
    }
} catch (e) {
    check("browser check ran", false, String(e && e.stack || e));
} finally {
    kill();
}
console.log(failed ? `${failed} check(s) FAILED` : "all checks passed");
process.exit(failed ? 1 : 0);
