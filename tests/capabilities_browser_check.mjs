// Headless browser check of the Capabilities page via the DevTools protocol (Node 22+, no packages).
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

    // helpers in the page: the row of a version in a library card, and its checkbox / Evaluate button
    const ROW = (lib, ref) => `[...document.querySelectorAll(".cap-lib")].find((c) => c.querySelector("h3").textContent === "runs/${lib}")` +
        `?.querySelector("tbody") && [...[...document.querySelectorAll(".cap-lib")].find((c) => c.querySelector("h3").textContent === "runs/${lib}").querySelectorAll("tbody tr")]` +
        `.find((tr) => tr.children[1].textContent === "${ref}")`;

    await send("Page.navigate", { url: base + "/capabilities.html" });
    check("page loads libraries", await waitFor(`document.querySelectorAll(".cap-lib").length >= 3`, 20000),
        await js(`document.querySelectorAll(".cap-lib").length + " libraries"`));
    check("no script errors on load", errors.length === 0, errors.join(" | "));
    const rows = await js(`[...document.querySelectorAll(".cap-lib tbody tr")].length`);
    check("every version has a row", rows >= 5, `${rows} rows`);
    check("identity and lineage columns are shown", await js(`[...document.querySelectorAll(".cap-lib .meta")].some((m) => /lib-[0-9a-f]{16}|no identity yet/.test(m.textContent))`));
    check("source & evidence links point at the Skill library", await js(`[...document.querySelectorAll('a[href^="/skills.html?id=lib%3A"]')].length >= 5`));

    // version selection: two capabilities of one library
    await js(`(${ROW("pd_advanced_recovered", "pred_001@v1")}).querySelector("input").click()`);
    await js(`(${ROW("pd_advanced_recovered", "pred_002@v1")}).querySelector("input").click()`);
    check("selection lists the chosen versions", await js(`document.getElementById("selection").textContent.includes("pred_001@v1") && document.getElementById("selection").textContent.includes("pred_002@v1")`),
        await js(`document.getElementById("selection").textContent`));
    check("freeze is enabled for one library", await js(`!document.getElementById("m-build").disabled`));
    // a cross-library combination is refused in the page
    await js(`(${ROW("predictive_library", "pred_001@v1")}).querySelector("input").click()`);
    check("a selection across libraries cannot be created", await js(`document.getElementById("m-build").disabled && /more than one library/.test(document.getElementById("selection").textContent)`));
    await js(`(${ROW("predictive_library", "pred_001@v1")}).querySelector("input").click()`);
    await shot("capabilities_selection.png");

    // freeze the combination
    await js(`document.getElementById("m-build").click()`);
    check("manifest frozen from the combination", await waitFor(`/Created .*\\(pred_001@v1, pred_002@v1;/.test(document.getElementById("m-msg").textContent)`, 20000),
        await js(`document.getElementById("m-msg").textContent`));
    const frozenHash = await js(`(/([0-9a-f]{64})\\.json/.exec(document.getElementById("m-msg").textContent) || [])[1] || "no hash"`);
    // after creation: the set in the Skill Library and in Training (nothing is queued; the page has no training controls of its own)
    check("View capability set in Skill Library links to the new set", await js(`document.getElementById("m-view").getAttribute("href").startsWith("/skills.html?tab=sets&set=") && document.getElementById("m-view").getAttribute("href").includes(${JSON.stringify(frozenHash)})`));
    check("Open in Training carries the set and the non-production opt-in; no training controls on this page", await js(`(() => { const h = document.getElementById("m-train").getAttribute("href"); return h.startsWith("/experiments.html?manifest=") && h.includes(${JSON.stringify(frozenHash)}) && h.includes("allow_non_production=1") && !document.getElementById("t-queue") && !document.getElementById("t-manifest") && !document.getElementById("train-panel"); })()`));

    // individual evaluation against PPO
    await js(`(${ROW("pd_advanced_recovered", "pred_002@v1")}).querySelector("td:last-child button").click()`);
    check("evaluate picks the version", await js(`document.getElementById("e-ref").value.endsWith("pred_002@v1") && !document.getElementById("e-queue").disabled`));
    check("a standard PPO run is offered", await js(`document.getElementById("e-run").options.length >= 1`));
    check("no script errors after interaction", errors.length === 0, errors.join(" | "));
    await shot("capabilities_forms.png");
    if (evaluate) {
        await js(`document.getElementById("e-games").value = 2; document.getElementById("e-states").value = 3; document.getElementById("e-queue").click()`);
        check("evaluation job queued", await waitFor(`/queued job/.test(document.getElementById("e-msg").textContent)`, 15000), await js(`document.getElementById("e-msg").textContent`));
        const jobId = Number((/queued job (\d+)/.exec(await js(`document.getElementById("e-msg").textContent`)) || [])[1]);
        let done = false;
        for (let t = 0; t < 480 && !done; t++) {
            const st = await (await fetch(base + "/api/state")).json();
            const j = st.eval_jobs.find((x) => x.kind === "capability_eval" && x.id === jobId);
            done = j && (j.status === "done" || j.status === "failed");
            if (done) check("evaluation job finished", j.status === "done", `${j.status}: ${(j.log_tail || []).slice(-3).join(" / ")}`);
            else await sleep(1000);
        }
        if (!done) check("evaluation job finished", false, "not finished in 8 minutes");
        await js(`document.getElementById("refresh").click()`);
        check("its result appears in the evaluations table", await waitFor(`[...document.querySelectorAll("#evals tbody tr")].some((tr) => tr.textContent.includes("pred_002@v1"))`, 20000));
        await js(`(${ROW("pd_advanced_recovered", "pred_002@v1")}).querySelector("td:last-child button:last-child").click()`);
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
