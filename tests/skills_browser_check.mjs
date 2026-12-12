// Headless browser check of the Skill Library pages via the DevTools protocol (Node 22+, no packages).
//   node tests/skills_browser_check.mjs <browser.exe> <lab base url, e.g. http://127.0.0.1:8013> <screenshot dir>
// Needs a running Lab server (python -m lab.server --port 8013). It is read-only: it never queues or starts training or discovery, and it does not import
// anything. It opens the catalogue, one skill of each kind it finds, every detail tab, the comparison, the capability sets, the model detail of a hybrid run,
// and the pages that existed before (Lab, Compare, Live, Library).
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base, shotDir] = process.argv.slice(2);
const port = 9345;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "skills_cdp_"))}`, "--window-size=1500,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const kill = () => { if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); else proc.kill(); };
setTimeout(() => { console.log("TIMEOUT: the browser check did not finish in 4 minutes"); kill(); process.exit(2); }, 240000).unref();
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
    const open = async (path, ready) => { errors = []; await send("Page.navigate", { url: base + path }); await sleep(300); if (ready) await waitFor(ready, 20000); };
    // headings are upper-cased by CSS (innerText returns what is drawn), so text checks are case-insensitive
    // skill details and the comparison open as page tabs: PANE is the visible one, BODY its section body
    const PANE = `document.getElementById("sk-detail")`, BODY = `document.getElementById("detail")`;
    const detailReady = `(${PANE}?.dataset.loaded === "1" && !${BODY}.innerText.startsWith("Loading"))`;
    const tabText = async () => js(`(${BODY}?.innerText ?? "").toLowerCase()`);
    const clickTab = async (key) => { await js(`${PANE}.querySelector('.sk-doc-tabs [data-tab="${key}"]').click()`); await sleep(300); await waitFor(`!${BODY}.innerText.startsWith("Loading")`, 15000); };
    await send("Runtime.enable"); await send("Page.enable"); await send("DOM.enable");
    await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 1000, deviceScaleFactor: 1, mobile: false });
    const jobsBefore = (await (await fetch(base + "/api/state")).json()).train_jobs.length;
    const api = async (p) => (await fetch(base + "/api/" + p)).json();

    // ---- catalogue ------------------------------------------------------------------------------------------------------------
    await open("/skills.html?tab=registered", `document.querySelectorAll("#list .lib-item").length > 0 || document.querySelector("#list .empty")`);
    const listing = await api("skills");
    const items = await js(`document.querySelectorAll("#list .lib-item").length`);
    check("skills page lists catalogue entries (duplicates hidden by default)", listing.entries.filter((e) => e.registered || e.kind === "library").length === 0 ? true : items > 0, `${items} registered skills shown of ${listing.entries.length} entries`);
    check("the six Skill Library categories", (await js(`[...document.querySelectorAll('#tabs [role="tab"]')].map((b) => b.textContent.replace(/ \\(\\d+\\)$/, "")).join("|")`)) === "Libraries|Capability Sets|Registered Capabilities|Discovery Candidates|Failed Attempts|Archived");
    check("the Skill Library nav item is active and there is no collection switch", await js(`document.querySelector("header.top nav a.active").textContent`) === "Skill Library" && await js(`!document.querySelector(".collection-switch")`));
    check("status chips are drawn with counts", await js(`document.querySelectorAll("#status-chips button").length`) >= 1);
    check("no script errors on the catalogue", errors.length === 0, errors.join(" | ").slice(0, 300));
    await shot("skills_catalogue.png");
    if (listing.counts.production === 0) check("zero-production message shown", await js(`document.getElementById("list").innerText.includes("No registered production skill")`));

    // ---- filters ----------------------------------------------------------------------------------------------------------------
    const before = await js(`document.getElementById("count").textContent`);
    await js(`(() => { const s = document.getElementById("f-search"); s.value = "zzzz-no-such-skill"; s.dispatchEvent(new Event("input")); })()`);
    check("search with no match shows an empty state", await js(`document.getElementById("list").innerText.includes("No skills match")`));
    await js(`document.getElementById("clear-filters").click()`);
    check("clear filters restores the list", await js(`document.getElementById("count").textContent`) === before);
    await js(`document.querySelector('#status-chips button').click()`);
    check("a status chip filters the list", (await js(`document.querySelectorAll("#list .lib-item").length`)) > 0);
    await js(`document.getElementById("clear-filters").click()`);

    // ---- one skill of each kind ----------------------------------------------------------------------------------------------------------
    const pick = (pred) => listing.entries.find(pred);
    const kinds = { diagnostic: pick((e) => e.status === "diagnostic"), rejected_eval: pick((e) => e.status === "rejected" && e.has.evaluation && e.search === "independent") || pick((e) => e.status === "rejected" && e.has.evaluation),
                    registered: pick((e) => e.status === "registered_production"), optimized: pick((e) => e.skill_class === "llm_parameter_optimized") };
    for (const [kind, e] of Object.entries(kinds)) {
        if (!e) { console.log(`SKIP  no ${kind} entry in this checkout`); continue; }
        await open(`/skills.html?id=${encodeURIComponent(e.id)}`, detailReady);
        check(`${kind}: detail opens with its status badge`, await js(`${PANE}?.querySelector(".detail-title .badge")?.textContent`) === listing.status[e.status].label);
        const ov = await tabText();
        check(`${kind}: overview shows the summary, objective and evaluation protocol`, ov.includes("summary") && ov.includes("evaluation protocol") && ov.includes("objective and situation"));
        await clickTab("provenance");
        const pv = await tabText();
        check(`${kind}: provenance shows source hash and missing-field honesty`, pv.includes("source hash") && pv.includes("record completeness") && pv.includes("generation provenance"));
        await clickTab("source");
        const lines = await js(`${BODY}.querySelectorAll(".src-line").length`);
        check(`${kind}: source is shown read-only with line numbers`, e.has.source ? lines > 1 && (await js(`!!${BODY}.querySelector(".src-no")`)) : true, `${lines} lines`);
        check(`${kind}: copy and download controls exist`, e.has.source ? (await js(`[...${BODY}.querySelectorAll(".src-bar button, .src-bar a")].map(x => x.textContent).join(",")`)).includes("Copy") : true);
        await clickTab("evaluation");
        const ev = await tabText();
        check(`${kind}: evaluation tab is meaningful`, e.has.evaluation ? (ev.includes("requirement") && ev.includes("measured") && ev.includes("required")) : ev.length > 10);
        if (e.has.evaluation && !e.status.startsWith("registered")) check(`${kind}: stages never reached are labelled`, ev.includes("not reached") || ev.includes("passed"));
        await clickTab("history");
        check(`${kind}: history tab renders (or says why not)`, (await tabText()).length > 20);
        await clickTab("parameters");
        check(`${kind}: parameters tab renders`, (await tabText()).length > 20);
        await clickTab("experiments");
        check(`${kind}: experiments tab renders`, (await tabText()).includes("use is not benefit"));
        check(`${kind}: no script errors`, errors.length === 0, errors.join(" | ").slice(0, 300));
        if (kind === "rejected_eval") { await clickTab("evaluation"); await shot("skills_detail_evaluation.png"); }
    }
    if (kinds.optimized) {
        await open(`/skills.html?id=${encodeURIComponent(kinds.optimized.id)}`, detailReady);
        await clickTab("parameters");
        check("optimized: sweep chart and before/after are drawn", (await js(`[...document.querySelectorAll("#tab-body .sweep canvas")].reduce((n, c) => n + (Chart.getChart(c)?.data.datasets[0].data.length || 0), 0)`)) > 0 && (await tabText()).includes("before and after optimization"));
        await shot("skills_parameters.png");
    }

    // ---- compare ----------------------------------------------------------------------------------------------------------------------
    const cmp = listing.entries.filter((e) => e.has.evaluation && (e.registered || e.kind === "library")).slice(0, 2);
    if (cmp.length === 2) {
        await open("/skills.html?tab=registered", `document.querySelectorAll("#list .lib-item").length > 0`);
        await js(`(() => { const ids = ${JSON.stringify(cmp.map((e) => e.id))}; for (const row of document.querySelectorAll("#list .lib-item")) if (ids.includes(row.dataset.id)) row.querySelector("input").click(); })()`);
        const enabled = await js(`!document.getElementById("compare-selected").disabled`);
        if (enabled) {
            await js(`document.getElementById("compare-selected").click()`);
            await waitFor(`${PANE}?.dataset.doc === "compare" && ${PANE}.querySelector(".detail-title").textContent.startsWith("Comparing") && ${BODY}.innerText.includes("Source differences")`, 15000);
            const t = (await js(`${BODY}.innerText`)).toLowerCase();
            check("comparison shows protocol and source-difference sections", t.includes("protocol") && t.includes("source differences"));
            check("comparison never ranks", !/winner|rank 1|best skill/i.test(t));
            await shot("skills_compare.png");
        } else console.log("SKIP  the first two evaluated entries are not both on the first page of the list");
    }

    // ---- manifests --------------------------------------------------------------------------------------------------------------------
    await open("/skills.html?tab=sets", `document.querySelectorAll("#tabs button").length > 0`);
    await waitFor(`document.getElementById("sets-list").innerText.length > 20`);
    const mans = (await api("capsets")).sets;
    check("capability sets tab lists the sets", mans.length === 0 ? (await js(`document.getElementById("sets-list").innerText`)).includes("No capability sets found") : (await js(`document.querySelectorAll("#cs-grid .cs-card").length`)) === mans.length);
    if (mans.length) {
        await js(`document.querySelector("#cs-grid .cs-card").click()`);
        await waitFor(`!!document.getElementById("cs-train")`);
        const t = (await js(`document.getElementById("sk-detail").innerText`)).toLowerCase();
        check("capability set details show identity, eligibility, compatibility and Configure training", t.includes("manifest hash") && t.includes("production eligibility") && t.includes("compatibility") && t.includes("configure training"));
        await js(`document.querySelector('#sk-m-tabs [data-tab="actions"]').click()`);
        check("capability set modal shows the action map", (await js(`document.getElementById("detail").innerText`)).toLowerCase().includes("action map"));
        await shot("skills_capability_set.png");
    }

    // ---- hybrid experiment connection ----------------------------------------------------------------------------------------------------------
    const lib = await api("library");
    // a run that executes capabilities: skill-aware PPO only observes them and has no skill usage to show
    const hy = lib.entries.find((e) => e.hybrid?.enabled && (e.classification ? e.classification.policy === "hybrid" : true));
    if (hy) {
        await open(`/library.html?id=${encodeURIComponent(hy.id)}`, `document.querySelector("#detail .detail-section")`);
        const ok = await waitFor(`document.getElementById("detail").innerText.includes("Skills used and how the policy used them") && !document.getElementById("detail").innerText.includes("Loading skill usage")`, 15000);
        const t = await js(`document.getElementById("detail").innerText`);
        check("experiment detail shows the skills it used with use-is-not-benefit caveats", ok && t.includes("Selection frequency is not evidence"));
        check("experiment detail links to the skill", await js(`!!document.querySelector('#detail a[href^="/skills.html?id="]')`));
        await shot("library_hybrid_experiment.png");
    } else console.log("SKIP  no enabled hybrid experiment in this checkout");

    // ---- pages that existed before ---------------------------------------------------------------------------------------------------------------
    await open("/library.html", `document.querySelectorAll("#list .lib-item").length > 0`);
    check("the Model Library still lists models", (await js(`document.querySelectorAll("#list .lib-item").length`)) > 0);
    check("Model Library is the active sidebar item and there is no collection switch", await js(`document.querySelector("header.top nav a.active").textContent === "Model Library" && !document.querySelector(".collection-switch")`));
    check("library page has no script errors", errors.length === 0, errors.join(" | ").slice(0, 300));
    await open("/experiments.html", `document.querySelector(".panel")`);
    check("Lab page loads without errors", errors.length === 0, errors.join(" | ").slice(0, 300));
    await open("/compare.html", `document.querySelector(".panel")`);
    check("Compare page loads without errors", errors.length === 0, errors.join(" | ").slice(0, 300));
    await open("/runs.html", `document.querySelector(".panel")`);
    check("Runs page loads without errors", errors.length === 0, errors.join(" | ").slice(0, 300));
    const jobsAfter = (await (await fetch(base + "/api/state")).json()).train_jobs.length;
    check("nothing was queued or started", jobsAfter === jobsBefore);
} catch (e) {
    console.log("FAIL  check crashed: " + (e?.stack || e));
    failed++;
} finally {
    kill();
}
console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
