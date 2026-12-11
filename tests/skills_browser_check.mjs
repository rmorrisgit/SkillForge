// Headless browser check of the Skill Library pages via the DevTools protocol (Node 22+, no packages).
//   node tests/skills_browser_check.mjs <browser.exe> <lab base url, e.g. http://127.0.0.1:8013> <screenshot dir>
// Needs a running Lab server (python -m lab.server --port 8013). It is read-only: it never queues or starts training or discovery, and it does not import
// anything. It opens the catalogue, one skill of each kind it finds, every detail tab, the comparison, the manifests, the experiment detail of a hybrid run,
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
    const tabText = async () => js(`(document.getElementById("tab-body")?.innerText ?? "").toLowerCase()`);
    const clickTab = async (key) => { await js(`document.querySelector('[data-tab="${key}"]').click()`); await sleep(300); await waitFor(`!document.getElementById("tab-body").innerText.startsWith("Loading")`, 15000); };
    await send("Runtime.enable"); await send("Page.enable"); await send("DOM.enable");
    await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 1000, deviceScaleFactor: 1, mobile: false });
    const jobsBefore = (await (await fetch(base + "/api/state")).json()).train_jobs.length;
    const api = async (p) => (await fetch(base + "/api/" + p)).json();

    // ---- catalogue ------------------------------------------------------------------------------------------------------------
    await open("/skills.html", `document.querySelectorAll("#list .lib-item").length > 0 || document.querySelector("#list .empty")`);
    const listing = await api("skills");
    const items = await js(`document.querySelectorAll("#list .lib-item").length`);
    check("skills page lists catalogue entries (duplicates hidden by default)", listing.entries.length === 0 ? items === 0 : items > 0, `${items} shown of ${listing.entries.length}`);
    check("collection switch has Experiments and Skills, Skills active", await js(`[...document.querySelectorAll(".collection-switch a")].map(a => a.textContent + (a.classList.contains("on") ? "*" : "")).join(",")`) === "Experiments,Skills*");
    check("the Library nav item stays active", await js(`document.querySelector("header.top nav a.active").textContent`) === "Library");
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
        await open(`/skills.html?id=${encodeURIComponent(e.id)}`, `document.querySelector("#detail .detail-title")`);
        check(`${kind}: detail opens with its status badge`, await js(`document.querySelector("#detail .detail-title .badge")?.textContent`) === listing.status[e.status].label);
        const ov = await tabText();
        check(`${kind}: overview shows source hash, protocol and missing-field honesty`, ov.includes("source hash") && ov.includes("evaluation protocol") && ov.includes("record completeness"));
        await clickTab("source");
        const lines = await js(`document.querySelectorAll("#tab-body .src-line").length`);
        check(`${kind}: source is shown read-only with line numbers`, e.has.source ? lines > 1 && (await js(`!!document.querySelector("#tab-body .src-no")`)) : true, `${lines} lines`);
        check(`${kind}: copy and download controls exist`, e.has.source ? (await js(`[...document.querySelectorAll("#tab-body .src-bar button, #tab-body .src-bar a")].map(x => x.textContent).join(",")`)).includes("Copy") : true);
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
        await open(`/skills.html?id=${encodeURIComponent(kinds.optimized.id)}`, `document.querySelector("#detail .detail-title")`);
        await clickTab("parameters");
        check("optimized: sweep chart and before/after are drawn", (await js(`[...document.querySelectorAll("#tab-body .sweep canvas")].reduce((n, c) => n + (Chart.getChart(c)?.data.datasets[0].data.length || 0), 0)`)) > 0 && (await tabText()).includes("before and after optimization"));
        await shot("skills_parameters.png");
    }

    // ---- compare ----------------------------------------------------------------------------------------------------------------------
    const cmp = listing.entries.filter((e) => e.has.evaluation && e.status !== "duplicate").slice(0, 2);
    if (cmp.length === 2) {
        await open("/skills.html", `document.querySelectorAll("#list .lib-item").length > 0`);
        await js(`(() => { const ids = ${JSON.stringify(cmp.map((e) => e.id))}; for (const row of document.querySelectorAll("#list .lib-item")) if (ids.includes(row.dataset.id)) row.querySelector("input").click(); })()`);
        const enabled = await js(`!document.getElementById("compare-selected").disabled`);
        if (enabled) {
            await js(`document.getElementById("compare-selected").click()`);
            await waitFor(`document.querySelector("#detail h2")?.textContent.startsWith("Comparing")`, 15000);
            const t = (await js(`document.getElementById("detail").innerText`)).toLowerCase();
            check("comparison shows protocol and source-difference sections", t.includes("protocol") && t.includes("source differences"));
            check("comparison never ranks", !/winner|rank 1|best skill/i.test(t));
            await shot("skills_compare.png");
        } else console.log("SKIP  the first two evaluated entries are not both on the first page of the list");
    }

    // ---- manifests --------------------------------------------------------------------------------------------------------------------
    await open("/skills.html", `document.querySelectorAll("#tabs button").length > 0`);
    await js(`[...document.querySelectorAll("#tabs button")].find(b => b.textContent === "Manifests").click()`);
    await waitFor(`document.getElementById("manifest-list").innerText.length > 20`);
    const mans = (await api("skills/manifests")).manifests;
    check("manifests tab lists the manifests", mans.length === 0 ? (await js(`document.getElementById("manifest-list").innerText`)).includes("No manifest found") : (await js(`document.querySelectorAll("#manifest-list .lib-item").length`)) === mans.length);
    if (mans.length) {
        await js(`document.querySelector("#manifest-list .lib-item").click()`);
        await waitFor(`document.getElementById("detail").innerText.includes("Action map")`);
        const t = (await js(`document.getElementById("detail").innerText`)).toLowerCase();
        check("manifest detail shows action map, hashes and eligibility", t.includes("action map") && t.includes("skills, versions and hashes") && t.includes("production eligibility"));
        await shot("skills_manifest.png");
    }

    // ---- hybrid experiment connection ----------------------------------------------------------------------------------------------------------
    const lib = await api("library");
    const hy = lib.entries.find((e) => e.hybrid?.enabled);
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
    check("experiments collection still lists experiments", (await js(`document.querySelectorAll("#list .lib-item").length`)) > 0);
    check("collection switch on the experiments page", await js(`[...document.querySelectorAll(".collection-switch a")].map(a => a.textContent + (a.classList.contains("on") ? "*" : "")).join(",")`) === "Experiments*,Skills");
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
