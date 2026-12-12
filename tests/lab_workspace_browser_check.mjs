// Headless browser check of workspace management via the DevTools protocol (Node 22+, no packages).
//   node tests/lab_workspace_browser_check.mjs <browser.exe> <lab base url> <screenshot dir>
// Needs a running Lab server whose runs folder is a DISPOSABLE COPY: it archives, restores, permanently deletes, hides, focuses and combines there.
// It needs at least two libraries with usable registered versions (protected), a protected discovery run and some unprotected ones. Checks: manage
// mode and protection badges in Library › Skills, the archive preview and archiving, the Archived tab and restoring, the delete preview's typed
// confirmation and deletion, a protected-only selection, hiding and unhiding protected history, the Discovery form's six approaches and filtered
// bundles and its command, the run list's selection, queue clearing, a fresh focused library, the Skill Library's Create capability set view, combining versions of
// two libraries into a new library with a manifest, and the Runs page. (tests/workspace_browser_check.mjs is the separate developer-workspace check.)
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base, shotDir] = process.argv.slice(2);
mkdirSync(shotDir, { recursive: true });
const port = 9348;
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "ws_cdp_"))}`, "--window-size=1600,1100", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const kill = () => { if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); else proc.kill(); };
setTimeout(() => { console.log("TIMEOUT"); kill(); process.exit(2); }, 300000).unref();
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`); if (!ok) failed++; };
try {
    let targets = null;
    for (let i = 0; i < 50 && !targets; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); } }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r));
    let id = 0; const pending = new Map(); const errors = [];
    ws.addEventListener("message", (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
        if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    });
    const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
    const js = async (expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }); return r.result.value; };
    const waitFor = async (expression, ms = 20000) => { for (let t = 0; t < ms; t += 250) { if (await js(expression)) return true; await sleep(250); } return false; };
    const shot = async (name) => { const s = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true }); writeFileSync(join(shotDir, name), Buffer.from(s.data, "base64")); };
    const total = `Number(document.getElementById("count").textContent.split(" of ")[1])`;
    const setVal = (elId, v) => js(`(() => { const e = document.getElementById("${elId}"); e.value = ${JSON.stringify(v)}; e.dispatchEvent(new Event("input", { bubbles: true })); return e.value; })()`);
    await send("Runtime.enable");
    await send("Page.enable");

    // ---- Library › Skills: manage mode
    await send("Page.navigate", { url: base + "/skills.html?tab=failed" });             // rejected and invalid attempts live on the Failed Attempts tab
    check("catalogue loads", await waitFor(`${total} > 0`), await js(`document.getElementById("count").textContent`));
    const before = await js(total);
    await js(`document.getElementById("manage-toggle").click()`);
    check("manage mode loads the inventory", await waitFor(`/protected/.test(document.getElementById("m-usage").textContent)`), await js(`document.getElementById("m-usage").textContent`));
    await setVal("f-protected", "yes");
    check("protected entries carry a badge with reasons", await waitFor(`document.querySelectorAll(".lib-item .badge.protected").length > 0 && document.querySelector(".lib-item .badge.protected").title.length > 0`),
        await js(`document.querySelector(".lib-item .badge.protected")?.textContent`));
    // a protected-only selection changes nothing
    await js(`document.querySelector(".lib-item .ws-pick").click()`);
    await js(`document.getElementById("m-archive").click()`);
    check("protected selection: nothing can be changed", await waitFor(`/Nothing in this selection can be changed/.test(document.querySelector(".ws-modal")?.textContent || "")`),
        await js(`document.querySelector(".ws-modal")?.textContent.slice(0, 200)`));
    check("protected selection lists the reason", await js(`/Skipped and protected \\(1\\)/.test(document.querySelector(".ws-modal").textContent)`));
    await js(`document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }))`);
    check("Escape closes the preview", await waitFor(`!document.querySelector(".ws-backdrop")`, 3000));
    await js(`document.getElementById("m-select-none").click()`);
    // archive every unprotected rejected entry
    await setVal("f-protected", "no");
    await js(`[...document.querySelectorAll("#status-chips button")].find((b) => b.textContent.startsWith("Rejected"))?.click()`);
    await sleep(300);
    const shownRejected = await js(`Number(document.getElementById("count").textContent.split(" of ")[0])`);
    await js(`document.getElementById("m-select-shown").click()`);
    check("select all shown", await js(`document.getElementById("m-count").textContent.startsWith("${shownRejected} selected")`), await js(`document.getElementById("m-count").textContent`));
    await js(`document.getElementById("m-archive").click()`);
    check("archive preview shows counts and files", await waitFor(`!!document.getElementById("ws-apply") && /Disk usage/.test(document.querySelector(".ws-modal").textContent) && /Affected files/.test(document.querySelector(".ws-modal").textContent)`),
        await js(`[...document.querySelectorAll(".ws-modal .stat")].map((s) => s.textContent).join(" | ")`));
    check("archive preview: every selected entry is a target", await js(`document.querySelector(".ws-modal .stat .v").textContent === "${shownRejected}"`));
    await shot("ws_archive_preview.png");
    await js(`document.getElementById("ws-note").value = "browser check"; document.getElementById("ws-apply").click()`);
    check("archived", await waitFor(`/^Archived/.test(document.getElementById("ws-result")?.textContent || "")`), await js(`document.getElementById("ws-result")?.textContent`));
    await js(`document.querySelector(".ws-backdrop button").click()`);
    check("archived entries left the catalogue", await waitFor(`${total} === ${before - shownRejected}`), `${await js(total)} of ${before}`);

    // ---- Archived tab: restore
    await js(`document.querySelector('#tabs [data-tab="archived"]').click()`);
    check("Archived tab lists the archive", await waitFor(`document.querySelectorAll(".ws-archive").length >= 1 && /browser check/.test(document.querySelector(".ws-archive").textContent)`));
    await shot("ws_archived.png");
    await js(`[...document.querySelector(".ws-archive").querySelectorAll("button")].find((b) => b.textContent.startsWith("Restore all")).click()`);
    check("restore preview", await waitFor(`/Restore \\d+ item/.test(document.getElementById("ws-apply")?.textContent || "")`));
    await js(`document.getElementById("ws-apply").click()`);
    check("restored", await waitFor(`/^Restored/.test(document.getElementById("ws-result")?.textContent || "")`), await js(`document.getElementById("ws-result")?.textContent`));
    await js(`document.querySelector(".ws-backdrop button").click()`);
    check("archive is closed", await waitFor(`/closed/.test(document.querySelector(".ws-archive .badge")?.textContent || "")`));
    await js(`document.querySelector('#tabs [data-tab="failed"]').click()`);
    check("restored entries are back", await waitFor(`${total} === ${before}`), `${await js(total)} of ${before}`);

    // ---- permanent deletion of one entry
    await js(`document.getElementById("m-select-none").click()`);
    await js(`document.querySelector(".lib-item .ws-pick").click()`);
    await js(`document.getElementById("m-delete").click()`);
    check("delete preview needs the phrase", await waitFor(`!!document.getElementById("ws-confirm") && document.getElementById("ws-apply").disabled`));
    const phrase = await js(`document.getElementById("ws-confirm").placeholder.replace(/^type /, "")`);
    check("phrase is DELETE 1", phrase === "DELETE 1", phrase);
    await js(`(() => { const i = document.getElementById("ws-confirm"); i.value = "delete 1"; i.dispatchEvent(new Event("input")); })()`);
    check("a wrong phrase keeps the button disabled", await js(`document.getElementById("ws-apply").disabled`));
    await js(`(() => { const i = document.getElementById("ws-confirm"); i.value = "DELETE 1"; i.dispatchEvent(new Event("input")); })()`);
    check("the right phrase enables it", await js(`!document.getElementById("ws-apply").disabled`));
    await shot("ws_delete_preview.png");
    await js(`document.getElementById("ws-apply").click()`);
    check("deleted", await waitFor(`/^Deleted 1 item/.test(document.getElementById("ws-result")?.textContent || "")`), await js(`document.getElementById("ws-result")?.textContent`));
    await js(`document.querySelector(".ws-backdrop button").click()`);
    check("one entry fewer", await waitFor(`${total} === ${before - 1}`), `${await js(total)} of ${before}`);

    // ---- hiding protected history (nothing moves)
    await js(`document.getElementById("m-select-none").click()`);
    await setVal("f-protected", "yes");
    const shownBefore = await js(`Number(document.getElementById("count").textContent.split(" of ")[0])`);
    const pickedHidden = await js(`(() => { const row = [...document.querySelectorAll(".lib-item")].find((r) => /part of a protected run/.test(r.querySelector(".badge.protected")?.textContent || ""));
        if (!row) return null; row.querySelector(".ws-pick").click(); return row.dataset.id; })()`);
    check("a protected candidate can be selected for hiding", !!pickedHidden, pickedHidden);
    await js(`document.getElementById("m-hide").click()`);
    check("hidden from the workspace", await waitFor(`Number(document.getElementById("count").textContent.split(" of ")[0]) === ${shownBefore - 1}`), await js(`document.getElementById("count").textContent`));
    await js(`document.getElementById("f-hidden").click()`);
    check("show hidden lists it with a badge", await waitFor(`[...document.querySelectorAll(".lib-item")].some((r) => r.dataset.id === ${JSON.stringify(pickedHidden)} && /hidden/.test(r.textContent))`));
    await js(`(() => { const r = [...document.querySelectorAll(".lib-item")].find((x) => x.dataset.id === ${JSON.stringify(pickedHidden)}); if (!r.querySelector(".ws-pick").checked) r.querySelector(".ws-pick").click(); })()`);
    await js(`document.getElementById("m-unhide").click()`);
    check("unhidden", await waitFor(`![...document.querySelectorAll(".lib-item")].some((r) => r.dataset.id === ${JSON.stringify(pickedHidden)} && /\\bhidden\\b/.test(r.querySelector(".t").textContent))`));
    await js(`document.getElementById("f-hidden").click()`);
    await setVal("f-protected", "");
    check("no script errors on the Skills page", errors.length === 0, errors.join(" | "));

    // ---- Discovery form: approaches, filtered bundles, the generated command
    errors.length = 0;
    await send("Page.navigate", { url: base + "/discovery.html" });
    check("discovery form loads", await waitFor(`document.querySelectorAll('input[name="mode"]').length > 0 && document.getElementById("knowledge").options.length > 0`));
    const modes = await js(`[...document.querySelectorAll('input[name="mode"]')].map((x) => x.value).join(",")`);
    check("all six approaches are offered", modes === "autonomous,failure,knowledge,human,catalogue,combined", modes);
    const bundles = () => js(`[...document.getElementById("knowledge").options].map((o) => o.value).join(",")`);
    const pickMode = (m) => js(`document.querySelector('input[name="mode"][value="${m}"]').click()`);
    await pickMode("autonomous");
    await sleep(200);
    let b = await bundles();
    check("autonomous reactive: no research or predictive bundles", !/K3R|KP/.test(b) && /K3/.test(b), b);
    check("bundle description shown", (await js(`document.getElementById("knowledge-help").textContent`)).length > 10);
    await pickMode("knowledge");
    await sleep(200);
    b = await bundles();
    check("knowledge-guided: research bundle offered", /K3R/.test(b) && !/KP/.test(b), b);
    await pickMode("catalogue");
    await sleep(200);
    check("catalogue approach: catalogues listed", await js(`document.getElementById("objective-catalogue").options.length > 0 && !document.querySelector('.mode-block[data-mode="catalogue"]').hidden`));
    await js(`document.getElementById("validate").click()`);
    check("catalogue command carries the policy", await waitFor(`/objective_policy=.*catalogue/.test(document.querySelector("#command span").textContent)`),
        await js(`document.querySelector("#command span").textContent`));
    await pickMode("combined");
    await sleep(200);
    check("combined approach: objective and research inputs shown", await js(`!document.querySelector('.mode-block[data-mode="human combined"]').hidden && !document.querySelector('.mode-block[data-mode="knowledge combined"]').hidden`));
    const predictive = await js(`(() => { const r = document.querySelector('input[name="cap-type"][value="predictive"]'); if (!r || r.disabled) return false; r.click(); return true; })()`);
    if (predictive) {
        await sleep(400);
        b = await bundles();
        check("predictive: only KP bundles", b.length > 0 && b.split(",").every((k) => k.startsWith("KP")), b);
        check("predictive: preset description", /Predictive tier/.test(await js(`document.getElementById("cap-help").textContent`)));
        await js(`document.querySelector('input[name="cap-type"][value="reactive"]').click()`);
        await sleep(300);
    }
    await pickMode("autonomous");
    await sleep(200);

    // ---- Discovery page: the run list
    check("discovery runs load", await waitFor(`document.querySelectorAll("#runs tbody tr[data-run]").length > 0`));
    await js(`document.getElementById("runs-all").click()`);
    await js(`document.getElementById("runs-manage").click()`);
    check("run protection and size columns shown", await waitFor(`[...document.querySelectorAll("#runs tbody tr[data-run]")].every((tr) => tr.children.length === 10 && tr.lastChild.textContent !== "…")
        && [...document.querySelectorAll("#runs tbody td")].some((td) => td.textContent === "not protected") && document.querySelectorAll("#runs .badge.protected").length > 0`),
        await js(`[...document.querySelectorAll("#runs tbody tr[data-run]")].map((tr) => tr.lastChild.textContent).join(", ")`));
    await js(`document.getElementById("runs-select-shown").click()`);
    const nRuns = await js(`Number(document.getElementById("runs-selected").textContent.split(" ")[0])`);
    check("select all unprotected runs", nRuns > 0, `${nRuns}`);
    await js(`document.getElementById("runs-archive").click()`);
    check("run archive preview", await waitFor(`/Archive ${nRuns} item/.test(document.getElementById("ws-apply")?.textContent || "")`), await js(`document.getElementById("ws-apply")?.textContent`));
    await shot("ws_runs_preview.png");
    await js(`document.querySelector(".ws-backdrop button:last-of-type") && [...document.querySelectorAll(".ws-modal button")].find((b) => b.textContent === "Cancel").click()`);
    check("cancel leaves everything", await waitFor(`!document.querySelector(".ws-backdrop")`, 3000));
    check("clear finished button", await js(`!!document.getElementById("clear-finished")`));
    await js(`document.getElementById("clear-finished").click()`);
    await sleep(500);
    await js(`document.getElementById("fresh-lib-box").open = true; document.querySelector("#fresh-lib .ws-libname").value = "ws_check_fresh"; document.querySelector("#fresh-lib .ws-fresh").click()`);
    check("fresh library created and targeted", await waitFor(`/ws_check_fresh$/.test(document.getElementById("library").value) && /Created/.test(document.getElementById("fresh-lib").textContent)`),
        await js(`document.getElementById("library").value + " | " + document.getElementById("fresh-lib").textContent.slice(-160)`));
    check("the workspace is focused on the fresh library", await waitFor(`/ws_check_fresh/.test(document.getElementById("runs-focus").textContent) && document.querySelectorAll("#runs tbody tr[data-run]").length === 0`),
        await js(`document.getElementById("runs-focus").textContent`));
    await js(`document.getElementById("ws-focus-toggle").click()`);
    check("show everything lifts the filter", await waitFor(`document.querySelectorAll("#runs tbody tr[data-run]").length > 0`));
    check("no script errors on the Discovery page", errors.length === 0, errors.join(" | "));

    // ---- Skill Library: libraries, the Create capability set view and cross-library combination
    errors.length = 0;
    await send("Page.navigate", { url: base + "/skills.html?view=create" });
    check("skill library: create capability set view", await waitFor(`!!document.getElementById("cv-lib")`));
    check("skill library: every library is offered (the focus is not applied)", await waitFor(`document.getElementById("cv-lib").options.length > 2`),
        await js(`[...document.getElementById("cv-lib").options].map((o) => o.value).join(", ")`));
    // a capability set takes one library: its versions are listed after the library is chosen
    const oneLib = await js(`(() => { const s = document.getElementById("cv-lib"); const o = [...s.options].find((x) => x.value); s.value = o.value; s.dispatchEvent(new Event("change"));
        return document.querySelectorAll("#cv-table tbody input").length > 0 && [...document.querySelectorAll("#cv-table tbody input")].every((b) => b.dataset.lib === o.value); })()`);
    check("a manifest from two libraries cannot be selected", oneLib);
    // Combine libraries: versions of several libraries into one new library
    await send("Page.navigate", { url: base + "/skills.html?view=combine" });
    check("skill library: combine view", await waitFor(`!!document.getElementById("cb-sources")`));
    const ticked = await js(`(() => { const out = []; for (const card of document.querySelectorAll("#cb-sources .cap-lib")) { card.open = true; const box = card.querySelector("tbody input[type=checkbox]:not([disabled])");
        if (box && out.length < 2) { box.click(); out.push(card.dataset.lib); } } return out; })()`);
    check("versions of two libraries ticked", ticked.length === 2, ticked.join(", "));
    await js(`document.getElementById("cb-target").value = ""; document.getElementById("cb-target").dispatchEvent(new Event("change"));
        document.getElementById("cb-new").value = "ws_combo"; document.getElementById("cb-new").dispatchEvent(new Event("input"));
        for (const id of ["cb-mixed", "cb-non-llm"]) { const b = document.getElementById(id); if (!b.closest("[hidden]") && !b.checked) b.click(); }`);
    check("combine is enabled", await js(`!document.getElementById("cb-run").disabled`));
    await js(`document.getElementById("cb-run").click()`);
    check("combined into a new library with a manifest; lineage names both libraries", await waitFor(`/runs\\/ws_combo \\(new library\\).*capability set/.test(document.getElementById("cb-msg").textContent)
        && !/unidentified/.test(document.getElementById("cb-msg").textContent)`, 30000),
        await js(`document.getElementById("cb-msg").textContent`));
    await send("Page.navigate", { url: base + "/skills.html?tab=libraries" });
    check("the combined library is listed", await waitFor(`!!document.querySelector('#lib-grid .lib-item[data-lib="ws_combo"]')`));
    await shot("ws_combine.png");
    await js(`fetch("/api/workspace/view", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ focus: null }) }).then((r) => r.json())`);
    check("focus cleared", (await js(`fetch("/api/workspace/view").then((r) => r.json()).then((v) => v.focus)`)) === null);
    await send("Page.navigate", { url: base + "/runs.html" });
    check("runs: finished-queue panel", await waitFor(`document.getElementById("queue-finished").textContent.length > 0`), await js(`document.getElementById("queue-finished").textContent`));
    check("no script errors on the Skill Library and Runs pages", errors.length === 0, errors.join(" | "));
} catch (e) {
    check("browser check ran", false, e.stack || String(e));
} finally {
    kill();
}
console.log(failed ? `${failed} check(s) FAILED` : "all checks passed");
process.exit(failed ? 1 : 0);
