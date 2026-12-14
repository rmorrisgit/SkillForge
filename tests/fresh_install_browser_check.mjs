// Headless browser regression check for fresh-installation public pages (/models.html, /?mode=replay, /discoveries.html)
// and Lab integration (Node 22+, zero npm packages):
//   node tests/fresh_install_browser_check.mjs <browser.exe> <base_url>
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base] = process.argv.slice(2);
if (!browserPath || !base) {
    console.error("Usage: node tests/fresh_install_browser_check.mjs <browser.exe> <base_url>");
    process.exit(2);
}

const port = 9365;
const userDir = mkdtempSync(join(tmpdir(), "fresh_cdp_"));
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

const EXPECTED_MODELS = [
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
        await sleep(350);
    };
    const waitFor = async (expr, ms = 15000) => {
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            try { const v = await evalJs(expr); if (v) return v; } catch { /* retry */ }
            await sleep(150);
        }
        return null;
    };

    await send("Page.enable");
    await send("Runtime.enable");

    // 1. Public Models (/models.html)
    await goto("/models.html");
    const modelsState = await waitFor(`(() => {
        const txt = document.body.innerText;
        const ok = ${JSON.stringify(EXPECTED_MODELS)}.every(n => txt.includes(n));
        if (!ok) return null;
        const rows = [...document.querySelectorAll('.sf-model-row .sf-model-name')].map(e => e.textContent.trim());
        const hasSourceBtn = txt.includes('Reward implementation') || txt.includes('Show source');
        return { count: rows.length, hasSourceBtn };
    })()`);
    check("Public Models (/models.html) displays all 4 bundled reference models without reward-source panel",
        !!modelsState && !modelsState.hasSourceBtn, JSON.stringify(modelsState));

    // Select strict_v2_a2_joint_auxprim_15k_50k_s1 and check its 2 recorded replay links
    await goto("/models.html?id=reference%3Astrict_v2_a2_joint_auxprim_15k_50k_s1");
    const modelReplays = await waitFor(`(() => {
        const links = [...document.querySelectorAll('a.sf-card-link')].map(a => a.getAttribute('href')).filter(h => h && h.includes('mode=replay'));
        return links.length >= 2 ? links : null;
    })()`);
    check("Public Models displays both bundled replay links for strict_v2_a2_joint_auxprim_15k_50k_s1",
        !!modelReplays && modelReplays.every((h) => h.includes("replay_url=")), JSON.stringify(modelReplays));
    check("Public Models zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // Section order, Training Lineage and the collapsed Training parameters of a BC-initialised model
    const sections = await waitFor(`(() => {
        const host = document.getElementById('sf-model-detail-host');
        if (!host || !host.querySelector('#sf-model-lineage .sf-meta-list') || host.querySelector('#sf-model-lineage .sf-note')?.textContent.startsWith('Loading')) return null;
        const heads = [...host.querySelectorAll('h3')].map(h => h.textContent.trim());
        const open = document.querySelector('#sf-model-training-params')?.open;
        const link = [...host.querySelectorAll('a.sf-btn')].map(a => a.textContent.trim());
        return { heads, open, link, lineage: host.querySelector('#sf-model-lineage').innerText, source: /Reward implementation|Show source/.test(host.innerText) };
    })()`, 20000);
    const order = ["Training Lineage", "Final Evaluation", "Capabilities Used", "Reward Design", "Recorded Replays"];
    const idx = order.map((h) => (sections?.heads || []).indexOf(h));
    check("Public Models sections: overview, Training Lineage, Final Evaluation, Capabilities Used, Reward Design, Recorded Replays, Model Library link",
        !!sections && idx.every((i, k) => i >= 0 && (k === 0 || i > idx[k - 1])) && sections.link.some((t) => t.startsWith("Open in Model Library")) && !sections.source, JSON.stringify(sections?.heads));
    check("Public Models lineage: PPO steps and BC samples are separate; parameters are collapsed",
        !!sections && /Cumulative PPO steps\s*51,200/.test(sections.lineage) && /Inherited PPO steps\s*0/.test(sections.lineage) && /BC samples\s*15,000/.test(sections.lineage)
        && /behaviour-cloned model/i.test(sections.lineage) && sections.open === false, sections?.lineage?.slice(0, 400));

    // A continued PPO model: cumulative = inherited + current, and its parent model is a clickable catalogue link that opens the parent
    await goto("/models.html?id=reference%3Astrict_v2_a2_joint_auxprim_15k_plus100k_s1");
    const cont = await waitFor(`(() => {
        const a = document.querySelector('#sf-model-lineage a.sf-card-link');
        return a ? { href: a.getAttribute('href'), text: document.getElementById('sf-model-lineage').innerText } : null;
    })()`, 20000);
    check("Public Models lineage: continued model shows cumulative = inherited + current and links to its parent",
        !!cont && cont.href === "/models.html?id=reference%3Astrict_v2_a2_joint_auxprim_15k_50k_s1" && /Cumulative PPO steps\s*151,552/.test(cont.text)
        && /Inherited PPO steps\s*51,200/.test(cont.text) && /Current run PPO steps\s*100,352/.test(cont.text), JSON.stringify(cont));
    await evalJs(`document.querySelector('#sf-model-lineage a.sf-card-link').click()`);
    const parentOpened = await waitFor(`location.search.includes('15k_50k_s1') && document.querySelector('.sf-selected-card h2')?.textContent.trim() === 'strict_v2_a2_joint_auxprim_15k_50k_s1' ? true : null`, 10000);
    check("Public Models: clicking the parent model opens it in place", !!parentOpened);

    // A consolidated BC -> PPO pipeline model: demonstrations, epochs, selected epoch, validation numbers
    await goto("/models.html?id=reference%3Astrict_pipeline_reference_s1");
    const pipe = await waitFor(`(() => {
        const l = document.getElementById('sf-model-lineage');
        return l && /Demonstrations recorded/.test(l.innerText) ? l.innerText : null;
    })()`, 20000);
    check("Public Models lineage: pipeline model shows demonstrations, BC epochs, selected epoch and validation results",
        !!pipe && /BC epochs/.test(pipe) && /Selected epoch/.test(pipe) && /Validation accuracy/.test(pipe) && /Validation loss/.test(pipe), pipe?.slice(0, 500));

    // A scratch-trained Standard PPO model: no parent, no BC block
    await goto("/models.html?id=reference%3Astd_profile_combined_s1");
    const scratchTxt = await waitFor(`(() => {
        const l = document.getElementById('sf-model-lineage');
        return l && /Initialisation/.test(l.innerText) ? l.innerText : null;
    })()`, 20000);
    check("Public Models lineage: scratch model starts from scratch with no BC samples or parent",
        !!scratchTxt && /From scratch/.test(scratchTxt) && !/BC samples/.test(scratchTxt) && !/Parent model/.test(scratchTxt), scratchTxt?.slice(0, 300));

    // 2. Public Replays (/?mode=replay): verify both bundled strict replays load, verify, and play
    await goto("/?mode=replay");
    const firstReplay = await waitFor(`(() => {
        const rows = [...document.querySelectorAll('#replay-list .rrow')].map(r => r.dataset.file);
        const ver = document.body.dataset.replayVerified;
        const step = document.querySelector('#timeline-step')?.textContent || '';
        const err = document.body.dataset.replayError || '';
        return rows.length === 2 && ver === 'ok' && !err ? { rows, ver, step } : null;
    })()`, 20000);
    check("Public Replay viewer loads and WASM-verifies first bundled strict replay",
        !!firstReplay, JSON.stringify(firstReplay));

    // Step forward and click the second bundled strict replay in #replay-list
    await evalJs(`document.querySelector('#step-fwd').click()`);
    const stepped = await waitFor(`(() => {
        const s = document.querySelector('#timeline-step')?.textContent || '';
        return s.startsWith('Step 1 /') ? s : null;
    })()`);
    check("Public Replay viewer playback controls step the strict replay", !!stepped, stepped || "failed");

    await evalJs(`(() => {
        const rows = [...document.querySelectorAll('#replay-list .rrow')];
        if (rows[1]) rows[1].click();
    })()`);
    const secondReplay = await waitFor(`(() => {
        const sel = document.querySelector('#replay-select')?.value || '';
        const rows = [...document.querySelectorAll('#replay-list .rrow')].map(r => r.dataset.file);
        const ver = document.body.dataset.replayVerified;
        return rows[1] && sel === rows[1] && ver === 'ok' ? { file: sel, ver } : null;
    })()`, 20000);
    check("Public Replay viewer selects and WASM-verifies second bundled strict replay",
        !!secondReplay, JSON.stringify(secondReplay));

    // About panel: structured, per-replay, with the recorded game's final result and an exact link to its model
    const aboutFor = async (file) => waitFor(`(() => {
        if (document.body.dataset.replayFile !== ${JSON.stringify(file)} || document.body.dataset.replayVerified !== 'ok') return null;
        const link = document.getElementById('about-model-link');
        if (!link || link.hidden) return null;
        const q = (s) => document.querySelector(s)?.textContent.trim();
        return { title: q('#replay-meta .ab-title'), stats: [...document.querySelectorAll('#replay-meta .ab-stat')].map(s => s.innerText.replace(/\\s+/g, ' ')),
                 text: document.getElementById('replay-meta').innerText, href: link.getAttribute('href'), verify: q('#replay-verify'), model: document.body.dataset.aboutModel,
                 facts: [...document.querySelectorAll('#replay-meta .ab-fact .ab-k')].map(k => k.textContent) };
    })()`, 20000);
    const files = secondReplay ? [firstReplay.rows[0], secondReplay.file] : [];
    const abouts = [];
    for (const f of files) {
        await evalJs(`(() => { const s = document.querySelector('#replay-select'); s.value = ${JSON.stringify(f)}; s.dispatchEvent(new Event('change')); })()`);
        abouts.push(await aboutFor(f));
    }
    check("About panel: compact structure with Policy, Engine, PPO steps and a Recorded game block (score and levels prominent)",
        abouts.length === 2 && abouts.every((a) => a && a.facts.includes("Policy") && a.facts.includes("Engine") && a.facts.includes("Cumulative PPO") && /Recorded game/.test(a.text)
            && a.stats.length === 2 && /^[\d,]+ Score$/i.test(a.stats[0]) && /Levels cleared/i.test(a.stats[1]) && /Duration/.test(a.text) && /Protocol/.test(a.text) && /Episode/.test(a.text)
            && !/\[\d+(,\d+)*\]/.test(a.text) && !/ent_coef|learning rate|gamma/i.test(a.text)), JSON.stringify(abouts));
    check("About panel: the verification line is compact and the state digest is not shown", abouts.every((a) => a && a.verify === "Recording verified in WASM" && !/digest/i.test(a.text)));
    check("About panel: View in Models opens the exact associated reference model",
        abouts.every((a) => a && a.href === `/models.html?id=${encodeURIComponent(a.model)}` && a.model === "reference:strict_v2_a2_joint_auxprim_15k_50k_s1"), JSON.stringify(abouts.map((a) => a && [a.href, a.model])));
    check("About panel: selecting another replay updates the panel (different episode or protocol)", abouts.length === 2 && abouts[0] && abouts[1] && abouts[0].text !== abouts[1].text);
    if (abouts[1]) {
        await goto(abouts[1].href);
        const back = await waitFor(`(() => {
            const links = [...document.querySelectorAll('a.sf-card-link')].map(a => a.getAttribute('href')).filter(h => h && h.includes('mode=replay'));
            return document.querySelector('.sf-selected-card h2')?.textContent.trim() === 'strict_v2_a2_joint_auxprim_15k_50k_s1' && links.length >= 2 ? links : null;
        })()`, 20000);
        check("View in Models lands on the model, whose recorded replay links lead back to its replays", !!back);
    }

    // Also test opening via ?mode=replay&replay_url=... (exact link from /models.html)
    if (modelReplays && modelReplays[0]) {
        await goto(modelReplays[0]);
        const directOk = await waitFor(`(() => {
            const ver = document.body.dataset.replayVerified;
            const err = document.body.dataset.replayError || '';
            return ver === 'ok' && !err ? ver : null;
        })()`, 15000);
        const diag = directOk ? directOk : JSON.stringify(await evalJs(`({ ver: document.body.dataset.replayVerified, err: document.body.dataset.replayError, meta: document.querySelector('#replay-meta')?.textContent, loc: location.href })`));
        check("Public Replay viewer opens reference replay_url link from /models.html", !!directOk, diag);
    }
    check("Public Replay viewer zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 3. Public Discoveries (/discoveries.html)
    await goto("/discoveries.html");
    const discOk = await waitFor(`(() => {
        const txt = document.body.innerText;
        const hasCaps = /safe|pellet|abstain|qwen/i.test(txt) && txt.includes('Capability Sets') && !txt.includes('No capabilities');
        return hasCaps ? true : null;
    })()`, 12000);
    const discDiag = discOk ? "ok" : (await evalJs(`document.body.innerText.slice(0, 200)`));
    check("Public Discoveries (/discoveries.html) displays bundled capabilities", !!discOk, discDiag);
    check("Public Discoveries zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    // 4. Public Leaderboard on /?mode=replay#leaderboard-section
    await goto("/?mode=replay#leaderboard-section");
    const lbOk = await waitFor(`(() => {
        const tbl = document.querySelector('#sfv-lb-table');
        if (!tbl) return null;
        const rows = [...tbl.querySelectorAll('tbody tr')];
        return rows.length >= 3 && tbl.innerText.includes('strict_v2_a2_joint_auxprim_15k_plus100k_s1') ? rows.length : null;
    })()`, 20000);
    check("Public Leaderboard displays bundled reference models", !!lbOk, `rows=${lbOk}`);
    check("Public Leaderboard zero page errors", pageErrors.length === 0, pageErrors.join("; "));

    ws.close();
} finally {
    cleanup();
}

console.log(`\nSummary: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
