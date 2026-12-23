// Headless browser smoke test of the public-only deployment (Node 22+, zero npm packages):
//   node tests/public_browser_check.mjs <browser.exe> <base_url>        (a server started with SKILLFORGE_PUBLIC=1 or --public)
// Loads the Replays, Models and Discoveries pages and checks that each renders, throws no script error, requests nothing the public server
// refuses, has no link into the Lab (not even a hidden one), and that a leaderboard Watch button opens the replay in place.
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [browserPath, base, outFile] = process.argv.slice(2);          // outFile (optional): every line is also appended there, synchronously
if (!browserPath || !base) {
    console.error("Usage: node tests/public_browser_check.mjs <browser.exe> <base_url> [results.txt]");
    process.exit(2);
}
if (outFile) writeFileSync(outFile, "");
// with an output file nothing goes to stdout (a terminal nobody reads can block console writes); without one, stdout only
const log = (line) => { if (outFile) appendFileSync(outFile, line + "\n"); else console.log(line); };
const port = 9366;
const userDir = mkdtempSync(join(tmpdir(), "public_cdp_"));
const proc = spawn(browserPath, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`,
    `--user-data-dir=${userDir}`, "--window-size=1440,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const check = (name, ok, detail = "") => {
    log(`${ok ? "PASS" : "FAIL"}  ${name}${detail && !ok ? "  (" + detail + ")" : ""}`);
    if (!ok) failed++;
};
const cleanup = () => {
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" });
    else proc.kill();
    try { rmSync(userDir, { recursive: true, force: true }); } catch { /* ignore */ }
};
const watchdog = setTimeout(() => { log("TIMEOUT"); cleanup(); process.exit(2); }, 240000);   // kept referenced: it also keeps the process alive

const LAB_PAGE = /\/(experiments|library|runs|overview|compare|evaluation|discovery|skills|replay|capabilities)\.html/;

try {
    let targets = null;
    for (let i = 0; i < 60 && !targets; i++) {
        try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(150); }
    }
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    ws.onclose = (ev) => { log(`ERROR browser connection closed (code ${ev.code})`); cleanup(); process.exit(2); };
    let seq = 0;
    const pending = new Map(), errors = [], badResponses = [], urls = new Map();
    ws.onmessage = (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id && pending.has(m.id)) {
            const { res, rej } = pending.get(m.id);
            pending.delete(m.id);
            if (m.error) rej(new Error(m.error.message)); else res(m.result);
        }
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params?.exceptionDetails?.exception?.description || m.params?.exceptionDetails?.text);
        if (m.method === "Network.requestWillBeSent") urls.set(m.params.requestId, m.params.request.url);
        if (m.method === "Network.responseReceived" && m.params.response.status >= 400) {
            badResponses.push(`${m.params.response.status} ${new URL(m.params.response.url).pathname}`);
        }
        if (m.method === "Network.loadingFailed" && !m.params.canceled) badResponses.push(`failed ${urls.get(m.params.requestId)}`);
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
        const id = ++seq;
        pending.set(id, { res, rej });
        ws.send(JSON.stringify({ id, method, params }));
    });
    const evalJs = async (expression) => {
        // a 10 s cap per evaluation, so a busy or navigating page cannot stall the whole check
        const r = await Promise.race([send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }),
            sleep(10000).then(() => { throw new Error("evaluation timed out"); })]);
        if (r.exceptionDetails) throw new Error(r.exceptionDetails.text);
        return r.result?.value;
    };
    const waitFor = async (expr, ms = 20000) => {
        if (process.env.SF_TRACE) log("  ... " + expr.replace(/\s+/g, " ").slice(0, 70));
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            try { const v = await evalJs(expr); if (v) return v; } catch { /* page still loading */ }
            await sleep(200);
        }
        return null;
    };
    const visit = async (path) => {
        errors.length = 0; badResponses.length = 0;
        await send("Page.navigate", { url: `${base}${path}` });
        await sleep(500);
    };
    // nothing a public page asks for may be refused (/favicon.ico: the browser's own guess beside the declared favicon.svg; the Lab has none either)
    const unexpected = () => badResponses.filter((r) => r !== "404 /favicon.ico");
    const labLinks = `[...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href')).filter(h => ${LAB_PAGE}.test(h))`;
    const labLinkVisible = `(() => { const a = document.getElementById('to-workspace'); return !!a && !a.hidden && a.offsetParent !== null; })()`;
    const githubLinkOk = `(() => { const a = document.querySelector('a.sf-github-link'); return !!a && a.getAttribute('href') === 'https://github.com/rmorrisgit/SkillForge' && a.getAttribute('target') === '_blank' && (a.getAttribute('rel') || '').includes('noopener') && a.textContent.trim() === 'GitHub' && !!a.querySelector('svg'); })()`;

    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");

    // --- Replays (/) --------------------------------------------------------------------------------------------------------------
    await visit("/?mode=replay");
    const list = await waitFor(`(() => { const s = document.body.dataset.replayList; return s ? { state: s, loaded: document.body.dataset.replaysLoaded,
        rows: document.querySelectorAll('#replay-list .rrow').length, note: document.getElementById('replay-list').innerText.slice(0, 120) } : null; })()`);
    check("Replays: replay list finished loading", !!list, JSON.stringify(list));
    check("Replays: the list is either empty with the public message or has openable rows",
        !!list && ((list.state === "empty" && /No replays have been published yet/.test(list.note)) || (list.state === "ok" && list.rows > 0)),
        JSON.stringify(list));
    if (list?.state === "ok") {
        // the public page opens on the list (nothing autoplays without ?replay=): choose the first replay
        await evalJs(`document.querySelector('#replay-list .rrow')?.click()`);
        const verified = await waitFor(`document.body.dataset.replayVerified`, 30000);
        check("Replays: the first replay loads and verifies in the WASM engine", verified === "ok", String(verified));
    }
    const lb = await waitFor(`(() => { const t = document.querySelector('#leaderboard-section'); if (!t) return null;
        const rows = t.querySelectorAll('tbody tr').length, empty = /No |no /.test(t.innerText); return rows || empty ? { rows } : null; })()`, 25000);
    check("Replays: leaderboard rendered", !!lb, JSON.stringify(lb));
    for (const view of ["sfv-lb-tab-agg", "sfv-lb-tab-games"]) {
        await evalJs(`document.getElementById('${view}')?.click()`);
        await sleep(600);
        const links = await evalJs(labLinks);
        check(`Replays: leaderboard (${view}) has no link into the Lab`, links.length === 0, JSON.stringify(links));
        const watchTargets = await evalJs(`[...document.querySelectorAll('#leaderboard-section .lb-watch-btn')].length`);
        log(`      ${view}: ${watchTargets} Watch button(s)`);
    }
    // a Watch button must open in the viewer, never navigate to a Lab page
    const before = await evalJs("location.pathname");
    await evalJs(`document.querySelector('#leaderboard-section .lb-watch-btn')?.click()`);
    await sleep(1200);
    check("Replays: a Watch click stays on the Replays page", (await evalJs("location.pathname")) === before);
    const catalogue = (await (await fetch(`${base}/api/library`)).json()).entries;
    const recordings = catalogue.flatMap(m => (m.replays || []).map(r => ({
        ...r, owner: m.id, name: m.name, display_name: m.display_name || m.name,
        objective: m.objective, ownerClassification: m.classification,
    })));
    const ids = recordings.map(r => r.recording_id);
    const sidebarIds = await evalJs(`[...document.querySelectorAll('#replay-list .rrow')].map(r=>r.dataset.recordingId)`);
    check("Replays: every catalogue recording has a unique sidebar entry", ids.length === new Set(ids).size && ids.every(id => sidebarIds.includes(id)), `${ids.length} recordings; ${sidebarIds.length} sidebar entries`);
    const ranked = [];
    do {
        ranked.push(...await evalJs(`[...document.querySelectorAll('#sfv-lb-table tbody tr[data-recording-id]')].map(r=>({id:r.dataset.recordingId,score:Number(r.querySelector('.lb-score-hi').innerText.replace(/,/g,''))}))`));
    } while (await evalJs(`(() => { const b=document.getElementById('sfv-lb-next'); if(b.disabled || document.getElementById('sfv-lb-pager').hidden)return false; b.click(); return true; })()`));
    check("Replays: leaderboard has one row per recording with its actual score", ranked.length === ids.length && new Set(ranked.map(r=>r.id)).size === ids.length && recordings.every(r=>ranked.some(x=>x.id===r.recording_id && x.score===r.outcome.score)));
    const scoreOrder = ranked.every((r,i)=>i===0 || ranked[i-1].score>=r.score);
    check("Replays: individual replay score sorting is descending across pages", scoreOrder);
    await evalJs(`document.getElementById('sfv-lb-prev').click()`);
    const selectFilter = async (id, value) => evalJs(`(() => { const s=document.getElementById(${JSON.stringify(id)}); s.value=${JSON.stringify(value)}; s.dispatchEvent(new Event('change')); return true; })()`);
    for (const [filter, value, expected] of [
        ["sfv-lb-suite", recordings[0]?.suite, r=>r.suite],
        ["sfv-lb-type", "standard", r=>r.ownerClassification?.variant],
        ["sfv-lb-objective", recordings[0]?.objective, r=>r.objective],
    ]) {
        if (!value) continue;
        await selectFilter(filter, value);
        const actual = [];
        do { actual.push(...await evalJs(`[...document.querySelectorAll('#sfv-lb-table tbody tr[data-recording-id]')].map(r=>r.dataset.recordingId)`)); }
        while (await evalJs(`(() => { const b=document.getElementById('sfv-lb-next'); if(b.disabled || document.getElementById('sfv-lb-pager').hidden)return false; b.click(); return true; })()`));
        const wanted = recordings.filter(r=>expected(r)===value).map(r=>r.recording_id);
        check(`Replays: ${filter} filters recording identities`, actual.length===wanted.length && wanted.every(id=>actual.includes(id)));
        await selectFilter(filter, "");
    }
    const selectReplay = async id => {
        await evalJs(`[...document.querySelectorAll('#replay-list .rrow')].find(r=>r.dataset.recordingId===${JSON.stringify(id)})?.click()`);
        return waitFor(`document.body.dataset.loadedRecordingId===${JSON.stringify(id)} && document.body.dataset.playbackState!=='loading' && document.body.dataset.replayVerified==='ok'`);
    };
    for (const r of recordings) {
        const loaded = await selectReplay(r.recording_id);
        const selected = await evalJs(`[...document.querySelectorAll('#replay-list .rrow[aria-selected=true]')].map(r=>r.dataset.recordingId)`);
        const about = await evalJs(`document.getElementById('replay-meta').innerText`);
        const modelHref = await evalJs(`document.querySelector('#replay-meta a[href^="/models.html?id="]')?.getAttribute('href') || ""`);
        const expectedHref = `/models.html?id=${encodeURIComponent(r.owner)}`;
        const ending = r.outcome.termination_reason === 'time_limit' ? 'Step limit reached' : r.outcome.termination_reason === 'game_over' ? 'Game over' : null;
        check(`Replays: independently verified ${r.owner}/${r.file}`,
            !!loaded && selected.length === 1 && selected[0] === r.recording_id &&
            about.includes(r.display_name) && modelHref === expectedHref && (!ending || about.includes(ending)),
            `display=${r.display_name} href=${modelHref}`);
        await evalJs(`document.getElementById('act-mode-rewards').click()`);
        const ready = await waitFor(`['Recorded', 'Reconstructed'].includes(document.getElementById('act-rew-scale').textContent) && document.getElementById('act-rew-obj').textContent===${JSON.stringify(r.objective)}`);
        await evalJs(`(() => { const t=document.getElementById('timeline'); t.value=t.max; t.dispatchEvent(new Event('input')); })()`);
        const rawTotal = await evalJs(`document.getElementById('act-rew-total').textContent`);
        const rewardRows = await evalJs(`document.getElementById('act-rows').children.length`);
        check(`Replays: complete public reward telemetry ${r.owner}/${r.file}`, !!ready && Number.isFinite(Number(rawTotal.replace(/[+,]/g, ''))) && rewardRows>0, rawTotal);
        await evalJs(`document.getElementById('act-mode-moves').click()`);
    }
    const collisions = recordings.filter(r=>recordings.filter(s=>s.file===r.file).length>1);
    for (const r of collisions) {
        await evalJs(`(() => { const s=document.getElementById('sfv-lb-search'); s.value=${JSON.stringify(r.name)}; s.dispatchEvent(new Event('input')); })()`);
        await evalJs(`[...document.querySelectorAll('#sfv-lb-table tbody tr')].find(x=>x.dataset.recordingId===${JSON.stringify(r.recording_id)})?.querySelector('button')?.click()`);
        const loaded = await waitFor(`document.body.dataset.loadedRecordingId===${JSON.stringify(r.recording_id)} && document.body.dataset.playbackState!=='loading'`);
        const active = await evalJs(`[...document.querySelectorAll('#sfv-lb-table .lb-active')].map(x=>x.dataset.recordingId)`);
        check(`Replays: collision-safe leaderboard Watch ${r.owner}`, !!loaded && active.length===1 && active[0]===r.recording_id);
    }
    await evalJs(`(() => { const s=document.getElementById('sfv-lb-search'); s.value=''; s.dispatchEvent(new Event('input')); })()`);
    if (ids.length > 1) {
        // Force the first fetch to finish after the second request. The newer selection must win.
        const [first, second] = ids;
        await evalJs(`(() => { const orig = window.fetch; window.fetch = async (...args) => { const response = await orig(...args); if (args[0]===${JSON.stringify(first)}) await new Promise(r=>setTimeout(r,1500)); return response; }; })()`);
        await evalJs(`[...document.querySelectorAll('#replay-list .rrow')].find(r=>r.dataset.recordingId===${JSON.stringify(first)})?.click()`);
        const newer = await selectReplay(second);
        await sleep(1800);
        check("Replays: late response cannot replace a newer selection", !!newer && (await evalJs("document.body.dataset.loadedRecordingId")) === second);
        await evalJs(`document.getElementById('play').click()`);
        check("Replays: playing state follows viewer", await waitFor(`document.body.dataset.playbackState==='playing'`));
        await evalJs(`document.getElementById('play').click()`);
        check("Replays: paused state follows viewer", await waitFor(`document.body.dataset.playbackState==='paused'`));
        await evalJs(`(() => { const t=document.getElementById('timeline'); t.value=t.max; t.dispatchEvent(new Event('input')); })()`);
        check("Replays: final seek shows completed state", await waitFor(`document.body.dataset.playbackState==='completed'`));
        await evalJs(`(() => { const t=document.getElementById('timeline'); t.value=Math.floor(Number(t.max)/2); t.dispatchEvent(new Event('input')); })()`);
        await sleep(200);
        const canScroll = await evalJs(`(() => { const f=document.getElementById('act-feed'); return f.scrollHeight>f.clientHeight+30; })()`);
        if (canScroll) {
            await evalJs(`(() => { const f=document.getElementById('act-feed'); f.scrollTop=0; f.dispatchEvent(new Event('scroll')); })()`);
            const shown = await waitFor(`!document.getElementById('act-latest').hidden`);
            await evalJs(`document.getElementById('act-latest').click()`);
            check("Replays: Jump to Latest returns the Activity feed to its bottom", !!shown && await waitFor(`(() => { const f=document.getElementById('act-feed'); return document.getElementById('act-latest').hidden && f.scrollHeight-f.scrollTop-f.clientHeight<30; })()`));
        }
        const hybrid = recordings.find(r=>r.classification?.policy==='hybrid'), standard = recordings.find(r=>r.classification?.policy==='standard');
        if (hybrid && standard) {
            await selectReplay(hybrid.recording_id);
            const hybridInfo = await evalJs(`document.body.dataset.activity`);
            await selectReplay(standard.recording_id);
            const standardInfo = await evalJs(`document.body.dataset.activity`);
            const about = await evalJs(`document.getElementById('replay-meta').innerText`);
            check("Replays: switching from Hybrid to Standard clears hybrid Activity state", hybridInfo==='hybrid' && standardInfo==='ok');
            check("Replays: verified owning model resolves legacy Standard PPO policy", about.includes('Standard PPO') && !about.includes('(inferred)'));
        }
    }
    await evalJs(`document.getElementById('sfv-lb-tab-agg').click();`);
    // Verify Aggregate Evaluations active-row highlighting, playback badge/button state, tooltip accuracy, metadata stacking, and Combined label
    await evalJs(`(() => { const s=document.getElementById('sfv-lb-suite'); s.value='det_noop30'; s.dispatchEvent(new Event('change')); })()`);
    const det50k = recordings.find(r => r.owner === "reference:strict_v2_a2_joint_auxprim_15k_50k_s1" && r.suite === "det_noop30");
    if (det50k) {
        await selectReplay(det50k.recording_id);
        const agg50k = await evalJs(`(() => {
            const tr = document.querySelector('#sfv-lb-table tbody tr[data-recording-id=${JSON.stringify(det50k.recording_id)}]');
            if (!tr) return null;
            const btn = tr.querySelector('.lb-watch-btn');
            const pol = tr.querySelector('.lb-pol')?.getBoundingClientRect();
            const meta = tr.querySelector('.lb-meta-txt')?.getBoundingClientRect();
            return {
                active: tr.classList.contains('lb-active'),
                tag: tr.querySelector('.lb-playing-tag')?.textContent || '',
                btnText: btn?.textContent || '',
                btnActive: !!btn?.classList.contains('active'),
                tip: btn?.getAttribute('title') || '',
                metaTxt: tr.querySelector('.lb-meta-txt')?.textContent || '',
                stacked: !!(pol && meta && meta.top >= pol.bottom - 1),
            };
        })()`);
        check("Replays: aggregate row highlights active replay with playback badge and Play button",
            !!agg50k && agg50k.active && agg50k.tag === "LOADED" && agg50k.btnText === "Play" && agg50k.btnActive, JSON.stringify(agg50k));
        check("Replays: aggregate Watch tooltip shows recorded score vs suite best without unreliable rank",
            !!agg50k && agg50k.tip === "Game 1 of 30 · Score 19,530 · Suite best 25,250", agg50k?.tip);
        check("Replays: leaderboard stacks secondary metadata beneath policy type and displays Combined",
            !!agg50k && agg50k.stacked && agg50k.metaTxt.includes("Combined") && !agg50k.metaTxt.includes("profile_combined"), JSON.stringify(agg50k));
    }
    await evalJs(`(() => { const s=document.getElementById('sfv-lb-suite'); s.value='sto_fixed'; s.dispatchEvent(new Event('change')); })()`);
    const stoPipe = recordings.find(r => r.owner === "reference:strict_pipeline_reference_s1" && r.suite === "sto_fixed");
    if (stoPipe) {
        const tip = await evalJs(`document.querySelector('#sfv-lb-table tbody tr[data-recording-id=${JSON.stringify(stoPipe.recording_id)}] .lb-watch-btn')?.getAttribute('title') || ''`);
        check("Replays: aggregate Watch tooltip shows game, rank, and score when recording matches suite best",
            tip === "Game 22 of 30 · Rank 1 by score · Score 25,840", tip);
    }
    const hasDetFixed = await evalJs(`[...document.getElementById('sfv-lb-suite').options].some(o=>o.value==='det_fixed')`);
    if (hasDetFixed) {
        await evalJs(`(() => { const s=document.getElementById('sfv-lb-suite'); s.value='det_fixed'; s.dispatchEvent(new Event('change')); })()`);
        const noMatching = await evalJs(`[...document.querySelectorAll('#sfv-lb-table tbody tr')].every(r=>!r.querySelector('.lb-watch-btn') && r.innerText.includes('No matching replay'))`);
        if (!recordings.some(r => r.suite === 'det_fixed')) check("Replays: aggregate suite without a recording has no Watch fallback", noMatching);
    }
    check("Replays: minimal GitHub repository link is present", !!(await evalJs(githubLinkOk)));
    await send("Emulation.setDeviceMetricsOverride", { width: 960, height: 900, deviceScaleFactor: 1, mobile: false });
    await sleep(150);
    const twoCol = await evalJs(`(() => {
        const replays = document.getElementById('replays').getBoundingClientRect();
        const about = document.getElementById('about-panel').getBoundingClientRect();
        const right = document.getElementById('right-col').getBoundingClientRect();
        const stage = document.getElementById('stage').getBoundingClientRect();
        const main = document.getElementById('main').getBoundingClientRect();
        const lb = document.getElementById('leaderboard-section').getBoundingClientRect();
        const leftPct = Math.round((about.width / (about.width + stage.width)) * 100);
        const rightPct = Math.round((stage.width / (about.width + stage.width)) * 100);
        return {
            overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
            leftPct, rightPct,
            topAligned: Math.abs(replays.top - stage.top) <= 2,
            rightUnderAbout: right.top >= about.bottom && Math.abs(right.left - about.left) <= 2,
            lbFullWidth: Math.abs(lb.width - main.width) <= 2 && lb.top >= main.bottom,
        };
    })()`);
    await send("Emulation.clearDeviceMetricsOverride");
    check("Replays: two-column responsive layout (960px) preserves proportions and alignment",
        !!twoCol && twoCol.overflow === 0 && twoCol.leftPct >= 35 && twoCol.leftPct <= 40 &&
        twoCol.rightPct >= 60 && twoCol.rightPct <= 65 && twoCol.topAligned && twoCol.rightUnderAbout && twoCol.lbFullWidth,
        JSON.stringify(twoCol));
    check("Replays: no visible Lab link", !(await evalJs(labLinkVisible)));
    check("Replays: no script errors", errors.length === 0, errors.join(" | "));
    check("Replays: no refused or failed requests", unexpected().length === 0, unexpected().join(", "));

    // --- Models -------------------------------------------------------------------------------------------------------------------
    await visit("/models.html");
    const models = await waitFor(`(() => { const n = document.querySelectorAll('#sf-model-list > *').length;
        const title = document.querySelector('.sf-model-detail-title')?.textContent; return n && title ? { n, title } : null; })()`);
    check("Models: model list and selected model render", !!models, JSON.stringify(models));
    await evalJs(`document.getElementById('sf-view-reward-objectives')?.click()`);
    const modal = await waitFor(`document.querySelectorAll('#sf-ro-modal .sf-ro-table tbody tr').length`);
    check("Models: Reward Objectives modal loads its table", modal > 0, String(modal));
    await evalJs(`document.querySelector('.sf-ro-close')?.click()`);
    await evalJs(`document.querySelector('.sf-model-tabs [data-tab="charts"]')?.click()`);
    const charts = await waitFor(`document.querySelectorAll('canvas').length`, 20000);
    check("Models: Training charts tab draws charts (Chart.js served)", charts > 0, String(charts));
    check("Models: minimal GitHub repository link is present", !!(await evalJs(githubLinkOk)));
    check("Models: no link into the Lab", (await evalJs(labLinks)).length === 0);
    check("Models: no visible Lab link", !(await evalJs(labLinkVisible)));
    check("Models: no script errors", errors.length === 0, errors.join(" | "));
    check("Models: no refused or failed requests", unexpected().length === 0, unexpected().join(", "));

    for (const owner of catalogue.filter(m => m.replays?.length)) {
        await visit(`/models.html?id=${encodeURIComponent(owner.id)}`);
        const links = await waitFor(`(() => { const a=[...document.querySelectorAll('a[href*="replay_url="], a[href*="?mode=replay&replay="]')]; return a.length ? a.map(x=>x.href) : null; })()`);
        const matched = owner.replays.every(r => links?.some(link => { const q=new URL(link).searchParams; return q.get('replay_url')===r.recording_id || (r.recording_id.startsWith('/replays/') && q.get('replay')===r.file); }));
        check(`Models: exact recording links for ${owner.id}`, matched);
    }
    const linked = recordings.find(r => r.recording_id.startsWith('/api/'));
    if (linked) {
        await visit(`/?mode=replay&replay_url=${encodeURIComponent(linked.recording_id)}`);
        const ready = await waitFor(`document.body.dataset.loadedRecordingId===${JSON.stringify(linked.recording_id)} && document.body.dataset.playbackState==='loaded'`);
        const selected = await evalJs(`document.querySelector('#replay-list .rrow[aria-selected=true]')?.dataset.recordingId`);
        check("Models: direct replay link selects the same sidebar recording", !!ready && selected === linked.recording_id);
    }

    // --- Discoveries --------------------------------------------------------------------------------------------------------------
    await visit("/discoveries.html");
    const disc = await waitFor(`(() => { const n = document.querySelectorAll('.sf-icon-slot').length; return n ? { n } : null; })()`);
    check("Discoveries: capability icons render", !!disc, JSON.stringify(disc));
    await evalJs(`document.querySelector('.sf-icon-slot')?.click()`);
    const detail = await waitFor(`/Download \\.py/.test(document.body.innerText)`, 15000);
    check("Discoveries: a capability's detail and source load", !!detail);
    check("Discoveries: minimal GitHub repository link is present", !!(await evalJs(githubLinkOk)));
    check("Discoveries: no link into the Lab", (await evalJs(labLinks)).length === 0);
    check("Discoveries: no visible Lab link", !(await evalJs(labLinkVisible)));
    check("Discoveries: no script errors", errors.length === 0, errors.join(" | "));
    check("Discoveries: no refused or failed requests", unexpected().length === 0, unexpected().join(", "));

    // --- Splash entrance loading transition & stylesheet failure recovery ---------------------------------------------------------
    await evalJs(`sessionStorage.clear()`);
    await visit("/");
    const splashReady = await waitFor(`document.body.dataset.viewerMode === 'landing' && !document.getElementById('landing-screen').hidden`);
    check("Splash: renders with minimal GitHub link", !!splashReady && !!(await evalJs(githubLinkOk)));
    const enterCheck = await evalJs(`(async () => {
        const btn = document.getElementById('enter-prompt');
        const bar = btn.querySelector('.enter-prompt-progress');
        const before = btn.getBoundingClientRect();
        let libCalls = 0, releaseLib;
        const origFetch = window.fetch.bind(window);
        window.fetch = (input, init) => {
            const url = typeof input === 'string' ? input : input?.url || '';
            if (url.includes('/api/library')) {
                libCalls += 1;
                return new Promise((res) => { releaseLib = () => res(origFetch(input, init)); });
            }
            return origFetch(input, init);
        };
        btn.click(); btn.click();
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
        await new Promise((r) => setTimeout(r, 50));
        const during = btn.getBoundingClientRect();
        const mid = {
            disabled: btn.disabled, loading: btn.classList.contains('is-loading'),
            busy: btn.getAttribute('aria-busy'), barShown: !bar.hidden, libCalls,
            dx: Math.round((during.x - before.x) * 10) / 10, dy: Math.round((during.y - before.y) * 10) / 10,
            dw: Math.round((during.width - before.width) * 10) / 10, dh: Math.round((during.height - before.height) * 10) / 10,
        };
        if (releaseLib) releaseLib();
        window.fetch = origFetch;
        for (let i = 0; i < 40; i++) {
            await new Promise((r) => setTimeout(r, 100));
            if (document.getElementById('landing-screen').hidden) break;
        }
        return { mid, transitioned: document.getElementById('landing-screen').hidden && !document.getElementById('viewer-shell').hidden && !btn.disabled };
    })()`);
    check("Splash: ENTER transitions in place to loading bar, blocks repeat activation, and enters Replays",
        !!enterCheck && enterCheck.mid.disabled && enterCheck.mid.loading && enterCheck.mid.busy === "true" &&
        enterCheck.mid.barShown && enterCheck.mid.libCalls === 1 &&
        enterCheck.mid.dx === 0 && enterCheck.mid.dy === 0 && enterCheck.mid.dw === 0 && enterCheck.mid.dh === 0 &&
        enterCheck.transitioned, JSON.stringify(enterCheck));

    // Simulate stylesheet failure before ENTER (pre-init error) and verify recoverable Retry state
    await send("Network.setBlockedURLs", { urls: ["*/viewer.css"] });
    await evalJs(`sessionStorage.clear()`);
    await visit("/");
    await waitFor(`document.body.dataset.viewerMode === 'landing' && document.getElementById('sf-css-viewer')?.dataset.sfCssState === 'error'`, 10000);
    await evalJs(`document.getElementById('enter-prompt')?.click()`);
    const errShown = await waitFor(`(() => { const e = document.getElementById('landing-error'); return e && !e.hidden && !!e.querySelector('.landing-retry-btn'); })()`, 10000);
    const failedState = await evalJs(`({ state: document.getElementById('sf-css-viewer')?.dataset.sfCssState, stillOnLanding: !document.getElementById('landing-screen').hidden, btnEnabled: !document.getElementById('enter-prompt').disabled })`);
    check("Splash: failed dashboard stylesheet surfaces recoverable error without marking loaded",
        !!errShown && failedState?.state === "error" && failedState.stillOnLanding && failedState.btnEnabled, JSON.stringify(failedState));
    await send("Network.setBlockedURLs", { urls: [] });
    await evalJs(`document.querySelector('#landing-error .landing-retry-btn')?.click()`);
    const recovered = await waitFor(`document.getElementById('landing-screen').hidden && !document.getElementById('viewer-shell').hidden && document.getElementById('sf-css-viewer')?.dataset.sfCssState === 'loaded'`, 15000);
    check("Splash: Retry recovers cleanly after stylesheet failure", !!recovered);

    // --- a Lab page is not there --------------------------------------------------------------------------------------------------
    await visit("/experiments.html");
    check("Lab page /experiments.html is not served", badResponses.includes("404 /experiments.html"), badResponses.join(", "));
} catch (e) {
    log("ERROR " + (e.stack || e));
    failed++;
} finally {
    cleanup();
}
log(failed ? `\n${failed} check(s) failed` : "\nall checks passed");
clearTimeout(watchdog);
process.exit(failed ? 1 : 0);
