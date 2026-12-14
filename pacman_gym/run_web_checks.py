"""Full suite: build native + WASM core, scan builds for arcade data, serve the browser demo and load it
in a headless browser (baseline mode; replay mode with the bundled list in web/replays/, which may be empty, a served
list holding a generated test replay, and opened files: valid, tampered and invalid; each playable replay is played
to a matching end),
run baseline games in WASM, native/WASM parity, the Gymnasium checks and the C validator.
Needs Node. The browser check is optional: it is skipped (not failed) if no Edge or Chrome is found.
Output: pacman_gym/web_check_results.txt, ending with a PASS/FAIL/SKIP summary.
Exit code: 0 if every required check passed, 1 if any failed."""
import glob, os, re, shutil, subprocess, sys, tempfile, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(HERE, "web")
PY = os.path.join(ROOT, ".venv", "Scripts", "python")
LOG = os.path.join(HERE, "web_check_results.txt")
out = open(LOG, "w")
log = lambda s: (out.write(s + "\n"), out.flush())
results = []  # (name, "PASS" | "FAIL" | "SKIP", detail)


def sh(cmd, **kw):
    shown = ' '.join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd))[:160]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"$ {shown}  ERROR {e}")
        return None
    log(f"$ {shown}  rc={r.returncode}\n{r.stdout.strip()}\n{r.stderr.strip()[-2500:]}")
    return r


def record(name, problems):
    results.append((name, "FAIL" if problems else "PASS", "; ".join(problems)))


def skip(name, reason):
    results.append((name, "SKIP", reason))


def rc_problems(r):
    if r is None:
        return ["did not run"]
    return [] if r.returncode == 0 else [f"exit code {r.returncode}"]


def need(r, *texts):
    """exit code 0 and every text present in stdout"""
    p = rc_problems(r)
    return p + ([f"missing '{t}'" for t in texts if t not in r.stdout] if r is not None else [])


def check_problems(r):
    """pacman_gym.check exits 0 even when its agents report errors, so its output is checked too."""
    p = need(r, "check_env: passed", "check_env (gym.make): passed", "deterministic: True", "instances independent: True")
    if r is None:
        return p
    for agent in ("random", "baseline"):
        line = next((l for l in r.stdout.splitlines() if l.startswith(agent + " ")), None)
        if line is None:
            p.append(f"no {agent} agent result")
        elif "errors=0" not in line.split() or "all_terminated=True" not in line.split():
            p.append(f"{agent} agent: {line.split('steps/s)')[-1].strip()}")
    return p


def validator_problems(r):
    p = need(r, "fixed deterministic: yes")
    if r is None:
        return p
    lines = [l for l in r.stdout.splitlines() if l.split()[:1] in (["fixed"], ["fixed2"], ["bfs"]) and "hash=" in l]
    if len(lines) != 3:
        p.append("expected fixed, fixed2 and bfs results")
    return p + [f"{l.split()[0]} run reported errors" for l in lines if "errors=0" not in l.split()]


def browser_problems(r):
    p = need(r, "page errors: none")
    if r is None:
        return p
    best = [int(b) for b in re.findall(r"HUD.*\bbest (\d+)", r.stdout)]
    if len(best) != 3:
        p.append("expected 3 HUD readings")
    elif not best[-1] > best[0]:
        p.append(f"score did not increase (best {best[0]} -> {best[-1]})")
    return p


def activity_replays():
    """Replays for activity_check.mjs. Bundled replays (web/replays/index.json) are checked as shipped, so no arguments are passed. A
    repository without bundled replays (a fresh team checkout) checks generated test replays instead: the same fixtures the browser
    check uses (skillforge.check.write_web_fixtures), two recorded games with telemetry (the check builds its no-telemetry and hybrid variants itself)."""
    import json
    if json.load(open(os.path.join(WEB, "replays", "index.json"), encoding="utf-8")).get("replays"):
        return []
    fixtures = tempfile.mkdtemp(prefix="pm_activity_fixtures_")
    r = sh([PY, "-c", f"from skillforge.check import write_web_fixtures; write_web_fixtures(r'{fixtures}')"])
    if r is None or r.returncode != 0:
        raise RuntimeError("could not write replay fixtures for the activity check")
    return [os.path.join(fixtures, f) for f in ("listed.json", "upload.json")]


def activity_problems(r):
    p = need(r)
    if r is not None:
        p += [l for l in r.stdout.splitlines() if l.startswith("FAIL")][:5]
        if not re.search(r"^PASS: \d+ checks passed, 0 failed", r.stdout, re.M):
            p.append("no all-passed summary")
    return p
def replay_playback_problems(r):
    """Replay mode: every bundled replay in web/replays/index.json (if any; otherwise the page must say there are
    none), the listed test fixture and the uploaded fixture verified and played to a matching end twice (from the
    start, and after seeking to the middle) with telemetry shown; the tampered upload fails verification; the
    invalid upload is rejected with a message while the previous replay stays loaded."""
    import json
    p = need(r, "page errors: none")
    if r is None:
        return p
    lines = r.stdout.splitlines()
    line = lambda prefix: next((l for l in lines if l.startswith(prefix)), None)

    def played(label, f, training):
        """training: regex the training-hyperparameter line shown under the selector must match"""
        l = line(f"{label} {f}:")
        if l is None:
            p.append(f"{label} {f}: not played")
            return
        if "recording verified=ok" not in l or "playback end=match" not in l or not re.search(r"after seek to \d+=match", l) \
                or not re.search(r"telemetry bars=[1-9]", l):
            p.append(f"{label} {f}: {l.split(':', 1)[1].strip()}")
        t = lines[lines.index(l) + 1].strip() if lines.index(l) + 1 < len(lines) else ""
        if not re.search(training, t):
            p.append(f"{label} {f}: training metadata line: {t}")

    # bundled replays carry source.training from their run config; the fixtures have none (older-file fallback)
    recorded = r"^training: objective \w+ \| ent_coef [\d.e-]+ \| gamma [\d.]+ \| learning rate [\d.e-]+ \| life-loss penalty -?[\d.]+ \| mask \w+ \| seed \d+ \| "
    fallback = r"^training: .*not recorded in this file$"
    bundled = [e["file"] for e in json.load(open(os.path.join(WEB, "replays", "index.json")))["replays"]]
    for f in bundled:
        played("replay", f, recorded)
    b = line("bundled replays:")
    if b is None or (not bundled and ("list=empty" not in b or "No replays yet" not in b)):
        p.append(f"bundled list: {b}")
    land = line("landing:") or ""
    if "ok=true" not in land or "entered=true" not in land:
        p.append(f"landing screen: {land}")
    lay = line("layout:") or ""
    widths = re.findall(r"(\d+)px: scrollWidth=(\d+) clientWidth=(\d+)", lay)
    if len(widths) != 2 or any(int(sw) > int(cw) for _, sw, cw in widths):
        p.append(f"horizontal overflow or no layout measurement: {lay}")
    if bundled:
        m = re.search(r"max label length=(\d+) meta lines=(\d+)", lay)
        if not m or int(m.group(1)) > 40 or int(m.group(2)) < 4:
            p.append(f"selector labels too long or metadata incomplete: {lay}")
    if "list=ok, 1 played" not in (line("fixture list:") or ""):
        p.append(f"fixture list: {line('fixture list:')}")
    played("replay", "listed.json", fallback)
    played("upload", "upload.json", fallback)
    if "recording verified=fail" not in (line("upload tampered.json:") or ""):
        p.append(f"tampered upload: {line('upload tampered.json:')}")
    # the Activity panel, exercised on every replay played above, on a synthetic hybrid replay and on one without telemetry
    act = [l for l in lines if l.startswith("activity ")]
    for l in act:
        if "failed=[]" not in l:
            p.append(l[:600])
    want = [f"activity replay {f}:" for f in bundled] + ["activity replay listed.json:", "activity upload upload.json:", "activity hybrid hybrid.json:", "activity no-telemetry plain.json:"]
    if bundled:
        want.append("activity layout:")
    p += [f"no activity result: {w}" for w in want if not any(l.startswith(w) for l in act)]
    inv = line("upload invalid.json:") or ""
    if "rejected=true" not in inv or "still loaded=tampered.json" not in inv or "cannot open replay" not in inv:
        p.append(f"invalid upload: {inv}")
    return p


def make_fixture_site(base):
    """A copy of the demo page with a replay list holding test fixtures (served on port 8002).
    Returns (fixture directory, site directory)."""
    import json
    fixtures = os.path.join(base, "fixtures")
    site = os.path.join(base, "site")
    r = sh([PY, "-c", f"from skillforge.check import write_web_fixtures; write_web_fixtures(r'{fixtures}')"])
    if r is None or r.returncode != 0:
        raise RuntimeError("could not write replay fixtures")
    os.makedirs(os.path.join(site, "replays"))
    for f in ("index.html", "viewer.mjs", "viewer.css", "pacman_wasm.js", "pacman_core.wasm", "replay.mjs", "activity.mjs", "leaderboard.mjs"):
        shutil.copy2(os.path.join(WEB, f), os.path.join(site, f))
    strict_wasm = os.path.join(WEB, "pacman_core_strict.wasm")
    if os.path.exists(strict_wasm):
        shutil.copy2(strict_wasm, os.path.join(site, "pacman_core_strict.wasm"))
    fixture_entries = []
    for fname, title in (("listed.json", "Listed test fixture"), ("upload.json", "Second valid fixture"),
                         ("tampered.json", "Tampered fixture"), ("invalid.json", "Invalid fixture"),
                         ("hybrid.json", "Hybrid fixture"), ("plain.json", "No-telemetry fixture")):
        src = os.path.join(fixtures, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(site, "replays", fname))
            fixture_entries.append({"file": fname, "title": title})
    with open(os.path.join(site, "replays", "index.json"), "w") as fh:
        json.dump({"format": "skillforge-replay-index/1", "replays": fixture_entries}, fh)
    return fixtures, site


def wasm_baseline_problems(r):
    p = rc_problems(r)
    if r is None:
        return p
    scores = [int(s) for s in re.findall(r"wasm baseline game \d+: .*score=(\d+)", r.stdout)]
    if len(scores) != 3 or min(scores) <= 0:
        p.append(f"expected 3 games with a positive score, got {scores}")
    return p


def find_browser():
    for p in [shutil.which(n) for n in ("msedge", "chrome", "chromium", "google-chrome")] + \
             glob.glob(r"C:\Program Files*\Microsoft\Edge\Application\msedge.exe") + \
             glob.glob(r"C:\Program Files*\Google\Chrome\Application\chrome.exe"):
        if p and os.path.exists(p):
            return p
    return None


def finish():
    log("summary:")
    for name, status, detail in results:
        line = f"  {status}  {name}" + (f"  ({detail})" if detail else "")
        log(line); print(line)
    n = {s: sum(r[1] == s for r in results) for s in ("PASS", "FAIL", "SKIP")}
    verdict = f"{'FAILED' if n['FAIL'] else 'PASSED'}: {n['PASS']} passed, {n['FAIL']} failed, {n['SKIP']} skipped"
    log(verdict); log("done")
    print(f"{verdict}  (log: {os.path.relpath(LOG, ROOT)})")
    sys.exit(1 if n["FAIL"] else 0)


def main():
    # 1. builds
    builds = rc_problems(sh([PY, "-c", "from pacman_gym.build import build, build_wasm; print(build()); print(build_wasm())"]))
    record("native and WASM builds", builds)
    if builds:  # never test stale binaries; check and the C validator below still run (they build their own)
        for name in ("WASM module loads in Node", "arcade-data scan", "demo files served", "browser demo",
                     "browser replay playback", "WASM baseline games", "native vs WASM parity"):
            record(name, ["not run: build failed"])
    else:
        web_checks()
    record("pacman_gym.check", check_problems(sh([PY, "-m", "pacman_gym.check"])))
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "bench", ".zig"))
    build = rc_problems(sh([sys.executable, "-m", "ziglang", "cc", "-O2", "-Ipacman.c/sokol", "bench/validate_pacman_c.c", "-o", "bench/validate-O2.exe"], env=env))
    record("C validator build", build)
    if build:
        record("C validator", ["not run: build failed"])  # never run a stale binary
    else:
        record("C validator", validator_problems(sh([os.path.join(ROOT, "bench", "validate-O2.exe")])))


def web_checks():
    record("WASM module loads in Node", rc_problems(sh(["node", "-e", "const m=new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));"
        "console.log('imports:',JSON.stringify(WebAssembly.Module.imports(m).map(i=>i.module+'.'+i.name)));"
        "console.log('exports:',JSON.stringify(WebAssembly.Module.exports(m).map(e=>e.name)));",
        os.path.join(WEB, "pacman_core.wasm")])))

    # the Activity log (decisions, events, skills) on the WASM engine: bundled replays, a synthetic hybrid fixture, missing and corrupt telemetry
    record("activity log (Node)", activity_problems(sh(["node", os.path.join(WEB, "activity_check.mjs"), *activity_replays()])))
    # 2. which embedded arcade data arrays are in the builds
    record("arcade-data scan", rc_problems(sh([PY, "-m", "pacman_gym.scan_arcade_data"])))

    # 3. serve web/, fetch what the demo loads, and run the demo in a headless browser
    srv = subprocess.Popen([sys.executable, "-m", "pacman_gym.serve", "--port", "8001", "--directory", WEB], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    try:
        served = []
        # browsers refuse ES modules not served as JavaScript (http.server's OS-derived types can say text/plain)
        expected = {"pacman_wasm.js": "javascript", "replay.mjs": "javascript", "activity.mjs": "javascript", "leaderboard.mjs": "javascript",
                    "viewer.mjs": "javascript", "viewer.css": "text/css", "pacman_core.wasm": "application/wasm", "replays/index.json": "json"}
        for f in ("index.html", "viewer.mjs", "viewer.css", "pacman_wasm.js", "pacman_core.wasm", "replay.mjs", "activity.mjs", "leaderboard.mjs", "replays/index.json"):
            try:
                r = urllib.request.urlopen("http://127.0.0.1:8001/" + f, timeout=10)
                ctype = r.headers.get("Content-Type") or ""
                log(f"GET /{f} {r.status} {ctype} {len(r.read())} bytes")
                if f in expected and expected[f] not in ctype:
                    served.append(f"/{f}: Content-Type {ctype!r}, expected {expected[f]}")
            except Exception as e:
                log(f"GET /{f} ERROR {e}")
                served.append(f"/{f}: {e}")
        record("demo files served", served)
        browser = find_browser()
        if browser is None:
            log("headless browser: none found, skipped")
            skip("browser demo", "no Edge or Chrome found")
            skip("browser replay playback", "no Edge or Chrome found")
        else:
            shot = os.path.join(HERE, "web_demo_screenshot.png")
            rshot = os.path.join(HERE, "web_demo_replay_screenshot.png")
            log(f"headless browser: {os.path.basename(browser)} (real time, DevTools protocol)")
            tmp = tempfile.mkdtemp(prefix="pm_web_fixtures_")
            fixtures, site = make_fixture_site(tmp)
            srv2 = subprocess.Popen([sys.executable, "-m", "pacman_gym.serve", "--port", "8002", "--directory", site], cwd=ROOT,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(2)
            try:
                # the browser's own stdio is ignored by browser_check.mjs, so capturing node's output cannot hang
                r = sh(["node", os.path.join(HERE, "browser_check.mjs"), browser, "http://127.0.0.1:8001/?mode=baseline", shot,
                        "http://127.0.0.1:8001/?mode=replay", "http://127.0.0.1:8002/?mode=replay", rshot,
                        os.path.join(fixtures, "upload.json"), os.path.join(fixtures, "tampered.json"),
                        os.path.join(fixtures, "invalid.json"), os.path.join(fixtures, "hybrid.json"),
                        os.path.join(fixtures, "plain.json")], timeout=900)
            finally:
                srv2.terminate()
                shutil.rmtree(tmp, ignore_errors=True)
            record(f"browser demo ({os.path.basename(browser)})", browser_problems(r))
            record(f"browser replay playback ({os.path.basename(browser)})", replay_playback_problems(r))
    finally:
        srv.terminate()

    # 4. baseline plays full games in WASM through the same JS module the page uses
    record("WASM baseline games", wasm_baseline_problems(sh(["node", "--input-type=module", "-e",
        "import {loadPacman} from './pacman_gym/web/pacman_wasm.js'; import {readFileSync} from 'node:fs';"
        "const g = await loadPacman(readFileSync('pacman_gym/web/pacman_core.wasm'));"
        "for (let n = 0; n < 3; n++) { let o = g.reset(), d = false, s = 0;"
        " while (!d) { ({obs: o, done: d} = g.step(g.baselineAction(), 4)); s++; }"
        " console.log(`wasm baseline game ${n + 1}: steps=${s} score=${o.score} level=${o.level + 1} lives=${o.lives}`); }"])))

    # 5. native/WASM parity (6. Gymnasium env and 7. C validator run in main)
    record("native vs WASM parity", need(sh([PY, "-m", "pacman_gym.parity"]), "PARITY: identical"))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # an unexpected runner error counts as a failure
        record("runner", [f"{type(e).__name__}: {e}"])
    finish()
