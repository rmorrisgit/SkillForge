"""Full suite: build native + WASM core, scan builds for arcade data, serve the browser demo and load it
in a headless browser (baseline mode, and replay mode playing every replay in results/replays/ to a matching end),
run baseline games in WASM, native/WASM parity, the Gymnasium checks and the C validator.
Needs Node. The browser check is optional: it is skipped (not failed) if no Edge or Chrome is found.
Output: pacman_gym/web_check_results.txt, ending with a PASS/FAIL/SKIP summary.
Exit code: 0 if every required check passed, 1 if any failed."""
import glob, os, re, shutil, subprocess, sys, time, urllib.request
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


def replay_playback_problems(r):
    """Every replay in results/replays/index.json verified and played to a matching end twice (from the start, and
    after seeking to the middle)."""
    import json
    p = need(r, "page errors: none")
    if r is None:
        return p
    files = [e["file"] for e in json.load(open(os.path.join(ROOT, "results", "replays", "index.json")))["replays"]]
    for f in files:
        line = next((l for l in r.stdout.splitlines() if l.startswith(f"replay {f}:")), None)
        if line is None:
            p.append(f"{f}: not played")
        elif "recording verified=ok" not in line or "playback end=match" not in line or not re.search(r"after seek to \d+=match", line):
            p.append(f"{f}: {line.split(':', 1)[1].strip()}")
    return p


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

    # 2. which embedded arcade data arrays are in the builds
    record("arcade-data scan", rc_problems(sh([PY, "-m", "pacman_gym.scan_arcade_data"])))

    # 3. serve web/, fetch what the demo loads, and run the demo in a headless browser
    srv = subprocess.Popen([sys.executable, "-m", "http.server", "8001", "--bind", "127.0.0.1", "--directory", WEB],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # replay mode loads results/replays/, outside web/: a second server serves the repository root
    srv_root = subprocess.Popen([sys.executable, "-m", "http.server", "8002", "--bind", "127.0.0.1", "--directory", ROOT],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    try:
        served = []
        for f in ("index.html", "pacman_wasm.js", "pacman_core.wasm"):
            try:
                r = urllib.request.urlopen("http://127.0.0.1:8001/" + f, timeout=10)
                log(f"GET /{f} {r.status} {r.headers.get('Content-Type')} {len(r.read())} bytes")
            except Exception as e:
                log(f"GET /{f} ERROR {e}")
                served.append(f"/{f}: {e}")
        for f in ("pacman_gym/web/index.html", "pacman_gym/web/replay.mjs", "results/replays/index.json"):
            try:
                r = urllib.request.urlopen("http://127.0.0.1:8002/" + f, timeout=10)
                log(f"GET :8002/{f} {r.status} {len(r.read())} bytes")
            except Exception as e:
                log(f"GET :8002/{f} ERROR {e}")
                served.append(f":8002/{f}: {e}")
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
            # the browser's own stdio is ignored by browser_check.mjs, so capturing node's output cannot hang
            r = sh(["node", os.path.join(HERE, "browser_check.mjs"), browser, "http://127.0.0.1:8001/", shot,
                    "http://127.0.0.1:8002/pacman_gym/web/?mode=replay", rshot], timeout=400)
            record(f"browser demo ({os.path.basename(browser)})", browser_problems(r))
            record(f"browser replay playback ({os.path.basename(browser)})", replay_playback_problems(r))
    finally:
        srv.terminate()
        srv_root.terminate()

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
