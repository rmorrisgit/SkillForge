import subprocess, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
env = dict(os.environ, PYTHONPATH=os.path.abspath(".zig"))
# validate_results.txt is the recorded reference run; new runs go to validate_results_latest.txt
with open("validate_results_latest.txt", "w") as f:
    for opt in ("-O0", "-O2"):
        exe = f"validate{opt}.exe"
        r = subprocess.run(["python", "-m", "ziglang", "cc", opt, "-I../pacman.c/sokol", "validate_pacman_c.c", "-o", exe],
                           capture_output=True, text=True, env=env)
        f.write(f"build {exe} rc={r.returncode} {r.stderr.strip()[:1500]}\n"); f.flush()
        if r.returncode == 0:
            t = time.time()
            r = subprocess.run([exe], capture_output=True, text=True, timeout=600)
            f.write(f"--- {exe} rc={r.returncode} ({time.time()-t:.1f}s)\n{r.stdout}{r.stderr[:500]}\n"); f.flush()
    # optimization sanity: -O0 vs -O2 benchmark rate
    r = subprocess.run(["python", "-m", "ziglang", "cc", "-O0", "-I../pacman.c/sokol", "bench_pacman_c.c", "-o", "bench_pacman_c_O0.exe"],
                       capture_output=True, text=True, env=env)
    for exe in ("bench_pacman_c_O0.exe", "bench_pacman_c.exe"):
        r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        f.write(f"[{exe}] {r.stdout.strip()}\n"); f.flush()
    f.write("done\n")
