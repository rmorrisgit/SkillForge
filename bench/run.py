import subprocess, platform, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
zig = ["python", "-m", "ziglang", "cc", "-O2"]
env = dict(os.environ, PYTHONPATH=os.path.abspath(".zig"))
builds = [
    zig + ["-I../pacman.c/sokol", "bench_pacman_c.c", "-o", "bench_pacman_c.exe"],
]
# results.txt is the historical pacman.c vs namco.h comparison; new runs go to results_latest.txt
with open("results_latest.txt", "w") as f:
    for b in builds:
        r = subprocess.run(b, capture_output=True, text=True, env=env)
        f.write(f"build {b[-1]} rc={r.returncode} {r.stderr.strip()[:500]}\n"); f.flush()
    f.write(platform.processor() + "\n"); f.flush()
    for _ in range(3):
        for exe in ("bench_pacman_c.exe",):
            t = time.time()
            try:
                r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
                f.write(f"[{exe} rc={r.returncode}] {r.stdout.strip()} {r.stderr.strip()[:300]}\n")
            except subprocess.TimeoutExpired:
                f.write(f"[{exe}] TIMEOUT after {time.time()-t:.0f}s\n")
            f.flush()
    f.write("done\n")
