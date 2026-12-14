// JS binding for pacman_core.wasm: the same reset/step/observation/baseline interface as the
// Gymnasium env (pacman_gym/env.py). Works in browsers and Node (ES module).
export const ACTIONS = ["noop", "up", "down", "left", "right"];
export const ROWS = 31, COLS = 28;
export const OBS_SIZE = 944;        // sizeof(pm_obs_t), identical on x86-64 and wasm32
export const OBS_DATA_BYTES = 942;  // without trailing struct padding (used for parity hashes)

export async function loadPacman(wasmBytes) {
    const module = await WebAssembly.compile(wasmBytes);
    let memory = null;
    // WASI stubs: the core does no I/O; fd_write is only reached by a failing assert()
    const imports = {};
    for (const imp of WebAssembly.Module.imports(module)) {
        if (imp.kind === "function") { (imports[imp.module] ??= {})[imp.name] = () => 0; }
    }
    const wasi = imports.wasi_snapshot_preview1;
    if (wasi) {
        wasi.fd_write = (fd, iovs, iovsLen, nwritten) => {
            const dv = new DataView(memory.buffer);
            let text = "", n = 0;
            for (let i = 0; i < iovsLen; i++) {
                const ptr = dv.getUint32(iovs + i * 8, true), len = dv.getUint32(iovs + i * 8 + 4, true);
                text += new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len)); n += len;
            }
            dv.setUint32(nwritten, n, true);
            console.error(text);
            return 0;
        };
        wasi.proc_exit = (code) => { throw new Error(`pacman_core.wasm exited with ${code}`); };
    }
    const instance = await WebAssembly.instantiate(module, imports);
    const ex = instance.exports;
    memory = ex.memory;
    ex._initialize?.();
    if (ex.pm_obs_size() !== OBS_SIZE) { throw new Error(`pm_obs_t size mismatch: ${ex.pm_obs_size()}`); }
    const obsPtr = ex.pm_obs_ptr();

    // keep in sync with pm_obs_t in pacman_core.c
    function readObs() {
        const dv = new DataView(memory.buffer, obsPtr, OBS_SIZE);
        const i32 = (o) => dv.getInt32(o, true), i16 = (o) => dv.getInt16(o, true);
        const ghosts = [];
        for (let g = 0; g < 4; g++) {
            const b = 34 + g * 10;
            ghosts.push({ x: i16(b), y: i16(b + 2), dir: i16(b + 4), state: i16(b + 6), frightened: i16(b + 8) });
        }
        const tiles = new Uint8Array(memory.buffer, obsPtr + 74, ROWS * COLS).slice();
        return {
            score: i32(0), lives: i32(4), level: i32(8), dotsEaten: i32(12), gameOver: i32(16),
            fruitActive: i32(20), ticks: i32(24),
            pacman: { x: i16(28), y: i16(30), dir: i16(32) },
            ghosts, tiles,
        };
    }

    const mode = typeof ex.pm_collision_mode === "function" && ex.pm_collision_mode() === 1 ? "strict" : "legacy";

    return {
        reset() { ex.pm_reset_w(); return readObs(); },
        step(action, frameSkip = 4) { const done = ex.pm_step_w(action, frameSkip) !== 0; return { obs: readObs(), done }; },
        baselineAction() { return ex.pm_bfs_action(); },
        collisionMode() { return mode; },
        obs: readObs,
        obsBytes() { return new Uint8Array(memory.buffer, obsPtr, OBS_DATA_BYTES).slice(); },
    };
}
