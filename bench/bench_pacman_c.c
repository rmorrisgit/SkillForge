// Headless tick-rate benchmark for standalone pacman.c (floooh/pacman.c).
// Includes pacman.c itself so it can reach its static state. Rendering and audio
// output are never called: sokol_main is made static+unused so init/frame/cleanup
// (the only callers of sg_*/saudio_*/sapp_*) are dropped by the compiler. Build with -O2.
#include "sokol_app.h"      // declare sokol_main first, then rename it to a static
#include "sokol_gfx.h"
#include "sokol_audio.h"
#include "sokol_log.h"
#include "sokol_glue.h"
#include "sokol_letterbox.h"
#define sokol_main static pacman_unused_main
#include "../pacman.c/pacman.c"
#include <stdio.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// one iteration of frame()'s inner loop, minus gfx_draw()/snd_frame()
static void bench_tick(void) {
    state.timing.tick++;
    snd_tick();     // game-visible sound state (not audio output)
    if (now(state.intro.started)) { state.gamestate = GAMESTATE_INTRO; }
    if (now(state.game.started))  { state.gamestate = GAMESTATE_GAME; }
    if (state.gamestate == GAMESTATE_INTRO) { intro_tick(); } else { game_tick(); }
}

int main(void) {
    start(&state.intro.started);            // same as init()
    uint32_t rng = 12345;
    const double budget = 3.0;              // seconds
    uint64_t ticks = 0, active_ticks = 0;  // active = in game and not frozen (prelude/death/etc.)
    const double t0 = now_s();
    double t = t0;
    while (t - t0 < budget) {
        for (int i = 0; i < 60000; i++) {
            if ((ticks & 7) == 0) {         // new random direction every 8 ticks
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                if (state.input.enabled) {
                    state.input.up = state.input.down = state.input.left = state.input.right = false;
                    switch (rng & 3) {
                        case 0: state.input.up = true; break;
                        case 1: state.input.down = true; break;
                        case 2: state.input.left = true; break;
                        default: state.input.right = true; break;
                    }
                    if (state.gamestate == GAMESTATE_INTRO) { state.input.anykey = true; }
                }
            }
            bench_tick();
            ticks++;
            if ((state.gamestate == GAMESTATE_GAME) && (state.game.freeze == 0)) { active_ticks++; }
        }
        t = now_s();
    }
    const double dt = t - t0;
    printf("pacman.c : %llu game ticks in %.2fs = %.0f ticks/s (%.0fx realtime), %.0f%% active play | score=%u round=%u lives=%d\n",
        (unsigned long long)ticks, dt, ticks / dt, ticks / dt / 60.0, 100.0 * active_ticks / ticks,
        state.game.score, state.game.round, state.game.num_lives);
    return 0;
}
