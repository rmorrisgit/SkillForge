// Headless harness around unmodified floooh/pacman.c (shared by the validator and the Gymnasium core).
// pacman.c is #included so its static state and functions are reachable. sokol_main is renamed to an
// unused static, so init/frame/cleanup (the only callers of sg_*/saudio_*/sapp_*) are never referenced.
#pragma once
#include "sokol_app.h"
#include "sokol_gfx.h"
#include "sokol_audio.h"
#include "sokol_log.h"
#include "sokol_glue.h"
#include "sokol_letterbox.h"
#define sokol_main static pacman_unused_main
#include "../pacman.c/pacman.c"
#undef sokol_main

// one game tick: identical to frame()'s inner loop minus gfx_draw()/snd_frame()
static void ph_tick(void) {
    state.timing.tick++;
    snd_tick();     // sound 'register' state only, no audio output
    if (now(state.intro.started)) { state.gamestate = GAMESTATE_INTRO; }
    if (now(state.game.started))  { state.gamestate = GAMESTATE_GAME; }
    if (state.gamestate == GAMESTATE_INTRO) { intro_tick(); } else { game_tick(); }
}

// d: dir_t, or -1 for no input (Pacman keeps its current direction)
static void ph_set_dir(int d) {
    state.input.up = (d == DIR_UP); state.input.down = (d == DIR_DOWN);
    state.input.left = (d == DIR_LEFT); state.input.right = (d == DIR_RIGHT);
}

static bool ph_ghost_danger(int2_t t) {
    for (int i = 0; i < NUM_GHOSTS; i++) {
        const ghost_t* g = &state.game.ghost[i];
        if ((g->state != GHOSTSTATE_CHASE) && (g->state != GHOSTSTATE_SCATTER)) { continue; }
        const int2_t gt = pixel_to_tile_pos(g->actor.pos);
        if ((abs(gt.x - t.x) + abs(gt.y - t.y)) <= 2) { return true; }
    }
    return false;
}

// baseline controller: BFS from Pacman's tile to the nearest dot/pill, avoiding non-frightened
// ghosts; returns the first step as dir_t, or -1 if no path
static int ph_bfs_dir(void) {
    static int16_t first[DISPLAY_TILES_Y][DISPLAY_TILES_X];
    static int2_t queue[DISPLAY_TILES_X * DISPLAY_TILES_Y];
    memset(first, -1, sizeof(first));
    const int2_t start_t = pixel_to_tile_pos(state.game.pacman.actor.pos);
    if (!valid_tile_pos(start_t)) { return -1; }
    int head = 0, tail = 0;
    queue[tail++] = start_t;
    first[start_t.y][start_t.x] = 4;
    while (head < tail) {
        const int2_t t = queue[head++];
        if (((t.x != start_t.x) || (t.y != start_t.y)) && (is_dot(t) || is_pill(t))) {
            return first[t.y][t.x];
        }
        for (int d = 0; d < NUM_DIRS; d++) {
            int2_t n = add_i2(t, dir_to_vec((dir_t)d));
            if (n.x < 0) { n.x = DISPLAY_TILES_X - 1; } else if (n.x >= DISPLAY_TILES_X) { n.x = 0; } // tunnel
            if (!valid_tile_pos(n) || is_blocking_tile(n) || (first[n.y][n.x] != -1) || ph_ghost_danger(n)) { continue; }
            first[n.y][n.x] = (first[t.y][t.x] == 4) ? d : first[t.y][t.x];
            queue[tail++] = n;
        }
    }
    return -1;
}

static int ph_count_dots(void) {
    int n = 0;
    for (int y = 0; y < DISPLAY_TILES_Y; y++) {
        for (int x = 0; x < DISPLAY_TILES_X; x++) {
            const uint8_t c = state.gfx.video_ram[y][x];
            n += (c == TILE_DOT) || (c == TILE_PILL);
        }
    }
    return n;
}
