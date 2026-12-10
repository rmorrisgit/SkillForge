// Native core for the Pac-Man Gymnasium env: unmodified pacman.c driven by pacman_headless.h.
// NOTE: pacman.c keeps all game state in one static struct, so there is one game per loaded
// library (= per process). Use subprocess-based vector envs for parallelism.
#include "pacman_headless.h"

#if defined(_WIN32)
    #define PM_API __declspec(dllexport)
#else
    #define PM_API __attribute__((visibility("default")))
#endif

#define PM_ROWS (31)            // playfield tile rows 3..33
#define PM_ROW0 (3)
#define PM_MAX_SKIP (2000)      // safety cap on auto-skipped frozen ticks

// keep in sync with pacman_gym/env.py (PmObs)
typedef struct {
    int32_t score;              // points (pacman.c stores score/10)
    int32_t lives;              // lives incl. the current one, 0 = game over
    int32_t level;              // 0-based round
    int32_t dots_eaten;         // in current level (244 = cleared)
    int32_t game_over;
    int32_t fruit_active;
    int32_t ticks;              // game ticks since reset
    int16_t pacman[3];          // pixel x, pixel y, dir (0 right, 1 down, 2 left, 3 up)
    int16_t ghosts[4][5];       // pixel x, pixel y, dir, ghost state, frightened (0/1)
    uint8_t tiles[PM_ROWS][DISPLAY_TILES_X];  // 0 empty, 1 wall, 2 dot, 3 pill, 4 door
} pm_obs_t;

static uint32_t pm_reset_tick;

static bool pm_game_over(void) {
    return (state.game.game_over.tick != DISABLED_TICKS) && (state.timing.tick >= state.game.game_over.tick);
}

// action: 0 no-op (keep direction), 1 up, 2 down, 3 left, 4 right
static int pm_action_to_dir(int action) {
    switch (action) {
        case 1: return DIR_UP;
        case 2: return DIR_DOWN;
        case 3: return DIR_LEFT;
        case 4: return DIR_RIGHT;
        default: return -1;
    }
}

// advance through frozen ticks (prelude, READY, ghost-eaten, death, level-won) so that every
// step returns at a point where input matters; stops at game over
static void pm_skip_frozen(void) {
    for (int i = 0; (i < PM_MAX_SKIP) && state.game.freeze && !pm_game_over(); i++) {
        ph_tick();
    }
}

PM_API void pm_get_obs(pm_obs_t* o) {
    const bool over = pm_game_over();
    o->score = (int32_t)state.game.score * 10;
    o->lives = over ? 0 : state.game.num_lives + 1;
    o->level = state.game.round;
    o->dots_eaten = state.game.num_dots_eaten;
    o->game_over = over;
    o->fruit_active = state.game.active_fruit != FRUIT_NONE;
    o->ticks = (int32_t)(state.timing.tick - pm_reset_tick);
    o->pacman[0] = state.game.pacman.actor.pos.x;
    o->pacman[1] = state.game.pacman.actor.pos.y;
    o->pacman[2] = (int16_t)state.game.pacman.actor.dir;
    for (int i = 0; i < NUM_GHOSTS; i++) {
        const ghost_t* g = &state.game.ghost[i];
        o->ghosts[i][0] = g->actor.pos.x;
        o->ghosts[i][1] = g->actor.pos.y;
        o->ghosts[i][2] = (int16_t)g->actor.dir;
        o->ghosts[i][3] = (int16_t)g->state;
        o->ghosts[i][4] = g->state == GHOSTSTATE_FRIGHTENED;
    }
    for (int y = 0; y < PM_ROWS; y++) {
        for (int x = 0; x < DISPLAY_TILES_X; x++) {
            const uint8_t c = state.gfx.video_ram[y + PM_ROW0][x];
            o->tiles[y][x] = (c == TILE_DOT) ? 2 : (c == TILE_PILL) ? 3 : (c == TILE_DOOR) ? 4 : (c >= 0xC0) ? 1 : 0;
        }
    }
}

PM_API int pm_obs_size(void) { return (int)sizeof(pm_obs_t); }

// Engine timing facts that pm_obs_t does not carry (pm_obs_t is unchanged so the WASM layout stays fixed).
// Read-only: nothing here changes game state. out[PM_TIMERS_N] layout:
//   0..3  frightened game ticks left per ghost (0 unless the ghost is in the frightened state)
//   4     frightened duration of the current level in game ticks (levelspec fright_ticks)
//   5     game ticks since the current round's scatter/chase clock started (0 before it starts)
//   6     ghosts eaten with the current power pellet (0..4)
#define PM_TIMERS_N (7)
PM_API int pm_timers_size(void) { return PM_TIMERS_N; }
PM_API void pm_get_timers(int32_t* out) {
    const int32_t total = (int32_t)levelspec(state.game.round).fright_ticks;
    for (int i = 0; i < NUM_GHOSTS; i++) {
        const ghost_t* g = &state.game.ghost[i];
        int32_t left = 0;
        if (g->state == GHOSTSTATE_FRIGHTENED) {
            const uint32_t s = since(g->frightened);
            left = (s < (uint32_t)total) ? (total - (int32_t)s) : 0;
        }
        out[i] = left;
    }
    out[4] = total;
    const uint32_t rs = since(state.game.round_started);
    out[5] = (rs == DISABLED_TICKS) ? 0 : (int32_t)rs;
    out[6] = (int32_t)state.game.num_ghosts_eaten;
}

// start a new game, skipping intro, prelude and READY; returns at the first controllable tick
PM_API void pm_reset(pm_obs_t* o) {
    memset(&state, 0, sizeof(state));
    start(&state.game.started);
    ph_tick();                  // enters GAMESTATE_GAME, runs game_init()
    pm_skip_frozen();
    pm_reset_tick = state.timing.tick;
    pm_get_obs(o);
}

// apply action for frame_skip game ticks, then skip frozen ticks; returns 1 if game over
PM_API int pm_step(int action, int frame_skip, pm_obs_t* o) {
    const int dir = pm_action_to_dir(action);
    for (int i = 0; (i < frame_skip) && !pm_game_over(); i++) {
        if (state.input.enabled) { ph_set_dir(dir); }
        ph_tick();
    }
    pm_skip_frozen();
    pm_get_obs(o);
    return pm_game_over() ? 1 : 0;
}

// ---- native snapshots (additive: nothing above this line changed) -------------------------------------------------------
// pacman.c keeps ALL game state in the one static `state` struct (RNG included: state.game.xorshift), plus this file's
// pm_reset_tick. A snapshot is a byte copy of the regions of `state` that can influence the game, so restoring it into ANY
// instance of this library (every PacmanEnv loads its own copy) continues the game exactly. Regions copied:
//   A  gamestate, timing, intro, game (timers, RNG, actors), input, audio voices/sounds   [0, offsetof(audio.sample_buffer))
//   B  gfx fade, video_ram (the tile map: dots and pills), color_ram, sprites, debug markers
// Not copied (never read by game logic, never written headlessly, or pure scratch): the audio sample buffer, the sokol
// resource handles, the vertex buffer, the tile-decoding scratch and the colour palette. pm_state_hash(1) hashes the WHOLE
// struct so tests can prove that skipping them loses nothing.
#define PM_SNAP_A_END   (offsetof(__typeof__(state), audio.sample_buffer))
#define PM_SNAP_B_BEGIN (offsetof(__typeof__(state), gfx.fadein))
#define PM_SNAP_B_END   (offsetof(__typeof__(state), gfx.tilerom))
#define PM_SNAP_SIZE    (PM_SNAP_A_END + (PM_SNAP_B_END - PM_SNAP_B_BEGIN) + sizeof(pm_reset_tick))

PM_API int pm_snapshot_size(void) { return (int)PM_SNAP_SIZE; }

// The only pointers inside the copied regions are the active sound effects' `func` (procedural sound callback) and `data`
// (register dump table). They point into THIS loaded library image, and every env loads its own copy at another address, so a
// raw copy would make another instance call this instance's code (which writes this instance's state). Snapshots therefore
// store them image-relative (offset from &state; NULL stays 0) and pm_restore rebases them onto the restoring image.
static intptr_t pm_rel(const void* p) { return p ? ((intptr_t)p - (intptr_t)&state) : 0; }
static const void* pm_abs(intptr_t r) { return r ? (const void*)((intptr_t)&state + r) : NULL; }

PM_API void pm_save(uint8_t* buf) {
    const uint8_t* s = (const uint8_t*)&state;
    memcpy(buf, s, PM_SNAP_A_END);
    memcpy(buf + PM_SNAP_A_END, s + PM_SNAP_B_BEGIN, PM_SNAP_B_END - PM_SNAP_B_BEGIN);
    memcpy(buf + PM_SNAP_A_END + (PM_SNAP_B_END - PM_SNAP_B_BEGIN), &pm_reset_tick, sizeof(pm_reset_tick));
    for (int i = 0; i < NUM_SOUNDS; i++) {
        uint8_t* snd = buf + offsetof(__typeof__(state), audio.sound) + i * sizeof(sound_t);
        const intptr_t f = pm_rel((const void*)state.audio.sound[i].func), d = pm_rel(state.audio.sound[i].data);
        memcpy(snd + offsetof(sound_t, func), &f, sizeof(f));
        memcpy(snd + offsetof(sound_t, data), &d, sizeof(d));
    }
}

// restore a snapshot made by pm_save of any instance of the same build, and refresh `o` (like pm_reset does)
PM_API void pm_restore(const uint8_t* buf, pm_obs_t* o) {
    uint8_t* s = (uint8_t*)&state;
    memcpy(s, buf, PM_SNAP_A_END);
    memcpy(s + PM_SNAP_B_BEGIN, buf + PM_SNAP_A_END, PM_SNAP_B_END - PM_SNAP_B_BEGIN);
    memcpy(&pm_reset_tick, buf + PM_SNAP_A_END + (PM_SNAP_B_END - PM_SNAP_B_BEGIN), sizeof(pm_reset_tick));
    for (int i = 0; i < NUM_SOUNDS; i++) {
        intptr_t f, d;
        memcpy(&f, &state.audio.sound[i].func, sizeof(f));
        memcpy(&d, &state.audio.sound[i].data, sizeof(d));
        state.audio.sound[i].func = (sound_func_t)pm_abs(f);
        state.audio.sound[i].data = (const uint32_t*)pm_abs(d);
    }
    pm_get_obs(o);
}

// FNV-1a of the snapshot regions (full = 0) or of the whole state struct (full = 1); for tests and diagnostics
// Sound pointers are hashed image-relative (as in snapshots), so equal game states of two instances hash equal.
static uint8_t pm_scratch[sizeof(state)];
static void pm_relative_copy(void) {
    memcpy(pm_scratch, &state, sizeof(state));
    for (int i = 0; i < NUM_SOUNDS; i++) {
        uint8_t* snd = pm_scratch + offsetof(__typeof__(state), audio.sound) + i * sizeof(sound_t);
        const intptr_t f = pm_rel((const void*)state.audio.sound[i].func), d = pm_rel(state.audio.sound[i].data);
        memcpy(snd + offsetof(sound_t, func), &f, sizeof(f));
        memcpy(snd + offsetof(sound_t, data), &d, sizeof(d));
    }
}
PM_API uint64_t pm_state_hash(int full) {
    uint64_t h = 1469598103934665603ULL;
    pm_relative_copy();
    const uint8_t* s = pm_scratch;
    const size_t n = full ? sizeof(state) : PM_SNAP_A_END;
    for (size_t i = 0; i < n; i++) { h = (h ^ s[i]) * 1099511628211ULL; }
    if (!full) {
        for (size_t i = PM_SNAP_B_BEGIN; i < PM_SNAP_B_END; i++) { h = (h ^ s[i]) * 1099511628211ULL; }
    }
    h = (h ^ pm_reset_tick) * 1099511628211ULL;
    return h;
}

// diagnostics: the whole state struct as bytes (tests use it to locate a difference between two instances)
PM_API int pm_full_state_size(void) { return (int)sizeof(state); }
PM_API void pm_full_state_dump(uint8_t* buf) { pm_relative_copy(); memcpy(buf, pm_scratch, sizeof(state)); }
PM_API int pm_snapshot_regions(int which) {
    switch (which) { case 0: return (int)PM_SNAP_A_END; case 1: return (int)PM_SNAP_B_BEGIN; case 2: return (int)PM_SNAP_B_END; default: return -1; }
}

// baseline: pathfinding controller's action for the current state (0 if no path)
PM_API int pm_bfs_action(void) {
    switch (ph_bfs_dir()) {
        case DIR_UP: return 1;
        case DIR_DOWN: return 2;
        case DIR_LEFT: return 3;
        case DIR_RIGHT: return 4;
        default: return 0;
    }
}

// ---- batched stepping (additive: nothing above this line changed) -------------------------------------------------------
// Plays up to n actions (each held for frame_skip ticks, exactly like n calls of pm_step) and writes the observation after the last step executed.
// An action value of -1 means "the pathfinding controller's action in the state at that moment" (pm_bfs_action), so a controller continuation runs in native code.
// Stops early at game over. Returns the number of steps executed; *over is set to 1 if the game ended. One native call instead of n, for fixed action sequences.
PM_API int pm_step_many(const int8_t* actions, int n, int frame_skip, pm_obs_t* o, int* over) {
    int done = 0, ended = 0;
    for (int i = 0; i < n && !ended; i++) {
        const int a = (actions[i] < 0) ? pm_bfs_action() : (int)actions[i];
        ended = pm_step(a, frame_skip, o);
        done++;
    }
    if (n <= 0) { pm_get_obs(o); }
    if (over) { *over = ended; }
    return done;
}
