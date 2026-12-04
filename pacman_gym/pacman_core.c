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
