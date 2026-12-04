// Validates that headless pacman.c (pacman_gym/pacman_headless.h) really simulates the game.
// Two runs:
//   fixed  - scripted direction sequence (no game-state feedback), run twice -> must be identical
//   bfs    - simple "normal play" controller: BFS to nearest dot, avoiding non-frightened ghosts
// Checks per tick: dots on playfield == 244 - num_dots_eaten, score never decreases within a game.
// Prints a trace hash so -O0 and -O2 builds can be compared and the work can't be optimized away.
#include "../pacman_gym/pacman_headless.h"
#include <stdio.h>

typedef struct {
    uint64_t hash, ticks, pac_moves, ghost_moves, dots, deaths, rounds_won, games, errors;
    uint32_t max_score, max_round;
} stats_t;

static uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; i++) { h = (h ^ b[i]) * 1099511628211ull; }
    return h;
}

static stats_t run(bool use_bfs, uint64_t num_ticks) {
    memset(&state, 0, sizeof(state));
    start(&state.intro.started);
    stats_t s = { .hash = 14695981039346656037ull };
    int2_t prev_pac = {0}, prev_ghost[NUM_GHOSTS] = {{0}};
    uint32_t prev_score = 0; int prev_lives = -1; uint8_t prev_round = 0, prev_dots = 0;
    static const int script[] = { DIR_LEFT, DIR_UP, DIR_RIGHT, DIR_DOWN, DIR_LEFT, DIR_DOWN, DIR_RIGHT, DIR_UP, DIR_RIGHT, DIR_LEFT, DIR_DOWN };
    for (uint64_t t = 0; t < num_ticks; t++) {
        if (state.input.enabled) {
            if (state.gamestate == GAMESTATE_INTRO) { state.input.anykey = true; }
            else if (use_bfs) { const int d = ph_bfs_dir(); if (d >= 0) { ph_set_dir(d); } }
            else { ph_set_dir(script[(t / 40) % (sizeof(script)/sizeof(script[0]))]); }
        }
        const bool was_intro = (state.gamestate == GAMESTATE_INTRO);
        ph_tick();
        if (state.gamestate != GAMESTATE_GAME) { continue; }
        if (was_intro) { s.games++; prev_score = 0; prev_lives = -1; prev_round = 0; prev_dots = 0; continue; }
        // movement
        if (!equal_i2(prev_pac, state.game.pacman.actor.pos)) { s.pac_moves++; }
        prev_pac = state.game.pacman.actor.pos;
        for (int i = 0; i < NUM_GHOSTS; i++) {
            if (!equal_i2(prev_ghost[i], state.game.ghost[i].actor.pos)) { s.ghost_moves++; }
            prev_ghost[i] = state.game.ghost[i].actor.pos;
        }
        // pellets: playfield tiles must agree with the eaten counter (only while the playfield is shown)
        if (state.game.num_dots_eaten != prev_dots) {
            if (state.game.num_dots_eaten > prev_dots) { s.dots += state.game.num_dots_eaten - prev_dots; }
            if (ph_count_dots() != NUM_DOTS - state.game.num_dots_eaten) { s.errors++; }
            prev_dots = state.game.num_dots_eaten;
        }
        // score never decreases within a game
        if (state.game.score < prev_score) { s.errors++; }
        prev_score = state.game.score;
        if (state.game.score > s.max_score) { s.max_score = state.game.score; }
        // deaths and levels
        if ((prev_lives >= 0) && (state.game.num_lives < prev_lives)) { s.deaths++; }
        prev_lives = state.game.num_lives;
        if (state.game.round > prev_round) {
            s.rounds_won++;
            if (ph_count_dots() != NUM_DOTS) { s.errors++; }   // playfield must be refilled
        }
        prev_round = state.game.round;
        if (state.game.round > s.max_round) { s.max_round = state.game.round; }
        s.ticks++;
        s.hash = fnv(s.hash, &state.game.score, sizeof(state.game.score));
        s.hash = fnv(s.hash, &state.game.pacman.actor.pos, sizeof(int2_t));
        for (int i = 0; i < NUM_GHOSTS; i++) { s.hash = fnv(s.hash, &state.game.ghost[i].actor.pos, sizeof(int2_t)); }
    }
    return s;
}

static void report(const char* name, stats_t s) {
    printf("%-7s hash=%016llx game_ticks=%llu games=%llu pac_moves=%llu ghost_moves=%llu dots=%llu "
           "max_score=%u deaths=%llu rounds_won=%llu max_round=%u errors=%llu\n",
        name, (unsigned long long)s.hash, (unsigned long long)s.ticks, (unsigned long long)s.games,
        (unsigned long long)s.pac_moves, (unsigned long long)s.ghost_moves, (unsigned long long)s.dots,
        s.max_score * 10, (unsigned long long)s.deaths, (unsigned long long)s.rounds_won, s.max_round,
        (unsigned long long)s.errors);
}

int main(void) {
    const uint64_t N = 2000000;     // ~9.3 hours of game time
    const stats_t a = run(false, N);
    const stats_t b = run(false, N);
    report("fixed", a);
    report("fixed2", b);
    printf("fixed deterministic: %s\n", (a.hash == b.hash) ? "yes" : "NO");
    report("bfs", run(true, N));
    return 0;
}
