// Separately versioned strict-collision native core (collision_mode="strict", engine_version=2).
// Preserves unmodified pacman.c/pacman.c and legacy pacman_core.c completely untouched.
//
// Fixes the two missed-collision mechanisms in floooh/pacman.c's game_update_actors():
//   1. Check-before-ghost-move ordering: collision is now checked BOTH after Pac-Man moves
//      AND after each ghost moves (preventing head-on pass-throughs and corner grazes where
//      a ghost enters Pac-Man's tile after the check and Pac-Man exits next tick before check).
//   2. Collision check gated on game_pacman_should_move(): collision checks now run
//      unconditionally on every non-frozen tick, including tick%8==0, dot_eaten, and pill_eaten
//      pause ticks while ghosts continue to move.
//
// Shares the exact pm_obs_t layout (944 bytes), snapshot layout, timers, BFS controller, and
// batched stepping from pacman_core.c by redirecting ph_tick -> ph_tick_strict before #include.
#include "pacman_headless.h"

static void ph_strict_collide_ghost(const int2_t pm_tile, ghost_t* ghost) {
    if (state.game.freeze & FREEZETYPE_DEAD) { return; }
    const int2_t ghost_tile_pos = pixel_to_tile_pos(ghost->actor.pos);
    if (!equal_i2(pm_tile, ghost_tile_pos)) { return; }
    if (ghost->state == GHOSTSTATE_FRIGHTENED) {
        ghost->state = GHOSTSTATE_EYES;
        start(&ghost->eaten);
        start(&state.game.ghost_eaten);
        state.game.num_ghosts_eaten++;
        state.game.score += 10 * (1 << state.game.num_ghosts_eaten);
        state.game.freeze |= FREEZETYPE_EAT_GHOST;
        snd_start(2, &snd_eatghost);
    }
    else if ((ghost->state == GHOSTSTATE_CHASE) || (ghost->state == GHOSTSTATE_SCATTER)) {
        #if !DBG_GODMODE
        snd_clear();
        start(&state.game.pacman_eaten);
        state.game.freeze |= FREEZETYPE_DEAD;
        if (state.game.num_lives > 0) {
            start_after(&state.game.ready_started, PACMAN_EATEN_TICKS + PACMAN_DEATH_TICKS);
        }
        else {
            start_after(&state.game.game_over, PACMAN_EATEN_TICKS + PACMAN_DEATH_TICKS);
        }
        #endif
    }
}

static void ph_strict_check_all_ghosts(void) {
    const int2_t pm_tile = pixel_to_tile_pos(state.game.pacman.actor.pos);
    for (int i = 0; i < NUM_GHOSTS; i++) {
        ph_strict_collide_ghost(pm_tile, &state.game.ghost[i]);
        if (state.game.freeze) { break; }
    }
}

static void ph_game_update_actors_strict(void) {
    // 1. Pac-Man movement and consumption (identical to pacman.c lines 2113-2159)
    if (game_pacman_should_move()) {
        actor_t* actor = &state.game.pacman.actor;
        const dir_t wanted_dir = input_dir(actor->dir);
        const bool allow_cornering = true;
        if (can_move(actor->pos, wanted_dir, allow_cornering)) {
            actor->dir = wanted_dir;
        }
        if (can_move(actor->pos, actor->dir, allow_cornering)) {
            actor->pos = move(actor->pos, actor->dir, allow_cornering);
            actor->anim_tick++;
        }
        const int2_t tile_pos = pixel_to_tile_pos(actor->pos);
        if (is_dot(tile_pos)) {
            vid_tile(tile_pos, TILE_SPACE);
            state.game.score += 1;
            start(&state.game.dot_eaten);
            start(&state.game.force_leave_house);
            game_update_dots_eaten();
            game_update_ghosthouse_dot_counters();
        }
        if (is_pill(tile_pos)) {
            vid_tile(tile_pos, TILE_SPACE);
            state.game.score += 5;
            game_update_dots_eaten();
            start(&state.game.pill_eaten);
            state.game.num_ghosts_eaten = 0;
            for (int i = 0; i < NUM_GHOSTS; i++) {
                start(&state.game.ghost[i].frightened);
            }
            snd_start(1, &snd_frightened);
        }
        if (state.game.active_fruit != FRUIT_NONE) {
            const int2_t test_pos = pixel_to_tile_pos(add_i2(actor->pos, i2(TILE_WIDTH / 2, 0)));
            if (equal_i2(test_pos, i2(14, 20))) {
                start(&state.game.fruit_eaten);
                uint32_t score = levelspec(state.game.round).bonus_score;
                state.game.score += score;
                vid_fruit_score(state.game.active_fruit);
                state.game.active_fruit = FRUIT_NONE;
                snd_start(2, &snd_eatfruit);
            }
        }
    }

    // 2. Unconditional post-Pac-Man collision check (also catches same-tick tile swaps)
    ph_strict_check_all_ghosts();
    if (state.game.freeze) { return; }

    // 3. Ghost updates + unconditional post-ghost collision check
    const int2_t pm_tile = pixel_to_tile_pos(state.game.pacman.actor.pos);
    for (int ghost_index = 0; ghost_index < NUM_GHOSTS; ghost_index++) {
        ghost_t* ghost = &state.game.ghost[ghost_index];
        game_update_ghost_state(ghost);
        game_update_ghost_target(ghost);
        const int num_move_ticks = game_ghost_speed(ghost);
        for (int i = 0; i < num_move_ticks; i++) {
            bool force_move = game_update_ghost_dir(ghost);
            actor_t* actor = &ghost->actor;
            const bool allow_cornering = false;
            if (force_move || can_move(actor->pos, actor->dir, allow_cornering)) {
                actor->pos = move(actor->pos, actor->dir, allow_cornering);
                actor->anim_tick++;
            }
        }
        ph_strict_collide_ghost(pm_tile, ghost);
        if (state.game.freeze) { break; }
    }
}

// Identical to pacman.c game_tick() (lines 2217-2295), dispatching to ph_game_update_actors_strict().
static void ph_game_tick_strict(void) {
    #if DBG_SKIP_PRELUDE
        const int prelude_ticks_per_sec = 1;
    #else
        const int prelude_ticks_per_sec = 60;
    #endif

    if (now(state.game.started)) {
        start(&state.gfx.fadein);
        start_after(&state.game.ready_started, 2 * prelude_ticks_per_sec);
        snd_start(0, &snd_prelude);
        game_init();
    }
    if (now(state.game.ready_started)) {
        game_round_init();
        start_after(&state.game.round_started, 2 * 60 + 10);
    }
    if (now(state.game.round_started)) {
        state.game.freeze &= ~FREEZETYPE_READY;
        vid_color_text(i2(11, 20), 0x10, "      ");
        snd_start(1, &snd_weeooh);
    }

    if (now(state.game.fruit_active)) {
        state.game.active_fruit = levelspec(state.game.round).bonus_fruit;
    }
    else if (after_once(state.game.fruit_active, FRUITACTIVE_TICKS)) {
        state.game.active_fruit = FRUIT_NONE;
    }

    if (after_once(state.game.pill_eaten, levelspec(state.game.round).fright_ticks)) {
        snd_start(1, &snd_weeooh);
    }

    if (state.game.freeze & FREEZETYPE_EAT_GHOST) {
        if (after_once(state.game.ghost_eaten, GHOST_EATEN_FREEZE_TICKS)) {
            state.game.freeze &= ~FREEZETYPE_EAT_GHOST;
        }
    }

    if (after_once(state.game.pacman_eaten, PACMAN_EATEN_TICKS)) {
        snd_start(2, &snd_dead);
    }

    if (!state.game.freeze) {
        ph_game_update_actors_strict();
    }
    game_update_tiles();
    game_update_sprites();

    if (state.game.score > state.game.hiscore) {
        state.game.hiscore = state.game.score;
    }

    if (now(state.game.round_won)) {
        state.game.freeze |= FREEZETYPE_WON;
        start_after(&state.game.ready_started, ROUNDWON_TICKS);
    }
    if (now(state.game.game_over)) {
        vid_color_text(i2(9, 20), 0x01, "GAME  OVER");
        input_disable();
        start_after(&state.gfx.fadeout, GAMEOVER_TICKS);
        start_after(&state.intro.started, GAMEOVER_TICKS + FADE_TICKS);
    }
}

static void ph_tick_strict(void) {
    state.timing.tick++;
    snd_tick();
    if (now(state.intro.started)) { state.gamestate = GAMESTATE_INTRO; }
    if (now(state.game.started))  { state.gamestate = GAMESTATE_GAME; }
    if (state.gamestate == GAMESTATE_INTRO) { intro_tick(); } else { ph_game_tick_strict(); }
}

// Reuse the exact unmodified pacman_core.c API with ph_tick routed to ph_tick_strict.
#define ph_tick ph_tick_strict
#include "pacman_core.c"
#undef ph_tick

PM_API int pm_collision_mode(void) { return 1; }
