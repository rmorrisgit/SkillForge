// WASM build of the strict-collision core (pacman_core_strict.c, collision_mode="strict").
// Keeps pacman_core.wasm (legacy) completely untouched.
// Build: python pacman_gym/build.py --wasm --strict
#include "pacman_core_strict.c"

static pm_obs_t pm_wasm_obs;

PM_API pm_obs_t* pm_obs_ptr(void) { return &pm_wasm_obs; }
PM_API void pm_reset_w(void) { pm_reset(&pm_wasm_obs); }
PM_API int pm_step_w(int action, int frame_skip) { return pm_step(action, frame_skip, &pm_wasm_obs); }
