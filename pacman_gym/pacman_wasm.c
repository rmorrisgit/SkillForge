// WASM build of the same native core used by the Gymnasium env (pacman_core.c, unmodified).
// Adds only a static observation buffer so JavaScript can read pm_obs_t from linear memory.
// Build: python pacman_gym/build.py --wasm
#include "pacman_core.c"

static pm_obs_t pm_wasm_obs;

PM_API pm_obs_t* pm_obs_ptr(void) { return &pm_wasm_obs; }
PM_API void pm_reset_w(void) { pm_reset(&pm_wasm_obs); }
PM_API int pm_step_w(int action, int frame_skip) { return pm_step(action, frame_skip, &pm_wasm_obs); }
