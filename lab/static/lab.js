// SkillForge Lab Training page: configure and validate a run, queue it and watch it (manual replays are recorded on the Replay page, recorder.js).

let INFO = null;            // /api/info
let nameAuto = true;        // the run name follows the suggestion until the user types one
let lastPlan = null;
let validateSeq = 0;

// ---- form ------------------------------------------------------------------------------------------------------

// every reward term the form edits: the five core terms, then the optional ones of the Advanced reward configuration (skillforge/rewards.py)
function rewardTerms() { return [...INFO.reward_terms, ...(INFO.optional_reward_terms || [])]; }

function initMode() { return document.querySelector('input[name="init-mode"]:checked')?.value || "scratch"; }

function collectBcPipeline() {
    if (initMode() !== "bc") return null;
    const val = (id) => $(id)?.value ?? "";
    return {
        demos_dir: val("bc-demos-dir").trim(),
        demos: {
            pairs: val("bc-demo-pairs"),
            seed: val("bc-demo-seed"),
            segment: val("bc-demo-segment"),
            explore: val("bc-demo-explore"),
            fresh_share: val("bc-demo-fresh-share"),
            noop_max: val("bc-demo-noop-max"),
            rollout_policy: val("bc-demo-rollout-policy"),
            validation_mod: val("bc-demo-val-mod"),
            validation_rem: val("bc-demo-val-rem"),
            curriculum: {
                enabled: !!$("bc-curr-enabled")?.checked,
                probability: val("bc-curr-prob"),
                weight_later: val("bc-curr-later"),
                weight_danger: val("bc-curr-danger"),
            },
            planner: {
                depth: val("bc-planner-depth"),
                horizon: val("bc-planner-horizon"),
                aggregation: val("bc-planner-agg"),
            },
            teacher: {
                strategy: val("bc-teacher-strategy"),
                priority: val("bc-teacher-priority"),
            },
        },
        bc: {
            epochs: val("bc-epochs"),
            lr: val("bc-lr"),
            batch_size: val("bc-batch-size"),
            aux_prim_coef: val("bc-aux-prim-coef"),
            label_smooth: val("bc-label-smooth"),
            vf_coef: val("bc-vf-coef"),
            max_grad_norm: val("bc-max-grad-norm"),
            gamma: val("bc-gamma"),
            seed: val("bc-seed"),
            net_arch: val("bc-net-arch"),
        },
    };
}

function fillBcDefaults(pcfg) {
    const p = pcfg || INFO.pipeline_defaults || {};
    const d = p.demos || {}, cur = d.curriculum || {}, pl = d.planner || {}, te = d.teacher || {}, b = p.bc || {};
    const set = (id, v) => { if ($(id) && v !== undefined && v !== null) $(id).value = Array.isArray(v) ? JSON.stringify(v) : String(v); };
    set("bc-demo-pairs", d.pairs);
    set("bc-demo-seed", d.seed);
    set("bc-demo-segment", d.segment);
    set("bc-demo-explore", d.explore);
    set("bc-demo-fresh-share", d.fresh_share);
    set("bc-demo-noop-max", d.noop_max);
    set("bc-demo-rollout-policy", d.rollout_policy || "alternating");
    set("bc-demo-val-mod", d.validation_mod);
    set("bc-demo-val-rem", d.validation_rem);
    if ($("bc-curr-enabled")) $("bc-curr-enabled").checked = cur.enabled !== false;
    set("bc-curr-prob", cur.probability);
    set("bc-curr-later", cur.weight_later);
    set("bc-curr-danger", cur.weight_danger);
    set("bc-planner-depth", pl.depth);
    set("bc-planner-horizon", pl.horizon);
    set("bc-planner-agg", pl.aggregation || "fixed");
    set("bc-teacher-strategy", te.strategy || "priority");
    if ($("bc-teacher-priority")) {
        $("bc-teacher-priority").value = Array.isArray(te.priority) ? te.priority.join(", ") : (te.priority || "");
    }
    set("bc-epochs", b.epochs);
    set("bc-lr", b.lr);
    set("bc-batch-size", b.batch_size);
    set("bc-aux-prim-coef", b.aux_prim_coef);
    set("bc-label-smooth", b.label_smooth);
    set("bc-vf-coef", b.vf_coef);
    set("bc-max-grad-norm", b.max_grad_norm);
    set("bc-gamma", b.gamma);
    set("bc-seed", b.seed);
    set("bc-net-arch", b.net_arch || [256, 256]);
    if ($("bc-demos-dir")) $("bc-demos-dir").value = p.demos_dir || "";
}

function syncInitMode() {
    const bcSupported = variantId() === "hybrid_single_step";
    const bcRadio = $("init-bc-radio");
    if (bcRadio) {
        bcRadio.disabled = !bcSupported;
        $("init-bc-choice")?.classList.toggle("disabled", !bcSupported);
        if (!bcSupported && bcRadio.checked) {
            document.querySelector('input[name="init-mode"][value="scratch"]').checked = true;
        }
    }
    const mode = initMode();
    if ($("init-bc-why")) {
        $("init-bc-why").hidden = bcSupported;
        $("init-bc-why").textContent = "Behaviour cloning requires Single-step Hybrid PPO with a capability set.";
    }
    if ($("init-existing-box")) $("init-existing-box").hidden = mode !== "existing";
    if ($("bc-section")) $("bc-section").hidden = mode !== "bc";
    if ($("bc-priority-wrap")) $("bc-priority-wrap").hidden = $("bc-teacher-strategy")?.value === "planner";
    const m = selectedManifest();
    if ($("bc-priority-hint")) {
        $("bc-priority-hint").textContent = $("bc-teacher-strategy")?.value === "planner"
            ? "Planner-only teacher: labels all states with the primitive planner."
            : m ? `Manifest capabilities: ${m.skills.join(", ")}. Leave blank for manifest order, or list highest-priority first.`
                : "Select a capability set under Policy and capabilities.";
    }
    const hint = $("run-init-hint");
    if (hint) {
        hint.textContent = mode === "bc" ? "BC → PPO pipeline" : mode === "existing" ? "new run from existing weights" : "new model from scratch";
    }
}

function loadStrictV2Preset() {
    const p = INFO.pipeline_defaults;
    if (!p) return;
    document.querySelector('input[name="ppo-type"][value="hybrid_single_step"]').checked = true;
    onVariantChange();
    const targetMan = p.hybrid?.manifest || "";
    const m = INFO.manifests.find((x) => x.file === targetMan
        || x.manifest_hash === "634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a"
        || (x.skills?.length === 3 && x.skills.some((s) => String(s).startsWith("pred_002"))));
    if (m) $("manifest").value = m.id;
    $("allow-nonprod").checked = !!p.hybrid?.allow_non_production;
    if (p.pipeline?.objective && INFO.objectives.includes(p.pipeline.objective)) {
        $("objective").value = p.pipeline.objective;
        fillWeights();
    }
    $("timesteps").value = String(p.ppo?.total_timesteps ?? 50000);
    $("seed").value = String(p.ppo?.seed ?? 1);
    const setAdv = (k, v) => { const eln = $(`adv-${k}`); if (eln && v !== undefined) eln.value = typeof v === "string" ? JSON.stringify(v) : Array.isArray(v) ? JSON.stringify(v) : String(v); };
    setAdv("env.collision_mode", p.pipeline?.collision_mode || "strict");
    setAdv("mask.mode", p.pipeline?.mask_mode || "stationary");
    setAdv("train.n_envs", p.ppo?.n_envs);
    setAdv("train.checkpoint_freq", p.ppo?.checkpoint_freq);
    setAdv("eval.freq", p.ppo?.eval_freq);
    setAdv("eval.seed", p.ppo?.eval_seed);
    setAdv("ppo.learning_rate", p.ppo?.learning_rate);
    setAdv("ppo.n_steps", p.ppo?.n_steps);
    setAdv("ppo.batch_size", p.ppo?.batch_size);
    setAdv("ppo.n_epochs", p.ppo?.n_epochs);
    setAdv("ppo.gamma", p.ppo?.gamma);
    setAdv("ppo.gae_lambda", p.ppo?.gae_lambda);
    setAdv("ppo.clip_range", p.ppo?.clip_range);
    setAdv("ppo.ent_coef", p.ppo?.ent_coef);
    setAdv("ppo.vf_coef", p.ppo?.vf_coef);
    setAdv("ppo.max_grad_norm", p.ppo?.max_grad_norm);
    setAdv("policy.net_arch", p.ppo?.net_arch);
    setAdv("normalize.reward", p.ppo?.normalize_reward);
    setAdv("env.noop_max", p.ppo?.noop_max);
    setAdv("env.frame_skip", p.ppo?.frame_skip);
    setAdv("env.max_episode_steps", p.ppo?.max_episode_steps);
    fillBcDefaults(p);
    document.querySelector('input[name="init-mode"][value="bc"]').checked = true;
    showManifest();
    syncInitMode();
    nameAuto = true;
    $("name").value = "";
    markChanged();
    validate();
}

function spec() {
    const weights = {}, advanced = {};
    for (const t of rewardTerms()) weights[t] = $(`w-${t}`).value;
    for (const a of INFO.advanced) advanced[a.key] = $(`adv-${a.key}`).value;
    const mode = initMode();
    return {
        objective: $("objective").value, timesteps: $("timesteps").value, seed: $("seed").value,
        name: $("name").value.trim(), weights, advanced, extra_sets: extraSets(), live: $("live").checked,
        auto_replay: $("auto-replay").checked, hybrid: hybridSpec(), variant: variantId(),
        init_mode: mode,
        init_model_path: mode === "existing" ? ($("init-model-path")?.value || "").trim() : "",
        bc_pipeline: collectBcPipeline(),
    };
}

// The four explicit PPO policy variants (common.js MODEL_VARIANTS): standard, skill_aware, hybrid_single_step, hybrid_multi_step. Everything that needs
// a capability set (the three non-standard variants) is "hybrid" for the form's older logic: ppoType() is "standard" or "hybrid".
function variantId() { return document.querySelector('input[name="ppo-type"]:checked').value; }
function ppoType() { return variantId() === "standard" ? "standard" : "hybrid"; }
function variantInfo(id = variantId()) { return MODEL_VARIANTS.find((v) => v.id === id); }

// A variant choice sets the switches that make it: skill-aware = availability only and no option duration; single-step = duration 1;
// multi-step = a duration of 2 or more (20 when it was 1). The option-duration field is only live for multi-step.
function onVariantChange() {
    const v = variantId(), steps = $("hy-option-steps");
    $("hy-availability-only").checked = v === "skill_aware";
    if (v === "hybrid_multi_step") { if (optionSteps() < 2) steps.value = "20"; }
    else steps.value = "1";
    syncStepsField();
}

function syncStepsField() {
    const v = variantId(), steps = $("hy-option-steps");
    steps.disabled = v !== "hybrid_multi_step";
    steps.min = v === "hybrid_multi_step" ? "2" : "1";
    $("hy-steps-field").classList.toggle("disabled", steps.disabled);
    $("hy-steps-field").title = v === "skill_aware" ? "Not applicable: Skill-aware PPO never executes a capability."
        : v === "hybrid_single_step" ? "Not applicable: Single-step Hybrid PPO plays one primitive step per selection (hybrid.max_option_steps = 1)." : "";
    $("skill-aware-note").hidden = v !== "skill_aware";
}

// After "hybrid.<switch>=true" lines were absorbed (a loaded configuration, or lines typed in the extra settings): the variant they make.
function syncVariantFromSwitches() {
    if (ppoType() !== "hybrid") return;
    const id = $("hy-availability-only").checked ? "skill_aware" : optionSteps() > 1 ? "hybrid_multi_step" : "hybrid_single_step";
    document.querySelector(`input[name="ppo-type"][value="${id}"]`).checked = true;
    syncStepsField();
}

// ---- hybrid observation and control switches --------------------------------------------------------------------
// The switches own hybrid.skill_obs, hybrid.skill_obs_outcomes and hybrid.availability_only. They are sent the way they always were, as
// extra --set lines (appended after the user's own lines, where the server puts them when it loads a configuration), and only for a
// Hybrid PPO run: these keys need a manifest. A loaded "=true" line moves into its switch; "=false" lines and every other line stay
// in the text box as typed, so a configuration's command and training hash are unchanged.

const HY_SWITCHES = [["skill_obs", "hy-skill-obs"], ["skill_obs_outcomes", "hy-skill-obs-outcomes"], ["availability_only", "hy-availability-only"]];
const HY_LINE = /^\s*hybrid\.(skill_obs|skill_obs_outcomes|availability_only)\s*=\s*true\s*$/;

// hybrid.max_option_steps: the capability execution field (1 = single-step, sent as no line at all so single-step runs keep their command and hash)
const HY_STEPS_LINE = /^\s*hybrid\.max_option_steps\s*=\s*(\d+)\s*$/;
function optionSteps() {
    const n = Number($("hy-option-steps")?.value || 1);
    return Number.isInteger(n) && n >= 1 ? n : 1;
}

function switchSets() {
    if (ppoType() !== "hybrid") return [];
    const out = HY_SWITCHES.filter(([, id]) => $(id).checked).map(([k]) => `hybrid.${k}=true`);
    if (optionSteps() > 1) out.push(`hybrid.max_option_steps=${optionSteps()}`);        // Skill-aware PPO with a duration is reported by validation, not dropped
    return out;
}

function extraSets() {
    const own = $("extra-sets").value, sw = switchSets();
    if (!sw.length) return own;
    return [own.replace(/\s+$/, ""), ...sw].filter((s) => s !== "").join("\n");
}

// move "hybrid.<switch>=true" lines from the text box into their switches (Hybrid PPO only; a Standard run keeps them as typed)
function absorbSwitchLines() {
    if (ppoType() !== "hybrid") return false;
    const lines = $("extra-sets").value.split(/\r?\n/);
    const keep = [];
    let moved = false;
    for (const line of lines) {
        const m = line.match(HY_LINE), s = line.match(HY_STEPS_LINE);
        if (m) { $(HY_SWITCHES.find(([k]) => k === m[1])[1]).checked = true; moved = true; }
        else if (s && $("hy-option-steps")) { $("hy-option-steps").value = s[1]; moved = true; }
        else keep.push(line);
    }
    if (moved) { $("extra-sets").value = keep.join("\n").replace(/^\s+$/, ""); syncVariantFromSwitches(); }
    return moved;
}

function hybridSpec() {
    if (ppoType() !== "hybrid" || !$("manifest").value) return null;
    return { manifest: $("manifest").value, allow_non_production: $("allow-nonprod").checked };
}

function fillManifests() {
    const sel = $("manifest");
    sel.replaceChildren(...(INFO.manifests.length ? INFO.manifests.map((m) => el("option", { value: m.id },
        `${m.name || m.skills.join(", ") || "(no skills)"} · ${m.manifest_hash ? m.manifest_hash.slice(0, 12) : "?"}${m.production ? "" : " · non-production"}`))
        : [el("option", { value: "" }, "no skill manifests in runs/ (write one with: python -m skillforge.discovery library snapshot)")]));
    showManifest();
}

function selectedManifest() { return ppoType() === "hybrid" ? INFO.manifests.find((x) => x.id === $("manifest").value) : null; }

function showManifest() {
    const hybrid = ppoType() === "hybrid";
    syncStepsField();
    $("hybrid-fields").hidden = !hybrid;
    $("hy-obs").hidden = !hybrid;
    $("hy-obs-note").hidden = hybrid;
    const m = INFO.manifests.find((x) => x.id === $("manifest").value);
    $("manifest-info").textContent = !m ? "" : `${m.skills.length} capabilit${m.skills.length === 1 ? "y" : "ies"} (${m.skills.join(", ")}) · library ${m.library}` +
        `${m.tier ? " · tier " + m.tier : ""} · manifest ${m.manifest_hash?.slice(0, 12)}. The manifest hash becomes part of the training hash.`;
    $("manifest-info").title = m ? m.file : "";
    // explicit authorization is visible whenever the chosen set needs it, and never given automatically
    const needs = hybrid && m && !m.production;
    $("auth-note").hidden = !needs;
    if (needs) {
        const ok = $("allow-nonprod").checked;
        $("auth-note").className = `msg ${ok ? "info" : "warn"}`;
        $("auth-note").textContent = `This capability set is not a production manifest (${m.tier === "experimental" ? "experimental tier: also hybrid.allow_experimental" : "diagnostic, fixture, predictive or hand-written capabilities"}). ` +
            (ok ? "Authorized below; the run's metadata and training hash record it." : "Training with it needs your explicit authorization below.");
    }
    syncMask();
    showVariant();
    syncInitMode();
}

// Hybrid PPO needs the stationary action mask (unavailable capabilities are masked). The server adds mask.mode="stationary" when the form
// leaves it at the default; the field shows that value instead of "none", so what is displayed is what runs. Switching back to Standard PPO
// restores the default the Lab put there.
let maskAuto = false;
function syncMask() {
    const inp = $("adv-mask.mode");
    if (!inp) return;
    const def = INFO.advanced.find((a) => a.key === "mask.mode")?.default || '"none"';
    const norm = (v) => String(v).replace(/\s/g, "");
    if (ppoType() === "hybrid" && (norm(inp.value) === norm(def) || inp.value.trim() === "") && norm(def) === '"none"') {
        inp.value = '"stationary"';
        maskAuto = true;
    } else if (ppoType() !== "hybrid" && maskAuto && norm(inp.value) === '"stationary"') {
        inp.value = def;
        maskAuto = false;
    }
    const note = $("eff-mask.mode");
    if (note) {
        note.hidden = !(maskAuto && ppoType() === "hybrid");
        note.textContent = "Turned on because Hybrid PPO masks unavailable capabilities; Standard PPO turns it off again.";
    }
    showMaskChoice();
}

// What the chosen variant gives PPO: actions, observations, whether capabilities execute, predicted outcomes, manifest. A combination of the
// existing settings (hybrid.* and mask.mode), never a separate training implementation.
function variant() {
    const m = selectedManifest(), hybrid = ppoType() === "hybrid";
    const so = hybrid && $("hy-skill-obs").checked, out = hybrid && $("hy-skill-obs-outcomes").checked, avail = hybrid && $("hy-availability-only").checked;
    const n = m ? m.skills.length : 0;
    const name = variantInfo().label + (out ? " with predicted-outcome observations" : so ? " with capability observations" : "");
    const obs = ["the game-state features"];
    if (avail) obs.push(`one availability bit per capability (${n})`);
    if (so) obs.push("per capability: available or not, and the primitive action it would play now");
    if (out) obs.push("per capability: four simulated-outcome numbers of that action (zeros for reactive capabilities)");
    return {
        name, obs, observes: avail || so || out ? "yes (observation only)" : "no",
        selects: !hybrid || avail ? "no" : "yes",
        actions: !hybrid || avail ? "the 5 primitive actions" : `the 5 primitive actions and ${n || "the"} capabilit${n === 1 ? "y" : "ies"} of the set (unavailable ones masked)`,
        executes: !hybrid ? "no capabilities" : avail ? "no: capabilities are observed, never selected or executed"
            : optionSteps() > 1 ? `yes, as an option: a selected capability keeps control for up to ${optionSteps()} steps (until it returns None, its action is not allowed, a life is lost, a level clears or the episode ends), then PPO decides again`
            : "yes: selecting a capability plays its action for the current state, for one step (then PPO decides again)",
        outcomes: out ? "yes (hybrid.skill_obs_outcomes)" : "no",
        manifest: hybrid ? (m ? `${m.manifest_hash?.slice(0, 12)} · ${m.skills.join(", ")}` : "none chosen") : "none",
    };
}

function showVariant() {
    const v = variant();
    const row = (k, x) => el("tr", {}, el("td", { class: "key" }, k), el("td", {}, x));
    $("variant").replaceChildren(el("div", { class: "variant-name" }, v.name),
        el("table", { class: "data compact", id: "variant-table" }, el("tbody", {}, row("PPO can select", v.actions), row("PPO observes", v.obs.join("; ")),
            row("Capability observations", v.observes), row("Capabilities selectable", v.selects),
            row("Capabilities execute", v.executes), row("Predicted outcomes exposed", v.outcomes), row("Capability manifest", v.manifest))));
}

function setRunKind(text) { $("run-kind").textContent = text; }

function fillSaved(selected) {
    const sel = $("saved");
    sel.replaceChildren(el("option", { value: "" }, "configs/default.toml"),
        ...INFO.saved_configs.map((c) => el("option", { value: c.name, title: c.command || "" },
            `${c.name}${c.description ? " · " + c.description : ""}${c.policy_variant ? " · " + (MODEL_VARIANTS.find((v) => v.id === c.policy_variant)?.label || c.policy_variant) : ""}${c.init_mode === "bc" ? " · BC → PPO" : ""}`)));
    if (selected) sel.value = selected;
}

async function loadSaved() {
    const name = $("saved").value;
    if (!name) { location.href = "/experiments.html"; return; }
    let r;
    try { r = await api(`configs/${encodeURIComponent(name)}`); } catch (e) { toast(e.message); return; }
    loadedCtx = null; renderLoaded(null);
    applySpec(r.spec);
    setRunKind(`New run from saved configuration ${name}`);
    $("save-name").value = name; $("save-desc").value = r.config.description || "";
    await validate();
}

let saveOverwrite = false;   // set after the server reported an existing file; the next click replaces it
function resetSave() { saveOverwrite = false; $("save-config").textContent = "Save configuration"; }

async function saveConfig() {
    const name = $("save-name").value.trim();
    try {
        const r = await api("configs/save", { name, description: $("save-desc").value, spec: spec(), overwrite: saveOverwrite });
        toast(`Saved ${r.saved}`);
        resetSave();
        INFO.saved_configs = (await api("configs")).configs;
        fillSaved(name);
    } catch (e) {
        if (!saveOverwrite && /exists/.test(e.message)) { saveOverwrite = true; $("save-config").textContent = "Replace existing file"; }
        toast(e.message);
    }
}

function fillWeights() {
    const preset = INFO.presets[$("objective").value];
    for (const t of rewardTerms()) {
        $(`w-${t}`).value = preset[t];
        $(`wp-${t}`).textContent = `preset ${preset[t]}`;
    }
    markChanged();
}

// A count term next to the term that already pays for the same event (ghost and fruit: score's points; power_pellet: pellet) rewards it twice.
// That can be intended, so it is a note, not an error.
function showRewardOverlaps() {
    const box = $("reward-overlaps");
    if (!box) return;
    const num = (t) => Number($(`w-${t}`)?.value || 0);
    const notes = Object.entries(INFO.reward_overlaps || {}).filter(([t, other]) => num(t) !== 0 && num(other) !== 0)
        .map(([t, other]) => `${t} and ${other} both reward the same event (${other} already pays for it)`);
    box.textContent = notes.length ? "Note: " + notes.join("; ") + "." : "";
    box.hidden = !notes.length;
}

function markChanged() {
    const preset = INFO.presets[$("objective").value];
    for (const t of rewardTerms()) {
        const v = $(`w-${t}`).value.trim();
        $(`w-${t}`).classList.toggle("changed", !!preset && v !== "" && Number(v) !== preset[t]);     // no preset (loaded unknown objective): nothing to compare with
    }
    showRewardOverlaps();
    for (const a of INFO.advanced) {
        const inp = $(`adv-${a.key}`);
        inp.classList.toggle("changed", inp.value.trim() !== "" && inp.value.replace(/\s/g, "") !== a.default.replace(/\s/g, ""));
        syncSlider(a.key);
    }
    for (const [, id] of HY_SWITCHES) $(id).closest("label")?.classList.toggle("changed", $(id).checked);       // the availability-only switch has no label of its own: the Policy choice owns it
    $("hy-option-steps").classList.toggle("changed", optionSteps() > 1);
    $("extra-sets").classList.toggle("changed", $("extra-sets").value.trim() !== "");
    $("allow-nonprod").closest("label").classList.toggle("changed", $("allow-nonprod").checked);
    showMaskChoice();
    noteMore();
}

// Where each optional setting (/api/info "advanced", lab/server.py ADVANCED) is shown: [tab container, in the tab's collapsible "more" section,
// slider]. Display only: every setting stays in the form and in spec() wherever it is shown, and a collapsed section that holds a changed or
// invalid setting says so in its summary. Sliders exist only for continuous values; they write into the exact text box next to them, and only when moved.
const ADV_PLACE = {
    "mask.mode": ["adv-policy", false],
    "ppo.learning_rate": ["adv-ppo", false, { log: true, min: 1e-5, max: 1e-2 }],
    "ppo.ent_coef": ["adv-ppo", false, { min: 0, max: 0.1, step: 0.001 }],
    "ppo.gamma": ["adv-ppo", false, { min: 0.9, max: 0.9999, step: 0.0001 }],
    "ppo.gae_lambda": ["adv-ppo", true, { min: 0.8, max: 1, step: 0.005 }],
    "ppo.clip_range": ["adv-ppo", true, { min: 0.05, max: 0.5, step: 0.01 }],
    "ppo.vf_coef": ["adv-ppo", true, { min: 0.05, max: 1.5, step: 0.05 }],
    "train.n_envs": ["adv-ppo", false],
    "ppo.n_steps": ["adv-ppo", true], "ppo.batch_size": ["adv-ppo", true], "ppo.n_epochs": ["adv-ppo", true],
    "ppo.max_grad_norm": ["adv-ppo", true], "policy.net_arch": ["adv-ppo", true], "normalize.reward": ["adv-ppo", true],
    "env.noop_max": ["adv-obs", false], "env.frame_skip": ["adv-obs", true], "env.max_episode_steps": ["adv-obs", true],
    "eval.freq": ["adv-eval", false], "eval.seed": ["adv-eval", true], "train.checkpoint_freq": ["adv-ckpt", false],   // standard: the Lab starts it at 200k, unlike default.toml
};

function sliderPos(s, v) { return s.log ? Math.log10(v) : v; }
function sliderValue(s, pos) {
    if (s.log) return String(Number((10 ** pos).toPrecision(2)));
    const d = Math.max(0, -Math.floor(Math.log10(s.step)));
    return String(Number(Number(pos).toFixed(d)));
}

// the slider follows the text box (never the other way round, except when the slider itself is moved)
function syncSlider(key) {
    const r = $(`sl-${key}`);
    if (!r) return;
    const v = Number($(`adv-${key}`).value);
    const s = ADV_PLACE[key][2];
    r.disabled = !(isFinite(v) && $(`adv-${key}`).value.trim() !== "" && (!s.log || v > 0));
    if (!r.disabled) r.value = String(sliderPos(s, Math.min(Math.max(v, s.min), s.max)));
    r.classList.toggle("out", !r.disabled && (v < s.min || v > s.max));
}

const MORE_LABEL = { "adv-ppo": "More PPO settings (rollout, optimisation, network, reward normalisation)",
                     "adv-obs": "More environment settings (frame skip, episode length)", "adv-eval": "More evaluation settings (evaluation seed)" };

// Action masking (mask.mode): a toggle switch over the hidden text field that holds the value spec() sends ('"none"' or '"stationary"', TOML
// text as before). The field stays the one source of truth: syncMask() sets it for Hybrid PPO, applySpec() fills it from a loaded configuration,
// validation marks it, and showMaskChoice() makes the switch show it (on = stationary). Flipping the switch writes the field and fires its input
// event, so the form's usual handling applies (the user's own choice: no automatic switch back, changed marks, validation, command).
const MASK_OPTIONS = [['"none"', "no masking"], ['"stationary"', "masking"]];          // names in the "the run uses …" note
function maskField(a) {
    const input = el("input", { type: "text", id: "adv-mask.mode", value: a.start ?? a.default, hidden: true, tabindex: "-1", "aria-hidden": "true", "data-shown-by": "mask-field" });
    const def = String(a.default).replace(/"/g, "");
    const tip = helpTip("action masking",
        el("p", {}, el("b", {}, "On"), " (", el("code", {}, "stationary"), ", MaskablePPO): while Pac-Man is stopped against a wall, only the directions he can move into ",
            "are allowed, so a no-op or a blocked direction cannot keep him standing still. Early turns while he moves are untouched. ",
            el("b", {}, "Off"), " (", el("code", {}, "none"), "): PPO chooses from all five actions at every step."),
        el("p", {}, "Hybrid PPO needs masking (unavailable capabilities are masked), so the Lab turns it on for a Hybrid PPO run and off again for Standard PPO. ",
            "Configuration key ", el("code", {}, "mask.mode"), ", default ", el("code", {}, def), "; changes the training hash."));
    const tipId = tip.querySelector(".help-pop").id;
    const sw = el("input", { type: "checkbox", class: "switch", role: "switch", id: "mask-switch", name: "mask-mode", "aria-describedby": tipId });
    // the switch's label is not a <label class="check">: .changed goes on the field (badges count the hidden input once)
    const box = el("div", { class: "adv-field mask-field", id: "mask-field" },
        el("div", { class: "check-row" }, el("label", { class: "mask-toggle", for: "mask-switch" }, sw, el("span", { class: "lbl", id: "mask-lbl" }, "Action masking")), tip),
        input,
        el("small", { class: "eff", id: "eff-mask.mode", hidden: true }),
        el("small", { class: "mask-custom", id: "mask-custom", hidden: true }));
    sw.addEventListener("change", () => {
        input.value = sw.checked ? '"stationary"' : '"none"';
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    return box;
}

// the switch shows the hidden field's value; a value that is neither mode (typed in a saved configuration) shows off and says so
function showMaskChoice() {
    const inp = $("adv-mask.mode"), sw = $("mask-switch");
    if (!inp || !sw) return;
    // either TOML string form ("stationary" or 'stationary', as a saved configuration may write it) is the same mode
    const v = inp.value.trim().replace(/^'([^']*)'$/, '"$1"').replace(/\s/g, "");
    const known = v === '"stationary"' || v === '"none"';
    sw.checked = v === '"stationary"';
    $("mask-field").classList.toggle("changed", inp.classList.contains("changed"));
    const c = $("mask-custom");
    c.hidden = known;
    c.textContent = known ? "" : `The current value ${inp.value.trim() || "(empty)"} is not a supported mode (none or stationary); switch masking on or off.`;
}

function advField(a) {
    if (a.key === "mask.mode") return maskField(a);
    const [, , s] = ADV_PLACE[a.key] || ["adv-grid", false];
    const input = el("input", { type: "text", id: `adv-${a.key}`, value: a.start ?? a.default, spellcheck: "false" });
    let control = input;
    if (s) {
        const range = el("input", { type: "range", id: `sl-${a.key}`, class: "adv-slider", "aria-label": `${a.key} slider`,
                                    min: sliderPos(s, s.min), max: sliderPos(s, s.max), step: s.log ? 0.01 : s.step });
        range.addEventListener("input", () => { input.value = sliderValue(s, Number(range.value)); });
        control = el("div", { class: "adv-pair" }, input, range);
    }
    // the key is the label; what it does and its default are in the help tooltip beside it
    return el("div", { class: "adv-field" },
        el("div", { class: "adv-head" }, el("label", { class: "adv-key", for: `adv-${a.key}` }, a.key),
            helpTip(a.key, el("p", {}, a.help), el("p", {}, "Default ", el("code", {}, a.default), "."))),
        control, el("small", { class: "eff", id: `eff-${a.key}`, hidden: true }));
}

// the collapsible "more settings" section of a tab (created once, right after the tab's main grid)
function moreBox(container) {
    let d = $(`${container}-more`);
    if (!d) {
        d = el("details", { class: "advanced more", id: `${container}-more` }, el("summary", {}, MORE_LABEL[container] || "More settings",
              el("span", { class: "more-note", id: `${container}-more-note` })), el("div", { class: "adv-grid" }));
        $(container).after(d);
    }
    return d.querySelector(".adv-grid");
}

// a collapsed section never hides a change silently: its summary counts changed and invalid settings
function noteMore() {
    for (const d of document.querySelectorAll("details.more")) {
        const ch = d.querySelectorAll("input.changed").length, bad = d.querySelectorAll("input.has-error").length;
        d.querySelector(".more-note").textContent = bad ? ` · ${bad} with a problem` : ch ? ` · ${ch} changed` : "";
        d.classList.toggle("bad", bad > 0);
    }
}

function buildForm() {
    const obj = $("objective");
    for (const o of INFO.objectives) obj.append(el("option", { value: o }, o));
    obj.value = INFO.default_objective;
    const w = $("weights");
    for (const t of INFO.reward_terms) {
        w.append(el("label", { title: INFO.reward_term_help?.[t] || "" }, el("span", {}, t, el("em", { id: `wp-${t}` })),
                    el("input", { type: "number", step: "any", id: `w-${t}` })));
    }
    // Advanced reward configuration: the optional terms (0 in every preset; a non-zero weight is passed as --set and recorded in meta.json)
    const wa = $("weights-advanced");
    for (const t of INFO.optional_reward_terms || []) {
        wa.append(el("label", { title: INFO.reward_term_help?.[t] || "" }, el("span", {}, t, el("em", { id: `wp-${t}` })),
                     el("input", { type: "number", step: "any", id: `w-${t}` }),
                     el("small", { class: "hint", style: "display:block" }, INFO.reward_term_help?.[t] || "")));
    }
    $("reward-advanced").hidden = !(INFO.optional_reward_terms || []).length;
    for (const a of INFO.advanced) {
        const [where, more] = ADV_PLACE[a.key] || ["adv-grid", false];
        (more ? moreBox(where) : $(where)).append(advField(a));
    }
    $("adv-grid-sec").hidden = !$("adv-grid").children.length;
    $("extra-sets").addEventListener("change", () => { if (absorbSwitchLines()) { markChanged(); scheduleValidate(); } });
    $("timesteps").value = INFO.default_timesteps;
    $("seed").value = INFO.default_seed;
    fillWeights();
    fillManifests();
    fillSaved();
    fillBcDefaults(INFO.pipeline_defaults);
    if ($("init-model-select")) {
        $("init-model-select").replaceChildren(
            el("option", { value: "" }, "Custom path…"),
            ...(INFO.init_models || []).map((m) => el("option", { value: m.path }, `${m.name} (${m.policy}, ${m.collision_mode}${m.source === "reference" ? ", reference" : ""})`))
        );
        $("init-model-select").addEventListener("change", () => {
            if ($("init-model-select").value) $("init-model-path").value = $("init-model-select").value;
            scheduleValidate();
        });
    }
    document.querySelectorAll('input[name="init-mode"]').forEach((r) => r.addEventListener("change", () => {
        syncInitMode(); scheduleValidate();
    }));
    $("bc-teacher-strategy")?.addEventListener("change", () => { syncInitMode(); scheduleValidate(); });
    $("bc-load-preset")?.addEventListener("click", loadStrictV2Preset);
    syncInitMode();
    document.querySelectorAll('input[name="ppo-type"]').forEach((r) => r.addEventListener("change", () => {
        onVariantChange(); absorbSwitchLines(); showManifest(); markChanged(); scheduleValidate();
    }));
    $("manifest").addEventListener("change", showManifest);
    $("load-saved").addEventListener("click", loadSaved);
    $("save-config").addEventListener("click", saveConfig);
    $("save-name").addEventListener("input", resetSave);

    obj.addEventListener("change", () => { fillWeights(); scheduleValidate(); });
    $("reset-weights").addEventListener("click", () => { fillWeights(); scheduleValidate(); });
    $("view-reward-impl")?.addEventListener("click", openRewardImplModal);
    document.querySelectorAll("[data-steps]").forEach((b) => b.addEventListener("click", () => {
        $("timesteps").value = b.dataset.steps; scheduleValidate();
    }));
    $("name").addEventListener("input", () => { nameAuto = $("name").value.trim() === ""; scheduleValidate(); });
    $("suggest-name").addEventListener("click", () => { nameAuto = true; $("name").value = ""; validate(); });
    $("new-run").addEventListener("input", (ev) => {
        if (ev.target.name === "mask-mode") return;                         // the Action masking switch writes adv-mask.mode and fires its input event
        if (ev.target.id === "adv-mask.mode") maskAuto = false;             // the user's own mask setting is left alone
        if (ev.target.id !== "name") { markChanged(); scheduleValidate(); }
        if (ev.target.type === "checkbox" || ev.target.id === "manifest") showManifest();
    });
    $("validate").addEventListener("click", () => validate());
    $("copy-command").addEventListener("click", () => lastPlan && copyText(lastPlan.command));
    $("add-queue").addEventListener("click", addToQueue);
}

let rewardImplModal = null;
async function openRewardImplModal() {
    if (rewardImplModal) return;
    const trigger = $("view-reward-impl");
    const close = () => {
        if (!rewardImplModal) return;
        const { back, onKey } = rewardImplModal;
        rewardImplModal = null;
        document.removeEventListener("keydown", onKey);
        document.body.classList.remove("sk-modal-open");
        back.remove();
        trigger?.focus();
    };
    const closeBtn = el("button", { class: "sk-m-close", type: "button", "aria-label": "Close", title: "Close (Esc)", onclick: close }, "×");
    const pathTag = el("span", { class: "tag mono" }, "skillforge/rewards.py");
    const head = el("div", { class: "sk-m-head" },
        el("div", { class: "sk-m-titles" },
            el("h2", { id: "rew-impl-title" }, "Reward implementation", pathTag),
            el("div", { class: "hint sk-m-sub" }, "Current reward implementation used for new training runs (read-only).")),
        closeBtn);
    const body = el("div", { class: "sk-m-body rew-modal-body" }, el("div", { class: "empty" }, "Loading current reward implementation…"));
    const modal = el("div", { class: "sk-modal", role: "dialog", "aria-modal": "true", "aria-labelledby": "rew-impl-title" }, head, body);
    const back = el("div", { class: "sk-backdrop", id: "reward-impl-modal" }, modal);
    const onKey = (ev) => { if (ev.key === "Escape") close(); };
    back.addEventListener("click", (ev) => { if (ev.target === back) close(); });
    document.addEventListener("keydown", onKey);
    document.body.classList.add("sk-modal-open");
    document.body.append(back);
    rewardImplModal = { back, onKey };
    closeBtn.focus();

    let data;
    try {
        data = await api("reward-source");
    } catch (err) {
        if (!rewardImplModal || rewardImplModal.back !== back) return;
        body.replaceChildren(el("div", { class: "msg bad" }, err.message || "Could not load the current reward implementation."));
        return;
    }
    if (!rewardImplModal || rewardImplModal.back !== back) return;
    if (!data?.available || !data.source) {
        body.replaceChildren(el("div", { class: "msg bad" }, data?.reason || "Current reward implementation is unavailable."));
        return;
    }
    if (data.path) pathTag.textContent = data.path;
    const lineCount = data.lines || String(data.source).replace(/\r\n/g, "\n").split("\n").length;
    body.replaceChildren(sourceViewer(data.source, {
        ariaLabel: "Current reward implementation (read only)",
        note: `${lineCount} lines · read-only · current training implementation`,
    }));
}

let vTimer = null;
function scheduleValidate() { clearTimeout(vTimer); vTimer = setTimeout(validate, 350); }

async function validate() {
    const seq = ++validateSeq;
    let plan;
    try { plan = await api("validate", spec()); }
    catch (e) { showValidation({ ok: false, errors: [e.message], warnings: [] }); return; }
    if (seq !== validateSeq) return;
    if (nameAuto && plan.suggested_name && plan.suggested_name !== $("name").value) {
        $("name").value = plan.suggested_name;
        return validate();
    }
    lastPlan = plan;
    showValidation(plan);
}

// The setting a validation message is about (the server's messages name their key), or null. Used to mark the setting and to jump to it.
function fieldForError(msg) {
    const m = (re) => msg.match(re);
    let x;
    if ((x = m(/reward weight '(\w+)'/))) return $(`w-${x[1]}`);
    if ((x = m(/^([a-z_]+\.[a-z_.]+): .* is not a valid value/))) return $(`adv-${x[1]}`);
    if (/hybrid\.skill_obs_outcomes/.test(msg)) return $("hy-skill-obs-outcomes");
    if (/hybrid\.skill_obs\b/.test(msg)) return $("hy-skill-obs");
    if (/not a production manifest|allow_non_production|Allow non-production/.test(msg)) return $("allow-nonprod");
    if (/needs a capability set|capability set with at least one|uses no capability set/.test(msg)) return ppoType() === "standard" ? $("ppo-type") : $("manifest");
    if (/max_option_steps|option duration/.test(msg)) return $("hy-option-steps");
    if (/PPO|availability_only/.test(msg) && /Skill-aware|Single-step|Multi-step|these settings make/.test(msg)) return $("ppo-type");
    if (/skill manifest|hybrid\.manifest needs/.test(msg)) return /mask/.test(msg) ? $("adv-mask.mode") : $("manifest");
    if (/^objective must/.test(msg)) return $("objective");
    if (/^timesteps|train\.total_timesteps/.test(msg)) return $("timesteps");
    if (/^seed must/.test(msg)) return $("seed");
    if (/run name|^runs\/.* already exists|already in the queue/.test(msg)) return $("name");
    if (/extra --set line|--set '|unknown keys|no section/.test(msg)) return $("extra-sets");
    for (const a of INFO.advanced) if (msg.includes(a.key)) return $(`adv-${a.key}`);
    return null;
}

function errorItem(msg) {
    const f = fieldForError(msg);
    if (!f) return el("li", {}, msg);
    (f.closest("label") || f).classList.add("has-error");
    f.classList.add("has-error");
    // a hidden value field shown by another control (Action masking): mark that control, and go to its chosen (or first) option
    const shown = f.dataset.shownBy ? $(f.dataset.shownBy) : null;
    if (shown) shown.classList.add("has-error");
    const target = shown ? shown.querySelector("input:not([hidden])") || shown : f;
    const group = f.closest("[data-group]")?.dataset.group;                 // Setup, Training settings or Evaluation
    const sec = f.closest("[data-section]")?.dataset.section;
    return el("li", {}, msg, el("button", { class: "link goto", type: "button", onclick: () => window.SFShell?.reveal(target) },
        `Go to the setting${group ? ` (${group}${sec ? ` › ${sec}` : ""})` : ""}`));
}

// what each setting will actually be (the server's resolved configuration), next to fields whose shown value differs from it
function showEffective(plan) {
    const norm = (v) => String(v ?? "").replace(/\s/g, "");
    for (const a of INFO.advanced) {
        const note = $(`eff-${a.key}`), eff = plan.effective?.[a.key];
        if (!note || eff === undefined || (a.key === "mask.mode" && maskAuto && ppoType() === "hybrid")) continue;
        const shown = norm($(`adv-${a.key}`).value);
        const same = shown === norm(eff) || (shown !== "" && isFinite(Number(shown)) && isFinite(Number(eff)) && Number(shown) === Number(eff));
        // Action masking names its modes as its options do (Hybrid PPO with No masking still runs masked: the server adds stationary)
        const show = (v) => (a.key === "mask.mode" ? MASK_OPTIONS.find(([m]) => norm(m) === norm(v))?.[1] ?? v : v);
        const t = shown === "" ? `empty: the run uses ${show(eff)}` : !same ? `the run uses ${show(eff)}${a.key === "mask.mode" && ppoType() === "hybrid" ? " (Hybrid PPO needs it)" : ""}` : "";
        note.textContent = t;
        note.hidden = !t;
    }
}

// Model initialization (General): "Train from scratch" unless the configuration sets train.init_model; then the source weights and,
// when the artifact's own metadata verifies it, whether they are behaviour-cloned or existing PPO weights (plan.init_model, server-side)
function showInit(plan) {
    const detail = $("init-detail"), hint = $("run-init-hint");
    if (!detail || !plan) return;
    if (plan.init_mode === "bc") {
        const pv = plan.pipeline_preview || {};
        detail.textContent = pv.manifest_hash
            ? `Pipeline: ${fmt.int(pv.demos_pairs)} demos → ${pv.bc_epochs} BC epochs → ${fmt.steps(pv.ppo_timesteps)} PPO steps (${pv.collision_mode} collision mode, ${pv.n_capabilities} capabilities)`
            : "";
        detail.hidden = !detail.textContent;
        if (hint) hint.textContent = "BC → PPO pipeline";
        return;
    }
    if (plan.resolved == null) return;
    const init = plan.init_model;
    if (!init) {
        detail.hidden = true; detail.textContent = "";
        if (hint) hint.textContent = "new model from scratch";
        return;
    }
    const kind = init.kind === "behaviour_cloning" ? "Behaviour-cloned weights" : init.kind === "ppo" ? "Existing PPO weights"
        : init.kind === "action_expansion" ? "Action-expansion warm-start weights" : null;
    const bits = [];
    bits.push(`Source: ${init.path}`);
    if (kind) bits.push(`${kind}${init.source_run ? ` from ${init.source_run}${init.source_checkpoint && init.source_checkpoint !== "final" ? ` (checkpoint ${fmt.int(init.source_checkpoint)})` : ""}` : ""} (verified from its metadata)`);
    else bits.push(init.exists === false ? "The file is not on this machine, so its origin cannot be verified" : "Origin not verified: whether these are behaviour-cloned or PPO weights is unknown");
    if (init.kind === "behaviour_cloning" && init.bc_samples != null) bits.push(`${fmt.int(init.bc_samples)} BC samples (not PPO steps)`);
    if (init.ppo_steps != null && init.ppo_steps > 0) bits.push(`carries ${fmt.int(init.ppo_steps)} PPO steps`);
    detail.textContent = bits.join(" · ");
    detail.hidden = false;
    if (hint) hint.textContent = "new run from existing weights";
}

function showValidation(plan) {
    showInit(plan);
    const box = $("validation");
    box.innerHTML = "";
    document.querySelectorAll("#new-run .has-error").forEach((n) => n.classList.remove("has-error"));
    if (plan.errors?.length) box.append(el("div", { class: "msg bad" }, el("ul", {}, plan.errors.map(errorItem))));
    if (plan.ok) showEffective(plan);
    noteMore();
    if (plan.name_queued) box.append(el("div", { class: "msg bad" }, `A run named ${plan.name} is already in the queue.`));
    if (plan.warnings?.length) box.append(el("div", { class: "msg warn" }, el("ul", {}, plan.warnings.map((e) => el("li", {}, e)))));
    if (plan.ok && !plan.name_queued) {
        if (plan.init_mode === "bc") {
            const pv = plan.pipeline_preview || {};
            const w = plan.resolved?.reward?.weights || {};
            const nonzero = Object.entries(w).filter(([, v]) => v !== 0).map(([k, v]) => `${k} ${v}`).join(" · ") || "all zero";
            box.append(el("div", { class: "msg ok" },
                `Valid: BC → PPO pipeline ready. ${fmt.int(pv.demos_pairs)} demonstrations → ${pv.bc_epochs} BC epochs → ${fmt.steps(pv.ppo_timesteps)} PPO steps (${pv.n_capabilities} capabilities, ${pv.collision_mode} collision mode). Weights: ${nonzero}.`));
        } else {
            const w = plan.resolved.reward.weights;
            const nonzero = Object.entries(w).filter(([, v]) => v !== 0).map(([k, v]) => `${k} ${v}`).join(" · ") || "all zero";
            const kind = modelClassLabel(plan.classification) + (plan.hybrid ? ` with ${plan.hybrid.manifest.skills.length} capabilit${plan.hybrid.manifest.skills.length === 1 ? "y" : "ies"}` : "");
            box.append(el("div", { class: "msg ok" }, `Valid: load_config accepted these settings. ${kind}. Weights: ${nonzero}.`));
        }
    }
    $("command").querySelector("span").textContent = plan.command || "";
    $("add-queue").disabled = !(plan.ok && !plan.name_queued);
    const nErr = (plan.errors?.length || 0) + (plan.name_queued ? 1 : 0), nWarn = plan.warnings?.length || 0;
    if (plan.name_queued) $("name").classList.add("has-error");
    $("action-status").textContent = nErr ? `${nErr} problem${nErr > 1 ? "s" : ""} to fix (see above; each links to its setting)` : plan.ok
        ? `Valid · ${plan.name}${nWarn ? ` · ${nWarn} warning${nWarn > 1 ? "s" : ""}` : ""}` : "";
    $("action-status").className = nErr ? "hint bad-text" : nWarn ? "hint warn-text" : "hint";
    showSummary(plan);
    if (loadedCtx) renderLoaded(plan.ok ? plan : null);
}

// one line in the General section with what the other sections set, so nothing that matters is out of sight
function showSummary(plan) {
    const hybrid = ppoType() === "hybrid";
    const m = hybrid ? INFO.manifests.find((x) => x.id === $("manifest").value) : null;
    const sw = switchSets().map((s) => s.replace(/^hybrid\.|=true$/g, "")).map((s) => s.replace(/^max_option_steps=(\d+)$/, "options up to $1 steps"));
    const changedAdv = INFO.advanced.filter((a) => $(`adv-${a.key}`).classList.contains("changed")).map((a) => a.key);
    const bits = [hybrid ? `${variantInfo().label} · ${m ? `${m.skills.length} capabilit${m.skills.length === 1 ? "y" : "ies"}` : "no capability set"}${sw.length ? ` · ${sw.join(", ")}` : ""}` : variantInfo().label,
                  `objective ${$("objective").value}`];
    if (changedAdv.length) bits.push(`changed: ${changedAdv.join(", ")}`);
    if (plan?.training_hash) bits.push(`training hash ${plan.training_hash}`);
    $("exp-summary").textContent = bits.join(" · ");
}

async function addToQueue() {
    $("add-queue").disabled = true;
    try {
        const job = await api("queue", spec());
        toast(`Queued ${job.name}`);
        if (!nameAuto) { nameAuto = true; $("name").value = ""; }
        await refreshState();
    } catch (e) { toast(e.message); }
    validate();
}

// ---- queue -----------------------------------------------------------------------------------------------------

async function refreshState() {
    let st;
    try { st = await api("state"); $("server-status").textContent = ""; }
    catch { $("server-status").textContent = "server not reachable"; window.SFShell?.stateError(); return; }
    window.SFShell?.state(st);
    $("pause").checked = st.paused;
    renderQueue(st.train_jobs, st.paused);
    const finishedNow = st.train_jobs.filter((j) => j.finished).length;
    if (finishedNow !== refreshState._finished) { refreshState._finished = finishedNow; if (nameAuto) validate(); }
}

function jobButtons(job, kind) {
    const b = [terminalButton({ job: job.id })];
    if (job.status === "queued") {
        b.push(el("button", { class: "small", title: "move up", onclick: () => act(job, "up") }, "↑"));
        b.push(el("button", { class: "small", title: "move down", onclick: () => act(job, "down") }, "↓"));
        b.push(el("button", { class: "small danger", onclick: () => act(job, "remove") }, "Remove"));
    } else if (job.status === "running") {
        const stop = el("button", { class: "small danger" }, "Stop");
        armedClick(stop, () => act(job, "stop"));
        b.push(stop);
    } else {
        if (kind === "train" && job.status === "done") {
            if (job.replay?.file) {
                b.push(el("a", { class: "small btn", href: `/replay.html?replay=${encodeURIComponent(job.replay.file)}`, target: "_blank", rel: "noopener",
                                 title: "the replay recorded automatically after training" }, "Watch replay"));
            }
            b.push(el("a", { class: "small btn", href: `/compare.html?runs=${encodeURIComponent(job.name)}` }, "Compare"));
            b.push(el("a", { class: "small btn", href: recordReplayUrl(job.name), title: "Opens Replay › Record replay with this run selected" }, "Record replay"));
            // the trained policy is a research asset: weaknesses for failure-driven discovery, and the policy capabilities are evaluated against
            b.push(el("a", { class: "small btn", href: `/library.html?id=${encodeURIComponent("local:" + job.name)}&analyze=1`,
                             title: "Model Library: measure this policy's weaknesses (failure evidence) for failure-driven discovery" }, "Analyze weaknesses"));
            b.push(el("a", { class: "small btn", href: `/evaluation.html?run=${encodeURIComponent(job.name)}`,
                             title: "Evaluate capabilities against this policy (counterfactual, no retraining); for a Hybrid PPO run, analyse its own capability selection" }, "Evaluate capabilities"));
        }
        b.push(el("button", { class: "small", onclick: () => act(job, "remove") }, "Dismiss"));
    }
    return el("div", { class: "actions" }, b);
}

async function act(job, action) {
    try { await api(`jobs/${job.id}/${action}`, {}); }
    catch (e) { toast(e.message); }
    refreshState();
}

const jobCache = new Map();   // id -> {sig, node}

function renderQueue(jobs, paused) {
    const box = $("queue");
    if (!jobs.length) { box.innerHTML = ""; box.append(el("div", { class: "empty" }, "No runs queued. Configure a run and press Add to queue.")); jobCache.clear(); return; }
    const nodes = [];
    for (const job of jobs) {
        // the running card's signature leaves out the log tail and the evaluation history it no longer shows, so it redraws only when its numbers change
        const p = job.progress;
        const sig = JSON.stringify(job.status === "running"
            ? [job.id, job.name, job.status, job.info, p && [p.stage, p.stage_current, p.stage_total, p.stage_detail, p.timesteps, p.total, p.fps, Math.round(p.elapsed || 0), p.eta_seconds && Math.round(p.eta_seconds)]]
            : [{ ...job, log_tail: undefined }, paused]);
        let c = jobCache.get(job.id);
        if (!c || c.sig !== sig) {
            const node = job.status === "running" ? renderRunning(job) : renderJob(job, paused);
            c = { sig, node };
            jobCache.set(job.id, c);
        }
        nodes.push(c.node);
    }
    for (const id of [...jobCache.keys()]) if (!jobs.some((j) => j.id === id)) jobCache.delete(id);
    if (nodes.length !== box.children.length || nodes.some((n, i) => box.children[i] !== n)) box.replaceChildren(...nodes);
}

function jobMeta(job) {
    const i = job.info || {};
    const bits = [`${i.objective} · ${fmt.steps(i.timesteps)} · seed ${i.seed}`];
    if (i.sets?.length) bits.push(`${i.sets.length} override${i.sets.length > 1 ? "s" : ""}`);
    if (job.status === "queued") bits.push(`queued ${fmt.time(job.created)}`);
    if (job.finished && job.started) bits.push(`${fmt.dur(job.finished - job.started)}`);
    if (job.exit_code !== null && job.exit_code !== undefined) bits.push(`exit code ${job.exit_code}`);
    return bits.join(" · ");
}

// the automatic replay of a finished training run: its own job, so a failure here says nothing about the training
function replayLine(r) {
    if (r.status === "queued" || r.status === "running") return el("div", { class: "hint", style: "margin-top:6px" }, `Recording a replay of the final model (${r.status})…`);
    if (r.file) return el("div", { class: "hint", style: "margin-top:6px" }, `Replay saved as ${r.file} and listed in the `, el("a", { href: "/library.html" }, "Model Library"), ".");
    if (r.status === "dismissed") return null;
    return el("div", { class: "hint", style: "margin-top:6px;color:var(--warn)" },
        `Training finished successfully, but the automatic replay was not saved (${r.status === "not_started" ? "not started" : r.status}${r.error ? ": " + r.error : ""}). You can record one on the Replay page (Record replay).`);
}

function renderJob(job, paused) {
    const status = job.status === "queued" && paused ? "queued (paused)" : job.status;
    const node = el("div", { class: `job ${job.status}` },
        el("div", { class: "head" }, el("span", { class: `badge ${job.status}` }, status), el("span", { class: "name" }, job.name),
           el("span", { class: "meta" }, jobMeta(job)), jobButtons(job, "train")),
        el("div", { class: "cmdline" }, job.command),
        job.error ? el("div", { class: "err" }, job.error) : null,
        job.status === "done" && job.replay ? replayLine(job.replay) : null,
        job.status === "stopped" ? el("div", { class: "hint", style: "margin-top:6px" },
            `Stopped. The partial folder runs/${job.name} stays on disk (no train_summary.json); delete it before reusing the name.`) : null);
    return node;
}

// A running training job, as a compact summary: name, status, progress and its speed. Evaluations, learning curves and health are on
// the Runs page (Watch training); the raw output is in the Lab terminal (View in Terminal). The numbers are the server's
// live_progress(), the same source the Runs page's live tiles use.
function renderRunning(job) {
    const p = job.progress || {};
    const has = (v) => v !== null && v !== undefined;
    const isPipe = job.info?.init_mode === "bc" || !!p.stage;
    let progressLabel = "Timesteps", progressVal = has(p.timesteps) ? `${fmt.int(p.timesteps)} / ${fmt.steps(p.total)}` : "starting…";
    if (isPipe && (p.stage === "demos" || p.stage === "bc")) {
        progressLabel = p.stage === "demos" ? "Demos" : "BC epochs";
        progressVal = has(p.stage_current) && has(p.stage_total) ? `${fmt.int(p.stage_current)} / ${fmt.int(p.stage_total)}` : "starting…";
    } else if (isPipe && (p.stage === "validation" || p.stage === "evaluation")) {
        progressLabel = "Stage";
        progressVal = p.stage_label || p.stage;
    }
    return el("div", { class: "job running compact" },
        el("div", { class: "head" }, el("span", { class: "badge running" }, isPipe && p.stage_label ? `running · ${p.stage_label}` : "running"), el("span", { class: "name" }, job.name),
           el("span", { class: "meta" }, jobMeta(job)),
           el("a", { class: "btn small", href: `/runs.html?run=${encodeURIComponent(job.name)}&tab=training`,
                     title: "Progress, evaluations, learning curves and training health of this run (Runs › Training stats)" }, "Watch training"),
           jobButtons(job, "train")),
        el("div", { class: "progress" }, el("div", { style: `width:${(100 * (p.fraction || 0)).toFixed(1)}%` })),
        isPipe && p.stage_detail ? el("div", { class: "hint", style: "margin-top:4px" }, `${p.stage_label}: ${p.stage_detail}`) : null,
        el("div", { class: "stats job-stats" },
            stat(progressLabel, progressVal),
            stat(isPipe && p.stage !== "ppo" ? "Stage" : "Steps / s", isPipe && p.stage !== "ppo" ? (p.stage_label || "—") : fmt.int(p.fps)),
            stat("Elapsed", fmt.dur(p.elapsed)),
            stat("ETA", has(p.eta_seconds) ? fmt.dur(p.eta_seconds) : "—")));
}

function stat(k, v) { return el("div", { class: "stat" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v)); }

// ---- replays ---------------------------------------------------------------------------------------------------
// Manual replays are recorded on the Replay page (Replay › Record replay, recorder.js); this page only links there.

function recordReplayUrl(run, checkpoint) {
    const q = new URLSearchParams({ tab: "record", run });
    if (checkpoint) q.set("checkpoint", checkpoint);
    return `/replay.html?${q}`;
}


// ---- loading settings from the experiment library --------------------------------------------------------------
// Fills the form from a stored experiment configuration. It never queues or starts anything: the user reviews and edits
// the settings, then presses Add to queue. Retraining always starts a new run: from scratch, or from the train.init_model weights the
// stored configuration names (never the loaded model's own final weights).

let loadedCtx = null;       // the /api/library/settings answer the form was last filled from

async function loadSettingsFromLibrary(id, replay, budget) {
    let fs;
    try {
        fs = await api(`library/settings?id=${encodeURIComponent(id)}&replay=${encodeURIComponent(replay || "")}&budget=${encodeURIComponent(budget || "original")}`);
    } catch (e) { toast(e.message); return false; }
    applySpec(fs.spec);
    loadedCtx = fs;
    setRunKind(`Retrain ${fs.entry.name} (same settings, new model)`);
    renderLoaded(null);
    await validate();
    $("new-run").scrollIntoView({ behavior: "smooth", block: "start" });
    return true;
}

function applySpec(s) {
    $("objective").value = s.objective;
    // an objective the form has no preset for (e.g. a research profile this checkout does not offer) must not stop the rest of the settings
    // (action masking included) from loading; validation then names the objective as the problem. Every term the form edits, the optional
    // ones of the Advanced reward configuration included (rewardTerms); a term the stored configuration does not record takes the preset's value.
    const pre = INFO.presets[s.objective];
    for (const t of rewardTerms()) {
        $(`w-${t}`).value = s.weights[t] ?? (pre ? pre[t] : "");
        $(`wp-${t}`).textContent = pre ? `preset ${pre[t]}` : "no preset";
    }
    $("timesteps").value = s.timesteps;
    $("seed").value = s.seed;
    for (const a of INFO.advanced) $(`adv-${a.key}`).value = s.advanced[a.key] ?? a.default;
    $("extra-sets").value = s.extra_sets || "";
    $("live").checked = s.live !== false;
    const hy = s.hybrid && INFO.manifests.some((m) => m.id === s.hybrid.manifest) ? s.hybrid : null;
    // a hybrid configuration whose capability manifest cannot be resolved here keeps its hybrid policy type (validation then names the
    // missing manifest); it never falls back to Standard PPO
    const unresolved = !hy && (s.hybrid_unresolved || s.hybrid) ? (s.hybrid_unresolved || { manifest: s.hybrid.manifest, variant: "hybrid_single_step" }) : null;
    const kind = hy ? "hybrid_single_step" : unresolved ? unresolved.variant || "hybrid_single_step" : "standard";
    const radio = document.querySelector(`input[name="ppo-type"][value="${kind}"]`) || document.querySelector('input[name="ppo-type"][value="hybrid_single_step"]');
    radio.checked = true;
    if (hy) { $("manifest").value = hy.manifest; $("allow-nonprod").checked = !!hy.allow_non_production; }
    else if (unresolved) {
        $("manifest").value = "";
        toast(unresolved.present ? `Capability manifest ${unresolved.manifest} is not among the listed capability sets; its --set lines keep it`
                                 : `Capability manifest ${unresolved.manifest} is not available here; this hybrid run cannot be queued until it is present`);
    }
    for (const [, id] of HY_SWITCHES) $(id).checked = false;
    $("hy-option-steps").value = "1";
    // a loaded mask.mode is the configuration's own choice, never the Lab's automatic Hybrid PPO one: without this, an earlier automatic
    // switch-on would make showManifest() turn a loaded Standard PPO model's masking off again
    maskAuto = false;
    if (!absorbSwitchLines()) syncStepsField();        // a loaded "hybrid.availability_only=true" or "hybrid.max_option_steps=K" line selects Skill-aware or Multi-step PPO
    const mode = s.init_mode || (s.init_model_path ? "existing" : "scratch");
    const mRadio = document.querySelector(`input[name="init-mode"][value="${mode}"]`);
    if (mRadio) mRadio.checked = true;
    if (mode === "existing" && $("init-model-path")) {
        $("init-model-path").value = s.init_model_path || "";
        if ($("init-model-select")) $("init-model-select").value = [...$("init-model-select").options].some((o) => o.value === s.init_model_path) ? s.init_model_path : "";
    }
    if (mode === "bc" && s.bc_pipeline) fillBcDefaults(s.bc_pipeline);
    showManifest();
    syncInitMode();
    $("name").value = s.name;
    nameAuto = false;
    markChanged();
}

function renderLoaded(plan) {
    const box = $("loaded");
    if (!loadedCtx) { box.hidden = true; return; }
    const fs = loadedCtx, b = fs.budget;
    const cur = plan?.training_hash;
    const orig = fs.original_training_hash;
    let hashLine;
    if (!cur) hashLine = "Current settings are not valid yet.";
    else if (orig && cur === orig) hashLine = `Training hash ${cur} matches the original experiment's: these settings reproduce it (the trained weights and gameplay will still differ).`;
    else hashLine = `Training hash ${cur} differs from the original experiment's ${orig || "(unknown)"}: this is a different experiment, not a reproduction.`;
    box.hidden = false;
    box.replaceChildren(
        el("div", { class: "loaded-head" },
            el("b", {}, `Loaded settings: ${fs.entry.name}`),
            el("button", { class: "small", type: "button", onclick: () => { loadedCtx = null; renderLoaded(null); setRunKind("New training run"); } }, "Dismiss")),
        el("div", {}, `${b.label}${fs.replay ? ` · from the ${fs.replay.title.split(" | ")[2] || "recorded replay"}` : ""}`),
        el("div", { class: "hint loaded-hash" }, hashLine),
        el("ul", {}, fs.notes.map((n) => el("li", {}, n))),
        el("div", { class: "hint" }, "Nothing is queued. Change any setting you like, then press Add to queue."));
}

// ?manifest=<id> (from the Skill Library's "Configure training"): Hybrid PPO with that capability set; the rest of the form keeps
// its defaults. Optional: objective, timesteps, seed, allow_non_production=1 and the observation switches (skill_obs=1, ...). Nothing is queued.
function useManifest(q) {
    history.replaceState(null, "", location.pathname);
    const id = q.get("manifest");
    if (!INFO.manifests.some((m) => m.id === id)) { toast(`Capability set ${id} is not among the manifests under runs/`); return Promise.resolve(); }
    document.querySelector('input[name="ppo-type"][value="hybrid_single_step"]').checked = true;
    $("manifest").value = id;
    $("allow-nonprod").checked = q.get("allow_non_production") === "1";
    for (const [k, sid] of HY_SWITCHES) $(sid).checked = q.get(k) === "1";
    $("hy-option-steps").value = /^\d+$/.test(q.get("max_option_steps") || "") ? q.get("max_option_steps") : "1";
    const asked = q.get("variant");                      // ?variant=skill_aware|hybrid_single_step|hybrid_multi_step; otherwise the switches decide
    if (asked === "skill_aware") { $("hy-availability-only").checked = true; $("hy-option-steps").value = "1"; }
    syncVariantFromSwitches();
    if (q.get("objective") && INFO.objectives.includes(q.get("objective"))) { $("objective").value = q.get("objective"); fillWeights(); }
    if (/^\d+$/.test(q.get("timesteps") || "")) $("timesteps").value = q.get("timesteps");
    if (/^\d+$/.test(q.get("seed") || "")) $("seed").value = q.get("seed");
    showManifest();
    markChanged();
    setRunKind("New Hybrid PPO run with a capability set (opened from the Skill Library)");
    return Promise.resolve();
}

function handleQuery() {
    const q = new URLSearchParams(location.search);
    const load = q.get("load"), record = q.get("record"), config = q.get("config"), manifest = q.get("manifest");
    if (config) { history.replaceState(null, "", location.pathname); fillSaved(config); return loadSaved(); }
    if (manifest) return useManifest(q);
    if (!load && !record) return Promise.resolve();
    history.replaceState(null, "", location.pathname);
    if (record) {                                    // older links and bookmarks: recording moved to the Replay page
        location.replace(recordReplayUrl(record, q.get("checkpoint")));
        return Promise.resolve();
    }
    return loadSettingsFromLibrary(load, q.get("replay"), q.get("budget"));
}

// ---- start -----------------------------------------------------------------------------------------------------

async function start() {
    try { INFO = await api("info"); }
    catch (e) { $("server-status").textContent = "server not reachable"; return; }
    buildForm();
    $("pause").addEventListener("change", async () => { await api("pause", { paused: $("pause").checked }); refreshState(); });
    $("clear-finished").addEventListener("click", async () => { await api("clear", {}); refreshState(); });
    await handleQuery();
    validate();
    refreshState();
    setInterval(refreshState, 2000);
}

start();
