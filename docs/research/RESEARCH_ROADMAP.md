# Research roadmap: capability discovery and learned capability selection

SkillForge has two separate research problems, and every experiment below is aimed at one of them:

- **D (discovery).** Find capabilities that are useful and complementary to a trained PPO policy, not merely better than the scripted controller.
- **S (selection).** Let PPO learn *when* to use a capability, from its own reward, with no forced execution, no skill-use reward and no hard-coded trigger.

The two have to be tested separately. Selection can only be tested with capabilities known to be useful (positive controls). A discovery method can only be judged by the selection result its capabilities produce, or by a measure that predicts it.

## 1. What the evidence says so far

| Result | Source |
|---|---|
| PPO can learn to use a competent skill. A hand-written controller-clone skill gave 14 of 30 level-1 clears against 0 of 30 for standard PPO. The gain came from the clone, and the flee skill was chosen in about 0.9% of decisions. | `docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md` |
| A narrow specialist is barely used. B1 (flee within 3 tiles) was available 5.3% of the time, chosen in 4.4% of those cases (0.23% of decisions), with a mean run length of 1.08 steps. Fresh evaluation: 1 of 100 games completed against 5 of 100 for standard PPO. | `docs/research/PREDICTIVE_HEADROOM.md`, `runs/fresh_eval/capv1_B1` |
| The human-reference capabilities are not better than PPO at one-step selection. They match the oracle's choice in 58.5–63.2% of decisive states, against 56.8% for a random action and 65.4% for PPO. Parameter search transferred nothing to unseen pools. | `docs/research/PREDICTIVE_HEADROOM.md` §8 |
| `pred_002` (LLM, escape) is heterogeneous against standard PPO. Fresh seed, 80 decisions where it differs from PPO: −10.7 return (CI −23.0 to −0.2), 6 confident better and 16 confident worse. Taking it every time it is available costs 0.18 per state; perfect selection would gain 0.21 per state. It is available in 4% of states. | `runs/diagnostics/sq_pred_002_fresh7413` |
| The strategic protocol accepts delayed-benefit human references and rejects ones that don't help: `pellet_lure` 12 better/2 worse; `route_planner` 1/9 and 14/14. | `.tmp/ctx/strategic_check.txt` |
| LLM strategic discovery has accepted 0 of 75 Qwen candidates. 40 crash: 28 on `None` comparisons in `applies`, 11 read metric names as outcome fields. Llama's code runs but is passive (stalls on NOOP). | `.tmp/ctx/strategic_errors.txt`, `runs/ps_*` |

**Reading.** Hybrid PPO selection works mechanically. With capabilities that are not clearly useful, it has not yet produced a gain. No experiment so far separates three explanations: (a) the capabilities are not useful to PPO; (b) PPO cannot tell when they are useful; (c) the capabilities are available too rarely to matter.

## 2. Status of each research direction

| Direction | Status | What exists | What is missing |
|---|---|---|---|
| Six discovery approaches (autonomous, failure-driven, knowledge-guided, catalogue, human, combined) | **Supported** for both reactive and predictive capabilities | `discovery.objective_policy`, `--objective-file`, `--research`, KP3/KP3R, `input_class` provenance | Predictive and strategic objectives cannot use the evidence-ranked policy (it ranks only the one-step metrics) |
| Failure-driven discovery from trained-PPO weaknesses | **Supported (reactive); partial (predictive)** | `evidence` command, `weakness.py`, PPO-relative protocol 1–3 judging skills against frozen PPO | The predictive tier compares with the controller, not with PPO; a PPO-relative predictive evaluation is outstanding |
| Capabilities that complement PPO | **Partial** | PPO-relative protocol (reactive); `selection_quality.py` measures advantage over PPO's own choice and heterogeneity (any tier) | Acceptance of predictive capabilities never consults PPO, so "complements PPO" is screened after acceptance, not used to select |
| Separating execution constraints from strategic applicability | **Outstanding** | Execution constraints exist: legal-action mask, simulation budget, `None` when undefined. `applies()` mixes them with strategic gates (`danger_distance <= radius`), and the strategic catalogue's situations repeat that | No variant that keeps only execution constraints; no test of what gating costs |
| Effect of restrictive applicability radii | **Outstanding, cheap to test** | Human references carry radius parameters (`PARAM_TRIGGER` 3–12); `skill_obs` shows availability | An ablation (E2 below) |
| Contextual selection without heuristic triggers | **Supported** | Hybrid action space with a mask only; `skill_obs` / `skill_obs_outcomes` observations; 9 matched configurations (`configs/experiments/sel_*`) | Training runs (E1) |
| Counterfactual-assisted skill-value learning | **Partial (measurement only)** | Native snapshots; `selection_quality.py` computes per-state advantage over PPO's choice; `skill_obs_outcomes` gives simulated outcomes as features | Using these values in learning (auxiliary target, critic shaping). Should first be justified by a learnability probe (E3) |
| Learned skill priors (SPiRL-style) | **Outstanding** | Nothing beyond behaviour data in replays | A prior over primitives or skills and a KL term. Not justified until E1/E3 show what selection fails on |
| Temporally extended capabilities (Options, Option-Critic) | **Outstanding by design** | `STEPS_PER_SELECTION = 1`; telemetry records re-selection run lengths; evaluations commit 20–30 steps | An opt-in option semantics (commit k steps, or a learned termination) |
| Evaluation matches training execution | **Mismatch, documented** | Training: PPO re-decides every step. Strategic and PPO-relative evaluation: the capability commits up to 20–30 steps, then the controller (strategic) or PPO (PPO-relative) continues | An evaluation that uses PPO's own one-step selection (`selection_quality` does this, but after acceptance) |

## 3. Experiments in priority order

Each experiment answers one question with existing functionality, or with one small addition named in its row. The reward is never changed. Skills act only when PPO selects them.

### E1. Can PPO learn contextual selection with good capabilities? (problem S; no new code)

Arms are the existing configurations with the human-reference capability set (positive control), seed 1 first:

| Arm | Configuration | Question |
|---|---|---|
| A standard | `sel_standard_s1` (equal to the existing `speedrun_1M_maskstationary_seed1`, training hash checked) | baseline |
| H hybrid | `sel_refs_hybrid_s1` | do the capabilities help as actions? |
| H+obs | `sel_refs_skill_aware_s1` | does seeing availability and the recommended action help selection? |
| H+outcome | `sel_refs_outcome_aware_s1` | does seeing the simulated outcome help selection? |
| P+obs | `sel_refs_primitive_obs_s1` | is the gain from information alone, with no skill actions? |

- **Measures:**
  - fresh evaluation (`diagnostics/fresh_eval.py`): level clears, deaths, distinct games;
  - selection telemetry: selection rate when available, run lengths;
  - `selection_quality.py` on each trained hybrid arm: the policy's selection probability against the measured advantage (AUC), and the population effect.
- **Decision rule:**
  - If H+obs or H+outcome beats H in selection AUC or in deaths, observations matter, and the LLM set is run next (`sel_llm_*`).
  - If no hybrid arm differs from A, selection with these capabilities is not learnable at this budget. E3 then decides whether the cause is information or value.
- **Cost:** about 30–45 minutes per hybrid arm (1.2 ms/step measured) and about 8 minutes for standard. That is roughly 3 hours for the five arms, one seed. Seeds 2 and 3 come only after a seed-1 signal.

### E2. Do strategic applicability gates prevent useful selection? (problems S and D; one small addition)

- **Addition:** a variant generator that registers *ungated* copies of the human references, with `applies` returning True wherever the scoring function has a legal action. They go in their own library, origin `human_reference` with a `variant` tag. The only gate left is execution: legality, simulation budget and defined outcomes.
- **Arms:** H+obs gated (from E1) against H+obs ungated, same seed. Availability rises from about 5–20% of states to most states. PPO must then learn the gate itself.
- **Question:** does a learned gate beat the hand-set radius?
  - If it does, discovery should stop emitting strategic `applies` gates, and the strategic catalogue's situations should define where a capability is evaluated, not where it may act.
  - If it does not, gates carry information PPO cannot recover.

### E3. Is a capability's value predictable from what PPO observes? (problem S; small diagnostic, no training)

- **Addition:** `selection_quality` saves the observation of each decision where the capability differs from PPO, alongside the measured advantage.
- **Probe:** fit a small classifier (logistic regression, cross-validated by game) from the observation, with and without `skill_obs` / `skill_obs_outcomes`, to the sign of the advantage. Run it for `pred_002` (6+/16− confident) and the references.
- **Reading:**
  - Near-chance accuracy means selection cannot be learned from these observations, whatever the RL algorithm.
  - Clear accuracy that rises with the outcome features means counterfactual information is learnable. It also justifies counterfactual-assisted value learning (E5) before SPiRL priors or options.

**E3 result, seed 7501** (`runs/diagnostics/e3_learnability`, `.tmp/e1e3/e3_detail.json`).
- **Setup:** standard PPO seed 1 played 24 fit games and 12 held-out games, with 139–160 genuinely different decisions per capability.
- **Classifier result:** held-out AUC with observation, plus recommendation, plus outcome:

  | Capability | Held-out AUC (F0 / F1 / F2) | Cross-validated AUC |
  |---|---|---|
  | `pred_002` | 0.49 / 0.50 / 0.51 | 0.48–0.54 |
  | `margin_escape` | 0.69 / 0.68 / 0.68 | 0.39–0.44 (contradicts the held-out figure) |
  | `pellet_lure` | 0.40 / 0.41 / 0.43 | 0.49–0.53 |

- **The labels are mostly noise.** Only 21–24% of decisions have a sign more than 2 standard errors from 0. The median advantage size (22–33) is below its median standard error (27–37), with 3 continuation streams.
- **Reading.** The result is **uninformative, not negative**: with these labels no classifier can show learnability. Answering E3 needs about 10× more streams per decision, or a lower-variance target (lives lost, or a shorter horizon).
- **Outcome features.** The 4 features barely vary: life lost is non-zero in 0–6% of decisions, and is constant for `pellet_lure` because its scoring never picks a losing action. They are the capability's own future under its own continuation, so they describe its choice, not its value against PPO.
- **Evaluation/execution mismatch, the same decisions measured both ways.**

  | Capability | Commit steps used (of 20) | One-step mean | Commit mean | Sign agreement |
  |---|---|---|---|---|
  | `pred_002` | 9 | +1.4 | −6.8 | 75% |
  | `margin_escape` | 15 | −9.8 | −21.6 | 74% |
  | `pellet_lure` | 18 | −11.5 | −21.3 | 72% |

  The Spearman correlation between the two is about 0.5. One sign in four flips, and committing is consistently worse. **A multi-step evaluation does not predict one-step hybrid use.**

### E4. Which discovery method produces capabilities that complement PPO? (problem D; existing pipeline)

- **Method:** the same Qwen budget for each approach (autonomous, failure-driven with `runs/evidence_ppo_v1.json`, knowledge-guided KP3R, catalogue, human, combined), on reactive and predictive tiers.
- **Measure:** every accepted capability is screened with `selection_quality.py` against standard PPO (fresh seed). Compare, per method:
  - acceptance rate;
  - heterogeneity, meaning confident better *and* worse cases;
  - oracle gain per state;
  - population effect.
- **Comparison rule:** a method is better if its capabilities have higher oracle gain against PPO, not if more pass the controller-relative gate.
- **Prerequisites:**
  1. Re-measure the Qwen crash rate after the knowledge clarification (`.tmp/ctx/qwen_recheck.py`). It decides whether predictive discovery is usable at 7B.
  2. For predictive failure-driven discovery against PPO, add a predictive path to the PPO-relative protocol. This is outstanding; until then predictive capabilities are screened against PPO only after acceptance.

### E5. Counterfactual-assisted value learning (only if E1 is weak and E3 is positive)

- **Approach:** use the simulator's per-state advantage as an auxiliary prediction target for the critic or a skill-value head. This is supervision about the world; it is not a reward for using skills.
- **Requirements:** an opt-in policy extension and matched arms. It is still one change at a time.

### E6. Temporal extension (only if E1 shows useful selection but run lengths near 1)

- **Option semantics:** an opt-in `hybrid.commit_steps = k` where one selection runs the capability for up to k steps, or until it returns `None`. The primitive-step budget stays matched.
- **Alignment:** this also lines training up with the evaluations' 20-step commit.
- **Option-Critic and SPiRL priors** follow only if fixed commitment helps and its length matters.

## 4. Order and stopping points

1. Run E1 (no code) and E3 (small) in parallel: about 3 hours of compute plus a 1-day addition.
2. Decide:
   - E1 positive → E2 and the `sel_llm_*` arms.
   - E1 null and E3 positive → E5.
   - Both null → selection is information-limited, and discovery (E4) should target capabilities whose value is visible to PPO.
3. Run E4 continuously at a small budget, judged by the PPO-relative screen, not by controller-relative acceptance.
4. E6, SPiRL and Option-Critic wait for a positive selection result that they could improve.

## 5. Rules kept throughout

- Skills never act unless PPO selects them. No skill-use reward. No heuristic trigger.
- Human-reference, LLM and mock capabilities stay in separate libraries and manifests with their origins. `diagnostics/selection_arms.py` refuses to mix them.
- Arms differ only in the stated keys (asserted by the arm scripts). The standard arm reproduces the existing run's training hash.
- Every acceptance protocol stays as frozen. New measurements are opt-in, with their own hashes.
