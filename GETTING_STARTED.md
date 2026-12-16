# Getting started with SkillForge

A fresh installation comes with read-only reference artifacts: reference models with their replays under `reference_runs/`, and capability libraries and capability sets under `capabilities/`. You can explore them straight away. Everything you create is written under `runs/` (Git-ignored); this guide creates your first model, skills, capability set and replay there. Commands are for Windows PowerShell; on Linux and macOS use `.venv/bin/python`.

## 1. Install

    python bootstrap.py
    .\.venv\Scripts\python -m pacman_gym.check

`bootstrap.py` creates `.venv`, installs the Python dependencies and the Zig compiler, builds the game cores (native and WASM, legacy and strict), downloads Chart.js for the Lab's charts and creates an empty `runs\`. Run it again at any time: completed steps are skipped.

## 2. Start the Lab

    .\.venv\Scripts\python.exe -m lab.server --port 8013

Then open:
- Public interface: http://127.0.0.1:8013/ (Replays, with `/models.html` and `/discoveries.html`)
- SkillForge Lab: http://127.0.0.1:8013/overview.html

The bundled reference models and capabilities are listed from the start; counts of your own runs and discoveries start at zero. The status bar at the bottom shows the server, the queues and the LLM. The **Terminal** button at its left (Ctrl+\`) opens the activity console with every job's output, the LLM calls and server events; **Runs** shows each job's progress.

## 3. Select a local LLM

Install [Ollama](https://ollama.com) and pull a code model, for example `ollama pull qwen2.5-coder:7b`. Check it with

    .\.venv\Scripts\python -m skillforge.discovery check-llm

The status bar shows the models Ollama has installed. Choose the model on **Discovery > Search and agents > LLM model**. Nothing is pulled or started by the Lab.

The reactive discovery presets use the CrewAI backend. Either install it once,

    .\.venv\Scripts\python -m pip install -r requirements-discovery.txt

or choose *direct* as the **Agent backend** on *Search and agents* (on the command line, `--set discovery.backend=direct`): the same prompts and provider without CrewAI. The predictive presets use the direct backend already.

To try the whole discovery pipeline without a model: `.\.venv\Scripts\python -m skillforge.discovery demo-mock` (a scripted model in a temporary library).

## 4. Train a Standard PPO model

**Training**:
1. Keep *Standard PPO* on *Policy and capabilities*.
2. Choose the reward objective (*Reward*), the timesteps and the seed.
3. Check that the form says *Valid*, and press **Add to queue**.

A 1M-step run takes several minutes on a CPU; try 100k first. The run appears on **Runs** while it trains (live view), and in the **Model Library** when it finishes, with its configuration, hashes and evaluation history. Use *Save as a reusable configuration* to keep the settings under `configs/experiments/`, and commit that file to share it with your team.

## 5. Discover and evaluate skills

**Discovery**: choose a methodology (fully autonomous, failure-driven, knowledge-guided, human-directed objective, objective catalogue or combined), the capability type (reactive or predictive) and a configuration. The *Prerequisites* box says whether the chosen configuration can run now:

- `configs/discovery.toml`, `configs/discovery_specialist.toml`, `configs/discovery_predictive.toml` and `configs/discovery_predictive_strategic.toml` need only the LLM.
- The PPO-relative configurations compare candidates with specific historical PPO reference models, pinned by sha256, that are not bundled (the models in `reference_runs/` are different models). They are marked as research protocols and are refused until their references exist. To use your own models as the references, open *Discovery > Reference configurations*:
  1. Train a Standard PPO model on *Training*, or import a teammate's model package that includes its weights (*Model Library*, "include model weights" when exporting).
  2. On *New configuration*, pick a protocol template and a name, and choose a model for each reference (the first is primary).
  3. Click *Check*. It shows the model checksums (sha256) and the new protocol hash. Then click *Save configuration*. Leave *Freeze its protocol* ticked to also write `runs/protocol_user_<name>.json`.
  4. Click *Use in a discovery run*. The form selects `configs/discovery_user_<name>.toml` and its frozen protocol.

  Templates are never changed, and a configuration or frozen protocol is never overwritten. A changed model file is reported and refused, never used in place of the pinned one.
- Failure-driven discovery needs failure evidence: train a model, then build the evidence on *Knowledge and evidence > Measure a trained PPO policy's weaknesses*.
- Knowledge-guided and combined discovery need research findings (the format is `configs/research_findings.example.json`) or a research knowledge bundle.

Press **Add to queue**. Candidates, their source, evaluation stages and failed requirements appear in the **Skill Library** (Discovery Candidates and Failed Attempts). Accepted skills are registered in the target library (Registered Skills, and **Capabilities**). To evaluate a registered skill against one of your trained models, use **Capabilities > Evaluation**.

## 6. Create a capability set

**Capabilities**: tick registered versions of one library and freeze them on the *Capability sets* tab. The set (a manifest) lists the exact versions in action order and is named after its own hash. It appears under **Skill Library > Capability Sets**, where you can give it a display name. A set never changes; a different choice of skills is a new set.

## 7. Train Hybrid PPO

Open the set in the Skill Library and press **Use in Training**, or choose *Hybrid PPO* on **Training > Policy and capabilities** and pick the set.
- *Capability execution* 1 executes a selected capability for one step.
- A larger value (`hybrid.max_option_steps`) runs it as a multi-step option.

Sets that are not production sets need the explicit non-production switch. Queue the run as in step 4.

## 8. Compare models and watch replays

- **Compare**: tick two or more trained models to plot their evaluation curves and see which settings differ.
- **Training > Record a replay** (or `python -m skillforge.replay record runs\<run>`): record a game of a trained model. It opens on **Replay**, which re-plays it on the engine with the policy's choices and the activity log.
- **Model Library**: export a model as a package (configuration, results, replays, optionally weights and its capability set) and import a teammate's package. **Skill Library**: export and import skill packages. Imported items are shown as unverified until checked here.
- **Skill Library > Manage workspace**: archive or delete old candidates and runs. Anything a model or capability set depends on is protected.

More detail: [docs/lab-interface.md](docs/lab-interface.md) (every page), [docs/TRAINING.md](docs/TRAINING.md) (command line), [docs/DISCOVERY.md](docs/DISCOVERY.md) (discovery).
