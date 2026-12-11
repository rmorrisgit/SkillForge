# Lab terminal

The **Terminal** button at the left of the status bar (or Ctrl+`) opens an activity console on every Lab page. It is for observing and debugging. It is not an operating-system shell.

- Code: `lab/console.py` (server side), `lab/static/console.js` and `console.css` (loaded by `shell.js`).
- Routes: `/api/console/*`.

## What it shows, and where each item comes from

| Stream | Source | Live? |
|---|---|---|
| Training, Discovery, Evaluation, Replay | The output of Lab jobs, with the actual command line. stdout and stderr are merged as the Lab captures them. | Yes. The server keeps the last 600 lines per job. Complete output is in `lab/logs/` (Saved logs, `logs files`). |
| Discovery | `<run>/events.jsonl`. Covers runs that Lab jobs write, runs you watch (`watch <dir>`, View in Terminal) and active runs started outside the Lab. | Yes, as SkillForge writes the events. |
| LLM | `<run>/llm_calls.json`, written after each objective. Shows role, model, provider, candidate, repair attempt, tokens, context use, latency, provider attempts, termination and errors. The details hold the recorded prompts, the raw reply, the parsed and normalized source, and the knowledge sections. | In batches. Replies are never streamed, and none is invented. |
| Training telemetry | `progress.csv`, `eval_history.csv`, `checkpoints/`, `hybrid_eval.jsonl` of running runs. Summarised at most every 20 s, plus every new evaluation and checkpoint. | As training writes them. |
| Server | Failed API requests, exceptions and Python warnings of this Lab server. | Yes. |
| CLI | Your commands and their answers. | |

Each entry is tagged with its origin:
- **application** (a Lab or SkillForge status message)
- **evaluator** (a measurement)
- **model output** (a recorded LLM call; the reply is in the details)
- **external files** (a process outside the Lab, seen through its files)

Untagged lines are a Lab job's own output.

Candidate details show the evaluator's requirements with values and thresholds, option-execution durations, static and runtime screening, cost, the evaluated source and the raw replies. A development-screened candidate is labelled as such. It is never shown as a production-accepted skill.

Processes started outside the Lab, for example from PowerShell, are only followed through their files. Their stdout and stderr are not available, and the console cannot stop them.

## Commands

The command line accepts only these commands. They read; none starts a process.

| Command | What it does |
|---|---|
| `help` | List the commands. |
| `status` | Server and workspace status. |
| `jobs [all]` | Running and queued jobs (`all` includes finished ones). |
| `logs <job> [n]` | The last lines of a job's output. |
| `logs files` | The saved log files. |
| `logs file <name>` | One saved log file. |
| `models` | Trained models. |
| `skills` | Registered skills. |
| `candidates <dir or latest> [failed or runtime or accepted]` | Candidates of a discovery run. |
| `runs` | Discovery runs. |
| `capsets` | Capability sets. |
| `configs` | Configurations. |
| `llm status`, `llm models` | Provider connection and installed models. |
| `watch <dir>` | Follow a discovery run. |
| `clear` | Clear the display. |
| `history` | Commands you typed. |
| `queue` | Queue a command sent from Training or Discovery. |

- History works with the up and down arrows, and Tab completes.
- Anything that looks like a shell or Python command is refused.
- **Send to Terminal** (Training and Discovery, beside the generated command) puts the command in the input. Nothing runs until you press Enter on it unchanged, or type `queue`. It is then queued by the page's own *Add to queue*, with the same validation and the same queue. An edited command is not executed.

## Safety

- Console routes check the Host and Origin headers. POST requests need JSON and the `X-SkillForge-Console` header, which a page of another site cannot send.
- Credential-like keys and values are redacted from every record.
- Text is inserted as text, never as HTML.
- Closing the terminal, or clearing its output, stops nothing and deletes nothing.
- The browser keeps at most 4,000 entries (2,000 drawn), and saves 1,500 in the tab's session storage so they survive navigation.
