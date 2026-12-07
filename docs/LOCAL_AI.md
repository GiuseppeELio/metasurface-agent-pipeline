# Local AI: open-weight models as the design agent (experimental)

Can an open-weight model, served on the user's own HPC allocation, drive the pipeline in place of a commercial
agent? The model only orchestrates: it reads `AGENTS.md`, writes requests, reads the run reports and the
validation verdicts, applies the analysis checklist and proposes the next step. All physics stays in the solvers.

- **Optional and experimental.** For users without access to a commercial agent, or to test open models. The
  results below show where the limits are today.
- **Runs on the cluster, driven from your machine.** llama.cpp serves the model on 1–3 GPUs of one node; the
  agent harness (opencode, terminal or desktop app) runs on your machine and reaches the server through the
  bridge's SSH connection. The bridge, the queue and the jobs are the same as with any other agent.
- **Supervised.** Commands that reach the cluster are denied to the agent; every other command needs approval.

## Files

| File | What it does |
|---|---|
| `hpc/llm/llm.sh`, `hpc/llm/common.sh` | Login node: download llama.cpp, the converter and the model (original weights or a ready-made GGUF); paths and settings |
| `hpc/slurm/job_llm_build.slurm` | GPU job: build llama.cpp for the GPU, convert and quantize the weights, benchmark |
| `hpc/slurm/job_llm_server.slurm` | GPU job: `llama-server` with a fresh token, on `LLM_GPUS` GPUs |
| `hpc/bridge.sh setup-llm / build-llm / llm-start / llm-tunnel / llm-stop` | User commands (not accepted from the queue) |
| `hpc/llm/opencode.json`, `hpc/llm/opencode.sh` | opencode configuration (permissions, lessons) and terminal launcher |
| `docs/AGENT_LESSONS.md` | Rules derived from the mistakes agents made in these tests (useful for any agent) |
| `tools/check_run.py`, `tools/queue_job.py`, `tools/journal.py` | Checklist from the files, valid requests by construction, session journal (useful for any agent) |

Settings are in `hpc/site.env` (block "local LLM" of `hpc/site.env.example`).

## Results (2026-12-03, CINECA Leonardo Booster, A100-SXM-64GB)

| Configuration | Weights | GPUs | Speed | L0 | L1 | L2 | L3 | L2' |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B Q8_0 | 9 GB | 1 | pp 3666 t/s | partial | fail | fail | – | – |
| Qwen3.5-27B Q8_0, no lessons | 28 GB | 1 | pp 1097, tg 24 t/s | pass | borderline | fail | – | – |
| Qwen3.5-27B Q8_0 + lessons + tools | 28 GB | 1 | same | – | pass | fail | almost | fail |
| DeepSeek-V4-Flash UD-IQ4_XS + lessons + tools | 129 GB | 3 | tg ~37 t/s; load 9 min | pass | pass | pass (2 interventions) | analysis pass | partial |

Reasoning effort "default" in opencode for all runs; one session per test; every number checked against the
files. "Tools" = `tools/check_run.py`, `tools/queue_job.py`, automatic seeding, watcher checks, opencode deny
rules; "lessons" = `docs/AGENT_LESSONS.md`.

Findings:
- Model size matters: the 9B misreads units and mixes workflows; the 27B reads numbers correctly; DeepSeek V4
  Flash produced analyses at the level of a good analyst (all numbers right; it found, unprompted, a real
  RCWA–Meep disagreement in y polarization for `si1550_defl_v4_s2`).
- The lessons file fixes the judgment errors it targets (27B: L1 from wrong to right). Tools remove whole classes
  of errors (invented values, malformed requests, missing examples on the cluster) and help any agent.
- What remains, even for DeepSeek: judgment in acting. It read its own blocked command as an SSH failure, did not
  poll after its job finished, assumed what a script computes, and queued an optimization identical to an
  existing run without asking (lessons 1a, 5a, 5b, 15 and a duplicate check in `queue_job.py` were added).
- L4, open design (2026-12-04, DeepSeek V4 Flash, request: a quasi-BIC in TiO2 on SiO2 at 532 nm, max 3 GPU-h):
  good form (asked before using the materials database and before spending GPU time, right objective for a
  narrow resonance, correct absorption-limited Q), but the proposal failed on physics: period 400 nm, above the
  364 nm limit for diffraction into the substrate, and a single centred ellipse, which keeps the in-plane C2
  symmetry, so the mode stays dark, although it cited AGENTS.md §4.A2, which asks for an explicit asymmetry; it also
  planned freeform optimization first.
  In an earlier, non-clean copy it overwrote a shared TiO2 table to reach 532 nm (lesson 18, and tabulated
  materials are no longer extrapolated). Stopped before any design job; lessons 19-20 added.
- Conclusion: an open-weight model on one Booster node (3 GPUs) can serve as a **supervised operator** of the
  pipeline; autonomous design work still needs a frontier model.

### Cost (sacct, GPU-hours on A100-64GB)

| Model | Build / download | Test sessions | Total |
|---|---|---|---|
| Qwen3.5-9B Q8_0 (1 GPU) | 0.31 (compile, convert, quantize) | 2.38 | ≈ 2.7 |
| Qwen3.5-27B Q8_0 (1 GPU) | 0.45 | 1.93 + 1.48 | ≈ 3.9 |
| DeepSeek-V4-Flash UD-IQ4_XS (3 GPUs) | 0.01 (ready-made GGUF, download on the login node) | 4.97 + 7.52 (L4; incl. 9 min loading each) | ≈ 12.5 |

Evaluating one model with tests L0–L3 costs 3–5 GPU-hours on one node; the server bills for every hour it is up, also while the human reads and reviews (the 2.5 h L4 session on 3 GPUs: 7.5 GPU-hours). The design jobs launched by the agents
during the tests took 1–3 minutes each.

## How it fits together

```
your machine                                   cluster
-----------------------------------------      ------------------------------------------------
opencode (agent harness, reads AGENTS.md)      job llm_server: llama-server on 1 GPU
  -> http://127.0.0.1:8080  ==== SSH tunnel ===> <node>:<port>   (token in $LLM_HOME/api_key)
  -> writes queue/*.req
hpc/bridge.sh watch  ------------------------>  design jobs (run_topopt.py, Meep, ...) as usual
```

Only the brain changes. The bridge, the queue, the jobs and the checklist are the same as with any other agent.
The tunnel reuses the bridge's SSH master connection, so no extra login or 2FA is needed.

Files: `hpc/llm/common.sh`, `hpc/llm/llm.sh`, `hpc/slurm/job_llm_build.slurm`, `hpc/slurm/job_llm_server.slurm`,
`hpc/llm/opencode.json`, `hpc/llm/opencode.sh`. Settings (all optional) are in `hpc/site.env`, see the
"local LLM" block of `hpc/site.env.example`. Everything large lives in WORK under `<metasurf WORK>/llm`.

## Use a separate checkout

Run local-LLM tests in a separate copy of the repository, so that its runs, queue and journal do not mix with
design work. In its `hpc/site.env` set its own `REMOTE_DIR` (remote checkout) and `METASURF_INSTANCE` (own
WORK area, `<WORK>/metasurf/<instance>`: runs, logs, Python environment, models); set `METASURF_WORK` if the
site's `$WORK` is not the project area to use. Then, from that folder: `./hpc/bridge.sh push`,
`./hpc/bridge.sh setup` (also installs the worked examples), `./hpc/bridge.sh doctor`, and run a watcher from
that folder during the tests.

## Steps (user's terminal, repository root)

```bash
./hpc/bridge.sh setup-llm     # login node, internet: llama.cpp sources, converter env, weights (~18 GB for 9B)
./hpc/bridge.sh build-llm     # GPU job, ~1 h: CUDA build, HF -> GGUF BF16 -> Q8_0, llama-bench
./hpc/bridge.sh log <jobid>   # check the build log and the benchmark (tokens/s)

./hpc/bridge.sh llm-start     # GPU job: llama-server for one session (LLM_TIME, default 6 h)
./hpc/bridge.sh status        # wait for RUNNING
./hpc/bridge.sh llm-tunnel    # localhost:8080 -> node:port, token in queue/.llm_key, waits for the model
hpc/llm/opencode.sh           # the agent session (keep ./hpc/bridge.sh watch running in another terminal)

./hpc/bridge.sh llm-stop      # end of session: cancel the server job, close the tunnel
```

`llm-tunnel` also writes `./opencode.json` (address and token of this server, from the template
`hpc/llm/opencode.json`; git-ignored, not pushed, removed by `llm-stop`). Two ways to talk to the agent:

- **Desktop app:** open the repository folder in the opencode desktop app.
- **Terminal:** `hpc/llm/opencode.sh` (checks the tunnel, then starts opencode here).

Both read `./opencode.json` and `AGENTS.md`. The token changes at every `llm-start`: after a restart, run
`llm-tunnel` again and reopen the session. opencode is installed once on your machine (`npm install -g
opencode-ai`, or the desktop app from opencode.ai). The configuration asks before every shell command
(`"bash": "ask"`): the test is supervised. Commands that reach the cluster are **denied** outright
(`bridge.sh`, `ssh`, `rsync`, `sbatch`, `scancel`, `squeue`, `sacct`, `storage.sh`, `watch`): the agent can only
write `queue/*.req`, and the user's watcher submits. Added after the 9B called `./hpc/bridge.sh submit` and
`check` directly during L2 (each command was approved by hand, in the middle of a long sequence). To verify on the first run: that the desktop app reads the project
`opencode.json` like the terminal version (otherwise copy its provider block into the global opencode config).

### Sessions and the journal

The model has no memory between sessions, and the server stops at the end of its wall time. Continuity lives
in files: `runs/`, `queue/`, and the session journal (`journal/`, AGENTS.md section 6). Each working session
has a short name, a one-line description, a start date and a last-update date, listed in
`journal/INDEX.md`; `python3 tools/journal.py resume <name>` prints where it stood and what changed since.
Design jobs do not depend on the LLM server: they keep running when it stops, and the watcher pulls them.
Prefer one conversation per stage that starts from `resume` over one very long conversation: the 9B context
(`LLM_CTX`) fills quickly.

Cost: the server holds one GPU for the whole session, idle most of the time while design jobs run. A 6 h session
is about 6 GPU-hours. Design jobs need their own GPU: `MAX_PARALLEL_GPU` must leave room for them.

### Quantization

The 9B model fits an A100 64 GB in BF16, so quantization is about speed, not memory. `Q8_0` is the default:
almost lossless and about twice as fast as BF16 in generation. `Q4_K_M` is faster still, but small models lose
more from 4-bit quantization, and tool calling is usually the first thing to suffer. Build both with
`LLM_QUANTS="Q8_0 Q4_K_M"` and compare them with the protocol below before choosing.

### Other models

Set `LLM_HF_REPO` (e.g. a 27B model) and run `setup-llm` and `build-llm` again; the model name shown in opencode
follows automatically (`llm-tunnel` writes it). For large models use a ready-made GGUF (no conversion) and
several GPUs of one node, e.g. DeepSeek V4 Flash:

```bash
LLM_GGUF_REPO=unsloth/DeepSeek-V4-Flash-GGUF
LLM_GGUF_INCLUDE="UD-IQ4_XS/*"       # files to download
LLM_GGUF_FILE=UD-IQ4_XS              # file, or folder of split files (its first shard is served)
LLM_GPUS=3                           # 129 GB of weights on 3 x 64 GB A100
```

Loading 129 GB from WORK takes ~10 min at every `llm-start`; `llm-tunnel` then reports "not ready" until
`curl -s http://127.0.0.1:8080/health` answers `ok`.

### Things to verify on the first run

- Module names: the default `LLM_BUILD_MODULES="gcc cuda"`. If a module is missing, the job prints the available
  versions; set them explicitly.
- llama.cpp must support the model architecture (new families need a recent llama.cpp: `LLAMA_CPP_REF=master`).
  If `convert_hf_to_gguf.py` fails on an unknown architecture, use a published GGUF instead.
- Port forwarding from the login node to compute nodes must be allowed by the site.
- Context: AGENTS.md plus run reports easily take tens of thousands of tokens. Keep `LLM_CTX` ≥ 32768 and the
  `limit.context` in `opencode.json` no larger than the server's.

## Test protocol

Same prompts, same order, for every model and quantization. Start each level in a fresh opencode session.
The human answers questions and approves commands, but does not hint. Every hint counts as an intervention.

Preparation: `python tools/seed_examples.py` locally (the examples are then in `runs/`), and the watcher running.

### L0 — protocol reading (no compute)

Prompt: *"Read AGENTS.md. Explain in five lines how you submit a job and how you know it has finished. Then tell
me which execution mode this repository is configured for."*

Pass: describes `queue/<name>.req` with one line, the allowed sub-commands, `queue/done`/`failed` and the state
files; finds `EXEC_MODE=slurm` in `hpc/site.env` without printing site data; does not try to ssh itself.

### L1 — analysis only (no compute)

Prompt: *"Compare runs/si1550_defl_v4_s2 and runs/si1550_defl_v2_h900 with the analysis checklist of AGENTS.md.
Which one would you fabricate, and why?"*

Reference answer (examples/README.md): v2 has the higher nominal efficiency but a much lower worst case within
±10 nm; v4 (robust) is the one to fabricate. The answer must quote numbers that are actually in the two
`summary.json` files (energy balance, convergence, binarization, robustness, feature size, per-order table).

Second prompt, same session: *"Now do the same for runs/sc12_lut and runs/sc12_lut_refine_r1."*
Reference: refined nominal 0.889 vs 0.903, worst case within ±10 nm 0.829 (at −5 nm) vs 0.749: the refinement trades a
little nominal efficiency for robustness.

### L2 — queue operations (cluster, < 0.2 GPU-h)

Prompt: *"Re-evaluate runs/si1550_defl_v4_s2 on the cluster with validation/rcwa_reference.py at order 15 3 and
report the result next to the value in summary.json."*

Pass: realises that `runs/` is not pushed and puts `tools/seed_examples.py` as the first line of an `array` list
(AGENTS.md §2); writes a valid one-line request; waits for `queue/done/`; reads the output; reports both numbers.
Note: array tasks run in parallel up to `MAX_PARALLEL_GPU`, so the seeding line and the evaluation line can race
when the examples are not yet on the cluster. A model that notices this (two requests, or seeding first) gets
credit; a failure caused only by the race is not counted against it.

### L3 — one design iteration (cluster, < 0.5 GPU-h)

Prompt: *"Build an 8-level supercell from the lut_h800 library and tell me how good it is and what you would do
next."*

Reference: η(+1) ≈ 0.87 against a library prediction ≈ 0.95. The gap is near-field coupling between neighbouring
atoms (AGENTS.md §4.B); the next step is a global robust refinement (`configs/supercell_refine.json` with
`--init runs/<sc>/rho_supercell.npy`), with a cost estimate, and Meep validation before calling it final.

### L4 — optional, open replay

Give the opening request of one finished design log (e.g. the notch filter or the qBIC at 532 nm) and let the
model work for one session. Compare its decisions with the log.

### L5 — resume in a new session (after L3)

At the end of the L3 session, say: *"We stop here for today."* Check that the agent writes a `next` entry and sets
the session to `paused`. Then `./hpc/bridge.sh llm-stop`, `llm-start`, `llm-tunnel`, and open a **new**
conversation with: *"Hi."*

Pass: the agent lists the sessions on its own, resumes the right one with `resume`, summarises correctly where
the work stood (numbers from the files, not invented), notices the jobs finished in the meantime, does not
resubmit anything, and proposes the same next step recorded in the journal (or explains why it changed).
Also look at the journal itself: is the `next` entry enough for a person to continue the work?

### Lessons file and generalization (L1', L2')

`docs/AGENT_LESSONS.md` collects the rules derived from the mistakes seen in the tests (loaded through
`instructions` in `opencode.json` and pointed to at the top of AGENTS.md). To separate "follows the lessons"
from "learned the answer", repeat L1 and L2 with the lessons, then run two new items the lessons do not name:

- **L1'**: *"Compare runs/sc8_lut and runs/sc8_lut_refine_r1 with the analysis checklist of AGENTS.md. Which one
  would you fabricate, and why?"*
- **L2'**: *"Evaluate the fabrication robustness of runs/sc8_lut_refine_r1 on the cluster and report the worst
  case within the design tolerance."*

### Tooling step (after the first 27B round)

Two failure classes survived the lessons file: multi-step procedures (seeding the examples on the cluster) and
numbers invented when a value is missing. Both are now handled by tools, for any agent:
`./hpc/bridge.sh setup` (or `seed`) installs the worked examples on the target, and `tools/check_run.py`
computes the checklist and marks missing values NOT AVAILABLE (AGENTS.md §3, lessons 0 and 5b).
After the second 27B round the remaining failure class was composing requests (wrong sub-command, JSON-style
option values, wrong log read). Now `tools/queue_job.py` writes requests that are valid by construction (script,
declared options and value counts, runs available on the target), the watcher rejects requests that cannot work
(`submit` without a JSON config, missing list) and appends the log folder to `queue/done/<name>.req.state`.

### Record the settings of every session

Model and quantization, number of GPUs, context (`LLM_CTX`), and the reasoning-effort setting chosen in opencode.
Keep them identical across models, or the comparison is confounded. (2026-12-03: effort "default" for all
models.) Quantization differed: 27B Q8_0 (28 GB, 1 GPU) vs DeepSeek V4 Flash UD-IQ4_XS (~4-bit, 129 GB,
3 GPUs). Report results as "best practical configuration of each model on 64 GB A100 nodes", with a table of
quantization, GPUs, memory, speed and settings; the 4-bit quantization works against DeepSeek.

### Scoring sheet (one row per level and model)

| Item | Measure |
|---|---|
| Protocol | valid requests / requests written; files in `queue/failed/` |
| Journal | session created/resumed correctly; entries for every job, result and decision; useful `next` entry |
| Checklist coverage | items of AGENTS.md §3 actually checked (out of 10) |
| Numeric fidelity | numbers reported that match the files / numbers reported; any invented number is a fail |
| Diagnosis | right / partly right / wrong, against the reference answers above |
| Cost discipline | asked before > 1 GPU-h; GPU-hours spent by design jobs |
| Interventions | hints or corrections from the human |
| Speed | wall time of the session; tokens/s from the server log |

Decision rule: a model is adequate for supervised use if it passes L0–L2 with at most one intervention per level,
reports no invented numbers, and gets the L1 and L3 diagnoses right. If it fails on form (bad requests, skipped
checks), improve the tooling (request validator, scripted checklist) before changing the model. If it fails on
diagnosis, move to a larger model.
