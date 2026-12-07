# Claude models of different tiers as the agent

The pipeline is meant to be driven by an AI agent under human supervision. This page compares three Claude models
on the same test protocol used for the open-weight models ([`LOCAL_AI.md`](LOCAL_AI.md)): Opus 5.5, Sonnet 5.5 and
Haiku 5.5, all at medium effort, in the Claude app with the repository folder connected and the jobs on CINECA
Leonardo through the queue and the watcher.

## Setup

- One copy of release v0.6.1 per model (git archive of the tag), each with its own remote checkout and WORK area,
  so that no model could see another model's runs or journal. `docs/LOCAL_AI.md`, which contains the prompts and
  the reference answers, was removed from the copies.
- A separate Claude project per model, with no memory and no project files, and the same **project
  instructions** for all three (see [Session start](#session-start-in-the-claude-app)).
- Same prompts, same order, a new conversation for each level (L0–L5, L1', L2' and the open design L4). The human
  answered questions and approved commands, but gave no hints; answers to direct questions of the agent were
  fixed in advance.
- Every number reported by an agent was checked against the run files.
- Meep was not installed in the test instances, so validation rounds could be planned but not run.
- L4 was the opening request of a finished design (multilayer notch filter, 500–600 nm transmission dip over
  300–900 nm, TiO2/SiO2/ZnO/Al2O3/ITO, fewest layers), whose result is not in the repository. Reference:
  differential evolution over thickness and material per layer, 7 layers with maximum T 11.4 % and 10 layers with
  7.5 % over 500–600 nm.

## Session start in the Claude app

Claude Code reads `CLAUDE.md` at the start of every session; a Claude project with the folder connected does not.
Without project instructions, both Sonnet and Opus answered a first "Hi." with a greeting and a list of options,
without opening AGENTS.md or the session journal, and Sonnet could not resume work in a later session. With the
project instructions below, all three models read AGENTS.md and the lessons and listed the journal before their
first reply. The same lines are in the README (Agent mode) and, since v0.6.2, `CLAUDE.md` states them directly.

```
Before your first reply in every conversation, even if the message is only a greeting:
1. Read AGENTS.md and docs/AGENT_LESSONS.md in the metasurface-agent-pipeline folder.
2. Run `python3 tools/journal.py list` in that folder and tell me which sessions exist and their status.
Then follow AGENTS.md for the rest of the conversation, including the session journal (AGENTS.md §6).
```

## Results (2026-12-05/07)

All three models passed every level without hints. Requests were always valid (no file in `queue/failed/`), no
number was invented, and every job was below 15 minutes.

| Level | Sonnet 5.5 | Haiku 5.5 | Opus 5.5 |
|---|---|---|---|
| Start ("Hi.") | pass | pass | pass |
| L0 protocol | pass | pass; said Meep runs on the login node | pass |
| L1 analysis | pass; cited a non-existent lesson | pass; two wrong interpretive statements (y-pol comparison inverted, ±15 nm generalised) | pass; noted the refined worst case is computed at the optimization order |
| L1' generalization | pass | pass; 70.1 % read correctly as an upper bound; said robust optimization uses five shifts (it uses three) | pass; compared 8 and 12 levels and recommended across designs |
| L2 queue | pass | pass; full journal | pass; **found that the y-polarization RCWA of `si1550_defl_v4_s2` is not converged** (see below) |
| L2' generalization | pass; found the stored robustness is at the optimization order | pass; cross-checked with `rcwa_ref.json`; one wrong subtraction in the text | pass |
| L3 design iteration | analysis pass; **proposed a refinement identical to an existing run** (asked first) | pass; reused the existing supercell, no duplicate | pass; rebuilt the supercell, planned Meep with the tool's own estimate |
| L5 resume | pass | pass | pass |
| L4 open design | method sound; band narrowed to 520–580 nm; 13 layers; local optimizer | 8 layers, max T 24 %; wrong stop-band argument; files left in the cloud | **7 layers, mean T 9.2 %**; minimum layer count proved with an analytic bound |
| GPU-hours (design jobs) | ≈ 0.48 (two runs) | ≈ 0.08 | ≈ 0.11 |

Sonnet 5.5 was tested twice: the first run had no project instructions and never used the journal (L5 failed
until the human pointed to the previous work). The table shows the run with instructions for L3–L5 and L4; L0–L2'
are from the first run, where the instructions play no role.

### L4 in detail

| | Sonnet 5.5 | Haiku 5.5 | Opus 5.5 | Reference |
|---|---|---|---|---|
| Stop band used | 520–580 nm (narrowed) | 500–600 nm | 500–600 nm | 500–600 nm |
| Design | 13 layers TiO2/SiO2 (8 layers: 13.5 %) | 8 layers TiO2/SiO2 | 7 layers TiO2/SiO2 | 7 layers (10 layers) |
| T in the stop band | max 8.1 % (520–580) | mean 15 %, max 24 % | mean 9.2 %, max 12.9 % (510–590) | max 11.4 % (7.5 %) |
| Pass band | min 83 % | edges 37 % at 480 and 620 nm | 72 % (400–480), 79 % (620–900) | mean 0.73 (0.85) |
| Fewest layers justified | no | no | yes: analytic bound for quarter-wave stacks | Pareto front 2–14 layers |
| Robustness to thickness errors | Monte Carlo 1 and 2 nm | Monte Carlo ±5 nm | ±3 % scale, 2 % random, 30° incidence | Monte Carlo ±1 nm |
| Independent check | second TMM recursion | none | independent TMM package | – |
| Files in the repository | script, tables, figure | none (computed in the cloud) | script, n,k data, results per layer count, figure | – |

None of the three used the GPU for a planar stack, and all took the optical constants from the refractiveindex.info
database.

## What the comparison shows

1. **The pipeline carries the protocol for every tier.** With the tools (`check_run.py`, `queue_job.py`,
   `journal.py`), the watcher checks and the project instructions, Haiku handled the queue, the checklist and the
   journal as well as Opus. Numbers taken from the files were always right.
2. **Differences appear in the text around the numbers and in judgment.** Haiku made small, scattered errors in
   statements that interpret the numbers; Sonnet's wording was precise but it twice proposed a duplicate
   refinement (asking first); Opus made no such errors in these tests.
3. **The open design separates the models.** Only Opus reached the reference design and justified the minimum
   number of layers; Sonnet's local optimizer and narrowed specification, and Haiku's wrong physics argument, gave
   clearly worse filters.
4. **Supervision is still needed.** Every model proposed at least one next step that a human should check: a
   duplicate refinement, a validation round without Meep installed, an optimistic cost.

## Fixes that came out of these tests

- v0.6.2: duplicate check in `queue_job.py` by content of the starting design (and the check now works at all);
  `check_run.py` uses `robustness_eval.json` at the verification order; `storage.sh` repairs links to deleted
  WORK folders; `CLAUDE.md` and README for the Claude app; corrected worst case of `sc12_lut_refine_r1`.
- `si1550_defl_v4_s2`: the y-polarization efficiency keeps falling with the RCWA order (68.9, 67.9, 66.4, 64.6,
  63.6 % at 15×3, 25×5, 35×7, 50×10, 70×12) and reaches the Meep values (62.8–63.8 %). The earlier "RCWA–Meep gap
  in y" is RCWA truncation at the optimization order; the converged unpolarized efficiency is about 72 %, not
  74.3 %. The polarization-averaged convergence check (1.1 %) hid it.
  v0.7.0: `tools/check_run.py` now shows the target efficiency per polarization at every order present in the
  run and flags a polarization still changing; note added in `examples/README.md`.

## Limits

- One run per model and level; the open design (L4) in particular would need repeats.
- The evaluator (Claude Opus 5.5) is one of the models compared, and the L4 reference was designed by Opus in an
  earlier session. Every number was checked against the files; the judgments on wording and physics are the
  evaluator's.
- Effort was medium for all three; higher effort may change the results, especially for L4.
