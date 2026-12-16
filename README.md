<p align="center">
  <img src="docs/logo.png" alt="metasurface-agent-pipeline logo" width="140">
</p>

# Agent-Driven Inverse Design Pipeline for Dielectric Metasurfaces

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23982523.svg)](https://doi.org/10.5281/zenodo.23982523)
[![arXiv](https://img.shields.io/badge/arXiv-2611.08127-b31b1b.svg)](https://arxiv.org/abs/2611.08127)

`metasurface-agent-pipeline`: an agent-driven inverse-design pipeline for dielectric metasurfaces and metagratings.
The user describes the target in plain language. An AI coding agent turns it into a configuration, runs
GPU-accelerated, differentiable RCWA topology optimization on a local machine or on a SLURM cluster,
analyses the results, and proposes the next design iteration. Fabrication robustness and an independent
FDTD check are part of the loop.

Electromagnetic solver: [TORCWA](https://github.com/kch3782/torcwa) (PyTorch RCWA with automatic
differentiation; C. Kim and B. Lee, *Comput. Phys. Commun.* **282**, 108552, 2023).
Validation: [MIT Meep](https://meep.readthedocs.io) (FDTD), and optionally COMSOL Multiphysics (finite elements, on the user's own
licence, see [`validation/comsol/`](validation/comsol/README.md)).

> **Using an AI agent?** Point it to [`AGENTS.md`](AGENTS.md). It contains the onboarding procedure,
> the job protocol and the analysis checklist the agent is expected to follow.

## Requirements

- **An AI agent that can run commands on your machine.**
  - Use **Claude Code** (terminal or desktop) opened in this folder, or **Claude Cowork** with this folder connected.
  - Any coding agent that reads `AGENTS.md` and can use a shell should work.
  - A chat-only assistant (e.g. a claude.ai Project with the files uploaded) can read the code but cannot run
    anything, so it cannot drive the pipeline.
- **Python 3.10 or newer, and bash.**
- **Hardware:** an NVIDIA GPU (recommended) or a CPU, or access to a SLURM cluster.
- **Internet access** for the first installation: PyTorch and TORCWA from pip; Meep from conda-forge.

> **Windows users.** The bridge and the setup scripts are bash scripts, and Meep has no native Windows build.
> Use **WSL2** (Ubuntu): clone the repository inside the WSL file system and run the agent there.
> NVIDIA GPUs are available inside WSL2 with a recent Windows driver; check with `nvidia-smi` in the WSL shell.
> Running from PowerShell or `cmd` is not supported.

> **Meep (FDTD validation) is installed separately and is optional for optimization.**
> - `./hpc/bridge.sh setup-meep` downloads a private micromamba and installs `pymeep` (MPI build) from conda-forge
>   into `.meep-env` (about 2–3 GB).
> - It needs internet on the machine where it runs. On a cluster, run it on the login node: compute nodes are
>   usually offline.
> - Native on Linux and macOS (Intel and Apple silicon); on Windows, inside WSL2.
> - Without Meep the pipeline still optimizes and analyses designs, but the cross-solver validation stage cannot
>   run, and the agent will say so in its reports.
>
> The agent explains these steps at the first start (`AGENTS.md`, onboarding).

---

## What it does

| Stage | Tool | Output |
|---|---|---|
| Topology optimization of one periodic cell (any FoM in `ptopt/problem.py`) | `run_topopt.py` | `runs/<name>/summary.json`, binary design, plots |
| Parametric pre-screening (e.g. disk radius × height) | `disk_sweep.py` | T and phase maps |
| Meta-atom phase library (LUT) with several initial shapes | `run_topopt.py` + `tools/make_lut_sweep.py` | one run per phase/shape |
| Best atom per phase, worst case within ±d nm | `select_atoms.py` | `runs/<lib>.json` |
| Supercell assembly + rigorous RCWA of the whole supercell | `supercell.py` | `runs/<sc>/supercell.json` |
| Global refinement of an assembled supercell (warm start) | `run_topopt.py --init` | refined design |
| Post-hoc robustness at higher truncation | `evaluate.py` | `robustness_eval.json` |
| Metalens from the library + vector angular-spectrum focusing model | `metalens.py` | layout, focal spot, focusing efficiency |
| Cross-solver validation stage (TORCWA ↔ Meep): plan, run, verdict | `validation/validate.py` | `validation.json`, comparison figures |
| Optical constants from the refractiveindex.info database (download, search, inspect) | `tools/fetch_materials.py` | `{"material": "rii:<shelf/book/page>"}` in any config |
| Regression test against the worked example | `tools/selftest.py` | PASS/FAIL per check, exit code |
| Independent FDTD runs (periodic designs / metalens) | `validation/meep_validate.py`, `validation/meep_lens.py` | `meep_res<R>.json`, `meep_lens_res<R>.json` |
| Optional finite-element check with a local COMSOL 6.4 (Wave Optics): model generation, batch solve, verdict | [`validation/comsol/`](validation/comsol/README.md) (tested on the freeform metagrating of the paper) | `.java`/`.class` models, `comsol_validation.json` |
| Cross-machine benchmark (timing and agreement) | `tools/benchmark.py`, `tools/bench_report.py` | `benchmark.json`, table and figures |
| Analysis checklist computed from the run files (units, worst case within the tolerance, missing data marked) | `tools/check_run.py` | text report, comparison table |
| Queue requests that are valid by construction (script, options, runs available on the target, no duplicates) | `tools/queue_job.py` | `sweeps/<name>.txt`, `queue/<name>.req` |
| Session journal to resume work across agent sessions | `tools/journal.py` | `journal/<session>.md`, `journal/INDEX.md` |
| Optional open-weight model as the agent, served by llama.cpp on the cluster | [`docs/LOCAL_AI.md`](docs/LOCAL_AI.md) | test protocol and results |
| Comparison of Claude models of different tiers (Opus, Sonnet, Haiku) as the agent | [`docs/CLAUDE_TIERS.md`](docs/CLAUDE_TIERS.md) | test conditions and results |

Every run reports:

- the FoM of the continuous design and of the binarized design;
- the efficiency and angle of **every propagating order** in transmission and reflection, for x and y polarization, with the energy balance;
- a **convergence check** at a higher Fourier truncation;
- the FoM under **exact edge shifts** (erosion and dilation, in nm);
- **minimum-feature statistics**.

Optimizer features:

- density filter and tanh projection with a β continuation;
- Adam;
- symmetry constraints (`y`, `x`, `xy`, `d4`);
- robust formulations: threshold-based, or geometric with an exact ±d nm edge shift;
- initial shapes (`disk`, `clover`, `cross`, `ring`, `square`, `ellipse`, `triangle`);
- multi-wavelength FoM averaging, or weighted sums for narrow-band / quasi-BIC targets (`objective.wavelength_weights`);
- materials as constants, n,k tables or refractiveindex.info entries (`materials/README.md`);
- warm start and resume;
- `--set key.sub=value` overrides for sweeps.

## Worked example

`examples/` contains the finished silicon case studies at 1550 nm: the robust metagrating, the 24-level
meta-atom library, the supercells and the disk sweep. [`examples/README.md`](examples/README.md) is a
ten-minute CPU tour of every stage on these data, and a starting point for new designs.

## Quick start (local)

```bash
git clone https://codeberg.org/GiuseppeELio/metasurface-agent-pipeline.git && cd metasurface-agent-pipeline
bash hpc/setup_env.sh                     # creates .venv with torch, torcwa, numpy, scipy, matplotlib, pyyaml
source .venv/bin/activate
python tools/selftest.py                  # ~1 min on CPU: reproduces reference numbers of the worked example
python tools/benchmark.py --label mypc     # optional: timing benchmark of this machine (docs/BENCHMARK.md)
python run_topopt.py --config configs/metaatom_template.json --iters 30 --order 5 5 --device auto
```

> **Downloaded as a ZIP or copied through a cloud drive?** Archives (Codeberg ZIP, Zenodo) and services such as
> Google Drive, as well as exFAT/FAT external disks, do not keep the execute permission of the scripts, and
> `./hpc/bridge.sh` then fails with `permission denied`. Restore it once from the repository folder with
> `chmod +x hpc/*.sh`, or run the scripts through bash (`bash hpc/bridge.sh setup`). `git clone` keeps the
> permissions.

Hardware:

- **NVIDIA GPU (CUDA):** use `--device cuda`. If the driver is old, install a matching wheel, e.g.
  `TORCH_INDEX=https://download.pytorch.org/whl/cu118 TORCH_SPEC=torch==2.7.1 bash hpc/setup_env.sh`.
- **CPU:** works everywhere and is fine for small problems.
- **Apple-silicon GPUs (MPS):** not supported. PyTorch has no complex `linalg.eig` on MPS; use the CPU.

## Benchmark your machine

`tools/benchmark.py` tells you what to expect from your hardware before you start a design. It runs the same small
workloads everywhere:

- self-test;
- RCWA cost versus Fourier order, on CPU and GPU;
- seconds per topology-optimization iteration;
- a complete mini achromatic lens;
- Meep scaling with the number of MPI processes.

It writes `runs/bench_<label>_<date>/benchmark.json`. Tiers 0–3 run on Linux, macOS and native Windows (no WSL) in
about 10–40 min; the Meep tier needs Linux or macOS.

```bash
python tools/benchmark.py --label mypc
python tools/bench_report.py runs/bench_*/benchmark.json other/benchmark.json   # compare machines: table + figures
```

The agent uses these numbers to estimate run times and to choose between CPU, GPU and cluster. On consumer GPUs
(GeForce RTX), RCWA libraries are often faster on the CPU, because RCWA works in double precision, while topology
optimization benefits from the GPU. Instructions for each platform and for HPC through the bridge are in
[`docs/BENCHMARK.md`](docs/BENCHMARK.md). Results from other machines are welcome: open an issue with your
`benchmark.json`.

### Reference results

Same workloads on five machines (v0.3.0–0.3.1). Details and all numbers are in [`docs/BENCHMARK.md`](docs/BENCHMARK.md).

| | HPC node: V100S + Xeon 8260 | Leonardo node: A100 + Xeon 8358ᵃ | Workstation A: RTX 3080 + i7-14700KF | Workstation B: L4 + 2× Xeon 4310 | Mac mini M4 (CPU only) |
|---|---|---|---|---|---|
| RCWA, s per simulation, order 11 (CPU / GPU) | 3.53 / **1.48** | 2.71 / **1.00** | **3.19** / 3.85 | **4.59** / 4.62 | 6.45 / NA |
| Topology optimization, s per iteration (CPU / GPU) | 0.54 / **0.33** | 0.36 / **0.24** | **0.44** / 0.51 | 0.68 / **0.49** | 0.56 / NA |
| Mini achromatic lens, end to end | 6.6 min | 4.5 min | 9.8 min | 15.1 min | 17.8 min |
| Meep strip (MPI processes) | 1.0 min (48) | 0.45 min (112) | 3.8 min (16) | 10.2 min (8) | 2.8 min (2) |

All machines give the same physical results:

- RCWA coefficients agree to 1e-12;
- lens efficiencies and Meep transmissions agree to four decimals.

On consumer GPUs and on the L4, double-precision RCWA runs about as fast as, or slower than, a recent desktop CPU.
Apple-silicon GPUs are not used, because the solver needs complex double precision.

ᵃ PyTorch 2.14.1, with the eigenvalue problem on the CPU (`METASURF_EIG_DEVICE=cpu`), everything else on the GPU.
With PyTorch's default the A100 was slower than the V100S (2.25 s at order 11). With PyTorch 2.7.1 the default was
as fast (1.02 s) and the CPU eigensolver did not help: the best placement depends on the PyTorch version. See
"Hybrid CPU/GPU placement" in `docs/BENCHMARK.md`.

![Benchmark: time per tier](docs/benchmark/bench_times.png)

## Independent check with COMSOL (optional)

Next to TORCWA (RCWA) and Meep (FDTD), a finished design can be checked with COMSOL Multiphysics 6.4 (Wave Optics,
finite elements) on the user's own computer and licence. `validation/comsol/` does three things:

- it writes the 3D unit cell of a run as a COMSOL model; the compiled `.class` also opens in the GUI;
- it solves the model in batch with GMRES on two mesh levels;
- it compares the result with RCWA and Meep, with the same thresholds as the Meep check.

An agent sets it up when the user asks for a COMSOL check (see `AGENTS.md`, section 4.C2).

![COMSOL model of the freeform metagrating si1550_defl_v4_s2](validation/comsol/figures/si1550_defl_v4_s2_comsol.jpg)

Test case: the robust freeform metagrating of the paper (`si1550_defl_v4_s2`, +1 order at 50°). It was solved on a
Mac mini with 16 GB: 2.4 M DOF, under 2 minutes per polarization. Efficiency of the +1 order:

| Pol | COMSOL (L2) | RCWA [70, 12] | Meep (60 px/µm) | Verdict |
|---|---|---|---|---|
| x | 0.808 | 0.806 | 0.801 | agree |
| y | 0.598 | 0.636 | 0.628 | marginal |

In y, COMSOL is converged with the mesh while RCWA still decreases with the truncation (0.664 → 0.646 → 0.636).
Details, commands and the variables to read in the GUI: [`validation/comsol/README.md`](validation/comsol/README.md).

## Which Claude model as the agent

The same protocol was run with Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5 (medium effort, Claude app, jobs on the
cluster). With the tools and the project instructions above, all three handled the queue, the analysis checklist
and the session journal correctly, and no number was invented. The models differed in the wording around the
numbers, in judgment on the next step (a refinement identical to an existing run was proposed, with a request for
approval) and above all in an open design task, where only Opus reached the reference result. Details:
[`docs/CLAUDE_TIERS.md`](docs/CLAUDE_TIERS.md).

## Local AI: open-weight models as the agent (optional, experimental)

For users without a commercial agent, the pipeline can be driven by an open-weight model served with llama.cpp on
the GPUs of the cluster; the agent harness (opencode) runs on the user's machine and reaches the server through the
bridge. The same tests (protocol, queue operation, analysis, one design iteration) were run with three models on
CINECA Leonardo (A100-SXM-64GB):

| Model (quantization, GPUs) | Protocol | Analysis | Queue operation | Design iteration | GPU-h |
|---|---|---|---|---|---|
| Qwen3.5-9B (Q8_0, 1) | partial | fail | fail | – | ≈ 2.7 |
| Qwen3.5-27B (Q8_0, 1), with lessons and tools | pass | pass | fail | almost | ≈ 3.9 |
| DeepSeek-V4-Flash (UD-IQ4_XS, 3) | pass | pass | pass (2 interventions) | analysis pass | ≈ 5.0 |

The largest model analyses results correctly and operates the queue, but still needs supervision for decisions
(it queued a run identical to an existing one, and misread its own blocked command as a connection failure).
The tests also produced tools that make every agent more reliable: `tools/check_run.py`, `tools/queue_job.py`,
`tools/journal.py` and `docs/AGENT_LESSONS.md`. Setup, commands, protocol and detailed results:
[`docs/LOCAL_AI.md`](docs/LOCAL_AI.md).

## Agent mode (local or HPC)

```bash
cp hpc/site.env.example hpc/site.env        # normally the agent fills this in with you (AGENTS.md)
./hpc/bridge.sh setup                        # environment on the execution target
./hpc/bridge.sh watch                        # keep this terminal open
```

The agent writes one-line requests into `queue/` (`submit`, `array`, `meep` or `check`), normally with `tools/queue_job.py`, which checks them first. The watcher validates them, then:

1. in slurm mode, syncs the code and submits the job;
2. follows the job;
3. pulls the results;
4. moves the request to `queue/done/`.

The watcher only executes those sub-commands (plus the read-only `doctor`), rejects shell metacharacters and requests that cannot work (a `submit` without a JSON config, a missing list; reason in `queue/failed/`), and writes the log folder of each finished request into `queue/done/<name>.req.state`. Credentials never pass through the agent: login and 2FA stay with the user (`SSH_LOGIN_CMD`).

### Using the pipeline from the Claude app

Claude Code reads `CLAUDE.md` at the start of every session. A Claude project with this folder connected does
not: there the agent opens AGENTS.md only when a request points to it, and a conversation that starts with a
greeting skips the session journal. Paste these lines into the **project instructions** (not into the project
files):

```
Before your first reply in every conversation, even if the message is only a greeting:
1. Read AGENTS.md and docs/AGENT_LESSONS.md in the metasurface-agent-pipeline folder.
2. Run `python3 tools/journal.py list` in that folder and tell me which sessions exist and their status.
Then follow AGENTS.md for the rest of the conversation, including the session journal (AGENTS.md §6).
```

### Storage on HPC systems

On a cluster the pipeline keeps only code and configs in HOME:

| Tier | Holds | CINECA (G100, Leonardo) | Generic fallback |
|---|---|---|---|
| HOME | code, configs, `hpc/site.env` | `$HOME` | `$HOME` |
| WORK | runs, results, environments, caches, materials database | `$WORK/$USER` | `$WORK`, `$PROJECT`, `$STORE` |
| SCRATCH | SLURM logs, temporary files, intermediate checkpoints | `$CINECA_SCRATCH` | `$SCRATCH`, `$TMPDIR` |

`runs/`, `logs/`, `.venv` and `.meep-env` become symlinks into `$METASURF_WORK/metasurf/`. Each job copies its
final files and the last 200 lines of its log to WORK when it ends, also after a failure. Persistent data never go
to scratch, which the site purges. Locally nothing changes.

```bash
./hpc/bridge.sh doctor                    # tiers, HOME quota, symlinks into scratch, data still in HOME
./hpc/bridge.sh storage migrate           # dry run: what an older installation would move to WORK
./hpc/bridge.sh storage migrate --apply   # move it (rsync, verify, remove, symlink)
```

Auto-detection can be overridden in `hpc/site.env` (`METASURF_WORK`, `METASURF_SCRATCH`); details in
[AGENTS.md](AGENTS.md), section 1b.

## Repository layout

```
ptopt/            problem definition, materials, objectives, morphology tools
configs/          example configurations (JSON)
tools/            sweep generators, materials database (fetch_materials.py), self-test (selftest.py),
                  achromatic-lens tools (tio2_lut.py, achro_tio2.py), cross-machine benchmark (benchmark.py),
                  checklist (check_run.py), queue requests (queue_job.py), session journal (journal.py)
validation/       Meep FDTD validation; validation/comsol/: optional COMSOL (finite elements) check
hpc/              bridge.sh, environment setup, storage layout (storage.sh), generic SLURM job templates,
                  site.env.example; hpc/llm/: optional local open-weight model (docs/LOCAL_AI.md)
docs/             command reference, benchmark, local AI, lessons learned by agents (AGENT_LESSONS.md)
examples/         worked example: finished runs of the silicon case study at 1550 nm
AGENTS.md         instructions for AI agents working with this repository
```

## Citation

If you use this pipeline, please cite:

- the software: G. E. Lio, *metasurface-agent-pipeline: agent-driven inverse design of dielectric metasurfaces*,
  Zenodo, [doi:10.5281/zenodo.23982523](https://doi.org/10.5281/zenodo.23982523). This DOI covers all versions;
  each release also has its own DOI, listed on the Zenodo page. See also `CITATION.cff`.
- the accompanying paper: G. E. Lio, R. Caputo, A. J. Corso, M. G. Pelizzo and A. Ferraro, *An Agent-Driven,
  Cross-Validated Inverse-Design Pipeline for Dielectric Metasurfaces*, arXiv:2611.08127 (2026),
  [doi:10.48550/arXiv.2611.08127](https://doi.org/10.48550/arXiv.2611.08127);
- TORCWA: C. Kim and B. Lee, *Comput. Phys. Commun.* **282**, 108552 (2023).

If you use optical constants from the refractiveindex.info database, cite it as well (M. N. Polyanskiy, *Sci. Data*
11, 94, 2024), together with the original source of each data set.

## Acknowledgements

We acknowledge the CINECA award under the ISCRA initiative, for the availability of high-performance computing
resources and support (project DENZMODE). The cluster results in this repository, including the benchmark reference
runs, were obtained on CINECA systems.
We also acknowledge financial support from the "Dipartimento di Eccellenza" program (2023–2027), Department of Physics,
University of Pisa.

## License

MIT License, see [`LICENSE`](LICENSE).

Third-party software is installed separately and keeps its own license:
- TORCWA: LGPL, installed with `pip install torcwa`;
- MIT Meep: GPL, installed from conda-forge by `hpc/setup_meep.sh`;
- COMSOL Multiphysics: commercial, not included. The optional COMSOL check needs the user's own licence with the Wave Optics module;
- PyTorch: BSD-style;
- refractiveindex.info database: CC0, downloaded on request by `tools/fetch_materials.py`.
