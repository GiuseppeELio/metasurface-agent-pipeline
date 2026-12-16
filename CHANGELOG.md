# Changelog

All notable changes to this project are documented here. The pipeline is improved continuously; each entry
says what changed and why, so that results obtained with earlier versions can be traced.


## [0.7.1] - 2026-12-16

- **Eigensolver placement depends on the PyTorch version.** On the same Leonardo A100 node (CUDA 12.6, 8 cores),
  `METASURF_EIG_DEVICE=cpu` was 1.4–2.3 times faster with PyTorch 2.14.1, while with PyTorch 2.7.1 the default
  CUDA eigensolver was as fast and the CPU placement slowed the optimization (0.28 against 0.73 s/iteration).
  `docs/BENCHMARK.md` (new table and rule: benchmark both placements again after every PyTorch change),
  AGENTS.md step 6c, `hpc/site.env.example`, README footnote and `ptopt/device.py` updated; the 2.7.1 benchmark
  files are in `docs/benchmark/`. Found by an agent (Claude Haiku 5.5) during a setup test: the default CUDA 13.2
  wheels did not run on the node's driver (535.274), and it installed 2.7.1 from the CUDA 12.6 index.
- README: Acknowledgements section (Dipartimento di Eccellenza, Department of Physics, University of Pisa).

## [0.7.0] - 2026-12-07

- **`docs/CLAUDE_TIERS.md`: Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5 as the agent**, on the protocol of the
  local-AI tests (medium effort, Claude app, jobs on CINECA Leonardo). With the tools and the project
  instructions, all three operated the queue, the checklist and the journal correctly and invented no number;
  they differed in the wording around the numbers, in next-step judgment and in an open design task. README:
  new section "Which Claude model as the agent" and a row in "What it does".
- **`tools/check_run.py`: convergence per polarization.** It lists the target efficiency of the nominal design per
  polarization at every Fourier order present in the run (`summary.json` and every `rcwa_ref*.json`), checks the
  change between the two highest orders, and says when `summary.json` differs from the highest order by a point
  or more. Found in the tests: the y-polarization efficiency of `si1550_defl_v4_s2` falls from 67.9 % (25×5) to
  63.6 % (70×12) and meets Meep; the polarization-averaged `convergence_check` (1.1 %) hid it.
- `examples/README.md`: note on `si1550_defl_v4_s2` (converged unpolarized efficiency about 72 %, not 74.3 %), and
  `summary.json` described as the values at the optimization order.

## [0.6.2] - 2026-12-07

Fixes found by testing the pipeline with Claude Sonnet 5.5 as the agent.

- **`tools/queue_job.py`: the duplicate check now works.** An optimization identical to an existing run is refused
  when its settings and its starting design match. The starting design (`--init`) is compared by content, so a
  rebuilt, pixel-identical supercell under another run name is recognised. The check also merges the optimizer
  defaults of `run_topopt.py` before comparing: before, a template config never matched a saved `config.json`
  (which stores the defaults), so duplicates were not caught.
- **`tools/check_run.py`: robustness at the verification order.** When `robustness_eval.json` (evaluate.py) was
  computed at another order than the optimization, it is now the source of the worst case, and the
  `robustness_binary` value of `summary.json` is shown as superseded. Example: `sc8_lut_refine_r1`, worst case
  within ±10 nm 75.7 % (+5 nm) at order 56×8 against 77.9 % at the optimization order 32×5.
- `examples/README.md`: worst case of `sc12_lut_refine_r1` within ±10 nm is 0.829 (at −5 nm); 0.848 was the −10 nm
  value. Descriptions in `examples/si1550_runs/sc{8,12}_lut_refine_r1/config.json` now name the right supercell
  (`init_from` was already correct).
- `hpc/storage.sh layout`: a `runs`/`logs` link whose WORK folder was deleted is now repaired (the folder is
  recreated) instead of being reported as ok. Before, seeding and every job failed with "No such file" after
  such a cleanup.
- **Session start in the Claude app.** `CLAUDE.md` now tells the agent directly to read AGENTS.md and
  `docs/AGENT_LESSONS.md` and to list the session journal before its first reply, instead of only pointing to
  AGENTS.md. The README (Agent mode) gives the lines to paste into the instructions of a Claude project, where
  `CLAUDE.md` is not loaded automatically: in the model comparison, a Claude project without them never used the
  journal and could not resume a session.
- `docs/LOCAL_AI.md`: correction. The L4 note said that DeepSeek-V4-Flash cited a non-existent section; the section
  it cited (AGENTS.md §4.A2, narrow-band and quasi-BIC targets) exists. The physics errors stand. Rule 20 of
  `docs/AGENT_LESSONS.md` stays as a general rule (a section that does not exist was cited in a later test).

## [0.6.1] - 2026-12-04

- **Tabulated materials are no longer extrapolated.** `ptopt/materials.py` clipped the wavelength to the range of a
  local table (`materials/*.txt`): a design at 532 nm with a table starting at 600 nm silently used n(600 nm).
  It now raises an error outside the data range, like the refractiveindex.info pages (`rii:`) already did. No
  existing configuration was affected (all within their tables). Found during the local-AI tests, when an agent
  had to extend the TiO2 table to 532 nm.
- `docs/AGENT_LESSONS.md` rule 18: never modify shared data files (`materials/`, `examples/`, existing runs);
  prefer a refractiveindex.info page or a new table, and check that shared values are unchanged.
- `docs/AGENT_LESSONS.md` rules 19-20, from the open-design test (quasi-BIC in TiO2 at 532 nm): check the physics
  of a proposal before writing it (no diffraction in the substrate, in-plane C2 breaking for a quasi-BIC, parametric
  scan before freeform for narrow resonances), and cite only sections and files that exist.
- `docs/LOCAL_AI.md`: result of the open-design test with DeepSeek-V4-Flash (good protocol, wrong physics) and
  updated GPU cost (the server bills for every hour it is up, also while the human reviews).

## [0.6.0] - 2026-12-03

Tested with open-weight models as the agent (Qwen3.5-9B, Qwen3.5-27B, DeepSeek-V4-Flash on CINECA Leonardo). Their
mistakes showed where the pipeline relied on the judgment of a strong agent; the tools below remove those failure
classes for every agent.

- **`tools/check_run.py`**: the analysis checklist (AGENTS.md §3, items 1–7 and 9) computed from the run files:
  energy balance, convergence, binarization, robustness with the worst case within the design tolerance
  (`edge_shift_nm` of the config) and per polarization when available, feature size in %, loss channels in
  transmission and reflection, library vs supercell gap, Meep files present. Missing data is marked NOT AVAILABLE;
  several runs give a comparison table. AGENTS.md §3 asks agents to run it first.
- **`tools/queue_job.py`**: writes `sweeps/<name>.txt` and `queue/<name>.req` after checking the script, its declared
  options and number of values, run names vs paths, that the runs it reads exist on the target, that it does not
  overwrite a default output file (e.g. `rcwa_ref.json`), and that an optimization is not identical to an existing
  run. AGENTS.md §2 asks agents to create requests with it.
- **Watcher**: rejects requests that cannot work (`submit` without an existing JSON config, missing list) with the
  reason in `queue/failed/<name>.req.err`; appends the log folder to `queue/done/<name>.req.state`.
- **Worked examples on the target**: `./hpc/bridge.sh setup` installs `examples/si1550_runs` into `runs/` of the
  target (`hpc/seed_examples.sh`); `./hpc/bridge.sh seed` repeats it. AGENTS.md §2 updated (dependent steps as
  separate requests: the lines of one list run in parallel).
- **`tools/journal.py`** and AGENTS.md §6: session journal (`journal/`, git-ignored) to resume work across agent
  sessions.
- **`docs/AGENT_LESSONS.md`**: rules derived from the mistakes seen in the tests (units, worst case, unknown
  robustness, blocked commands, polling, duplicates, edge-shift sign); AGENTS.md points to it.
- AGENTS.md §3.4: a design without robustness data has an unknown worst case and cannot be ranked first.
- **Local AI (optional, experimental)**: `hpc/llm/`, `hpc/slurm/job_llm_build.slurm`, `job_llm_server.slurm`,
  bridge commands `setup-llm`, `build-llm`, `llm-start`, `llm-tunnel`, `llm-stop`: llama.cpp built on the cluster,
  original weights converted and quantized or a ready-made (split) GGUF downloaded, server on `LLM_GPUS` GPUs with a
  token, tunnel through the bridge's SSH connection, opencode configuration with cluster commands denied. Protocol,
  results and GPU cost: `docs/LOCAL_AI.md`; summary in the README.
- `.gitignore`: `/journal/`, `/opencode.json`, `/llm/`. `docs/COMMANDS.md`: `seed` and the `llm-*` commands.

## [0.5.0] - 2026-12-02

- **HPC storage layout (HOME / WORK / SCRATCH)**, `hpc/storage.sh`. On CINECA Galileo100 the pipeline had filled
  90 % of the HOME quota (runs, logs, a 5 GB virtual environment, the Meep environment), and a `~/.local` linked
  into scratch was purged by the site after 40 days. Now, on a cluster:
  - HOME holds code, configs and `hpc/site.env` only;
  - WORK (`$WORK/$USER` on CINECA; `$WORK`, `$PROJECT`, `$STORE` elsewhere) holds `runs/`, `logs/`, `.venv`,
    `.meep-env`, `.mamba`, the materials database and the pip/conda/torch/Hugging Face caches. The repository keeps
    its paths: they are symlinks into `$METASURF_WORK/metasurf/`;
  - SCRATCH (`$CINECA_SCRATCH`; `$SCRATCH`, `$TMPDIR`) holds the SLURM logs (`--output/--error` in
    `$METASURF_SCRATCH/metasurf/<run_name>/`), `TMPDIR` and intermediate checkpoints. Persistent data never go
    there, not even through a symlink.
  - Tiers are detected per site and can be overridden in `hpc/site.env` (`METASURF_WORK`, `METASURF_SCRATCH`,
    `METASURF_INSTANCE` for a second checkout). Locally nothing changes.
- **End-of-job step** in the SLURM templates (`ms_job_begin` / `ms_job_end`), also on failure and at the walltime:
  latest intermediate checkpoint into the run folder, files in `$METASURF_JOB_OUT` into
  `results/<run_name>/`, last 200 lines of the SLURM log into `logs/<run_name>/` (WORK).
- `run_topopt.py`: intermediate checkpoints go to `$METASURF_CKPT_DIR` when set (cluster jobs), the final one to
  the run folder as before. `--resume` from a scratch checkpoint keeps the outputs in `runs/`.
- **Checks**: `./hpc/bridge.sh doctor` (also a queue request) reports missing WORK/SCRATCH, HOME above 80 %
  (`cindata`, `quota`, or `du` with `METASURF_HOME_QUOTA_GB`), symlinks from HOME into scratch and data still in
  HOME. Every submission warns when HOME is above 80 % (`queue/.storage_warning` in agent mode). The self-test
  prints the storage problems it finds.
- **Migration** of existing installations: `./hpc/bridge.sh storage migrate [--apply]` (rsync, verify, remove,
  symlink; dry run by default, refuses while jobs are queued).
- `hpc/bridge.sh`: `push` uses `--keep-dirlinks` and anchored excludes, so the remote symlinks into WORK survive
  `--delete`; per-cluster profiles `hpc/site.env.*` are no longer pushed; `setup` and `setup-meep` build the
  environments in WORK; `log <id>` reads the scratch log or the tail kept in WORK.
- `storage.sh` never creates the site's WORK root: on Leonardo `$WORK` pointed to a project without a work area,
  and `doctor` reports a WORK area that `cindata` does not list (use `METASURF_WORK` for another project area).
- Tested on CINECA Galileo100 and Leonardo: existing installations migrated with `storage migrate --apply`
  (about 7 GB per checkout, mostly the virtual environments), GPU check job with the log in scratch and the tail in
  WORK, environments working through the symlinks.
- Docs: AGENTS.md section 1b, README "Storage on HPC systems", `docs/COMMANDS.md`, `hpc/site.env.example`.

## [0.4.0] - 2026-11-26

- **COMSOL validation (optional, local)** in `validation/comsol/`: a third, independent solver (finite elements,
  COMSOL 6.4 Wave Optics) next to TORCWA and Meep.
  - `comsol_export.py` writes one Java model per run and mesh level: the 3D unit cell with the design as exact
    rectangles (1D gratings) or smoothed contours (freeform, pixel agreement checked), Floquet conditions, periodic
    ports with diffraction orders, a mesh planner for the available RAM, and a Fourier projection of the scattered
    orders that does not depend on the port post-processing.
  - `run_comsol.sh` compiles the models into `.class` files (they open in the COMSOL GUI) and solves them in batch.
  - `comsol_compare.py` gives the verdict with the Meep thresholds and three COMSOL self-consistency gates.
  - API names verified against a COMSOL 6.4.0.378 model export.
  - Tested on `si1550_defl_v4_s2`, the freeform metagrating of the paper (pattern varying in x and y, smoothed contours),
    on a 16 GB Mac mini: 1.8 M / 2.4 M DOF, under 4 minutes per level. η(+1) in x: COMSOL 0.808, RCWA [70,12] 0.806, Meep 0.801
    (agree). In y: COMSOL 0.598 (mesh-converged), RCWA 0.636 and still decreasing with the order (marginal). Results in
    `validation/comsol/README.md`.
- README: acknowledgement of the CINECA ISCRA award (project DENZMODE).

## [0.3.1] - 2026-11-12

- **Hybrid CPU/GPU eigensolver**: `METASURF_EIG_DEVICE=cpu` (`ptopt/device.py`, applied at `import ptopt`).
  - Only `torch.linalg.eig` of CUDA tensors runs on the CPU (LAPACK/MKL); everything else stays on the GPU.
  - Results are identical.
  - On the CINECA Leonardo Booster node (A100 + 8 Xeon 8358 cores) the default hybrid CUDA eig was slower than MKL;
    with this option TORCWA forward + backward ran 1.4 times faster, and the A100 became 1.4–1.5 times faster than
    a V100S in the benchmark.
  - Off by default.
- **Benchmark**: `--eig-device gpu|cpu` (stored as `machine.eig_device`). Leonardo reference results (Booster A100,
  DCGP CPU node for Meep) in `docs/benchmark/` and `docs/BENCHMARK.md`, with a section on the eigensolver
  placement. README table updated.
- **Cluster setup**:
  - `hpc/setup_env.sh` and the SLURM job scripts unset `PYTHONPATH` after loading modules. Some site Python modules
    (for example on Leonardo) put their own pip on it and break the virtual environment. Installs use `python -m pip`.
  - `.gitignore`: per-cluster profiles `hpc/site.env.*` (the example stays tracked).
- **Fix** in `hpc/bridge.sh`: the rsync excludes of `.venv`, `.meep-env` and `.mamba` lacked a match for symlinks. A
  symlinked `.meep-env` on the cluster (one Meep install shared by two checkouts) was deleted at every push.
- **Docs**: `AGENTS.md` onboarding step 6c (benchmark both eigensolver placements on GPU nodes), `hpc/site.env.example`.

## [0.3.0] - 2026-11-06

- **Accompanying paper** on arXiv: [arXiv:2611.08127](https://arxiv.org/abs/2611.08127). The reference is in the README,
  `CITATION.cff` and the Zenodo metadata.
- **Benchmark, tier 4:** local Meep runs now set `OMP_NUM_THREADS=1` (unless already set) and record it. Conda-forge
  Meep is built with OpenMP, and without this every MPI process could open one thread per core and oversubscribe
  the CPU.
- **Reference results** from four machines in `docs/benchmark/` and `docs/BENCHMARK.md`: HPC V100S node, two
  workstations (RTX 3080, L4) and a Mac mini M4 (CPU only). Summary table and figure in the README.
- **Cross-machine benchmark**: `tools/benchmark.py` and `tools/bench_report.py`, documented in `docs/BENCHMARK.md`.
  - Five tiers: self-test, RCWA kernel vs Fourier order (CPU and GPU), topology-optimization iteration time,
    mini achromatic lens end to end, and Meep MPI scaling.
  - Each tier stores its timing and its physical result, so laptops, workstations and HPC nodes can be compared for
    speed and for agreement.
  - Tiers 0–3 run on native Windows (no WSL).
  - `AGENTS.md` onboarding step 6c: run it once per machine; the agent uses the numbers to estimate run times and
    to choose the device.
- **Large-aperture achromatic metalenses** (TiO2 on SiO2, 700–1000 nm, D = 400 µm), new tools:
  - `tools/tio2_lut.py`: multi-wavelength library of fourfold-symmetric pillars (circle, square, ring, square ring,
    cross) with fabrication rules. |t|² is a power fraction (TORCWA `power_norm=True`, checked against the
    silica/air Fresnel coefficient).
  - `tools/achro_tio2.py`: dispersion-engineered design on a fine radial grid, and an optional filter that drops atoms
    with sharp lattice resonances. Focusing uses a band-limited vector angular spectrum, so apertures of hundreds of µm
    take seconds. Efficiency and Strehl are reported also at a common focal plane, which matters at low Fresnel number.
  - `tools/achro_lens.py`: shared design core.
- **Full-diameter Meep check** of rotationally symmetric lenses: `validation/meep_achro_strip.py` and
  `validation/achro_strip_post.py`.
  - A 3-D strip through the axis with the real pillars, run in segments and in two polarizations. The circular
    aperture field is rebuilt from the radial and azimuthal responses.
  - Lorentz fits of tabulated n,k (max Δn 3e-4).
  - The substrate is non-dispersive inside the PML layers: a Lorentzian medium in the PML made long runs diverge.
- **Removed `paper/`**. The figure script of the accompanying paper needs the authors' own run set and is not
  needed to use the pipeline. The figures belong to the paper; the worked example stays in `examples/`.
- **Optical constants shipped as tables** (refractiveindex.info, CC0): `materials/TiO2_ALD_Siefke.txt` and
  `materials/SiO2_Malitson.txt`.

## [0.2.1] - 2026-11-05

- First archived release: Zenodo, doi:10.5281/zenodo.23982524 (all versions: doi:10.5281/zenodo.23982523).
- Logo in the README and Zenodo metadata (`.zenodo.json`); no code changes since 0.2.0.

## [0.2.0] - 2026-11-03 (continuous improvement after the initial release)

- **Narrow-band objectives**: optional `objective.wavelength_weights` (`ptopt/problem.py`).
  - Use it for quasi-BIC and other high-Q designs.
  - The FoM becomes a weighted sum over `wavelengths_nm` (normalized by the positive weights) instead of the mean.
  - Example: weights [−0.5, 1, −0.5] on [λ0−Δ, λ0, λ0+Δ].
  - AGENTS.md gains workflow A2 for these targets: asymmetry scan, independent Q check, absorption limit.
- **Optical constants from the refractiveindex.info database.**
  - `tools/fetch_materials.py` downloads the database (CC0) from GitHub once, or installs it from a local copy.
    It also searches pages and prints n, k with the references.
  - Configs accept `{"material": "rii:<shelf>/<book>/<page>"}` (`ptopt/rii.py`): PCHIP interpolation, k ≥ 0,
    all dispersion formulas 1–9, and an error instead of extrapolation outside the data range.
  - `hpc/setup_env.sh` and `hpc/setup_meep.sh` now install `pyyaml`.
- **Self-test** `tools/selftest.py [--full]`: reproduces reference numbers of the worked example on the CPU.
  - Checks: re-evaluation of the robust grating, 8-level supercell, NA 0.5 metalens; with `--full`, a short
    optimization from scratch.
  - References and tolerances are in `tools/selftest_reference.json`.
- **Fix: tabulated materials in Meep and in the metalens model.**
  - `validation/meep_validate.py`, `validation/meep_lens.py` and `metalens.py` read only constant `"n"` values.
    A `{"material": ...}` spec silently became n = 1.
  - They now use the same material code as the optimizer (real part at the design wavelength).
- **Fix, `ptopt/lensprop.py`:**
  - When k/dk was an integer, a point of the angular-spectrum grid fell exactly on k. Its
    E_z = −(k·A)/k_z then diverged and corrupted the focus metrics.
  - Waves with k_z < 0.01 k are now dropped.

## [0.1.0] - initial release

Agent-driven inverse-design pipeline for dielectric metasurfaces (commit 4a1c804).
