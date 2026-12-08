# Implementation Plan: Python 3.12 and Ubuntu 24.04; retire Apptainer definitions

**Track ID:** py312-noble_20261118
**Issue:** #30
**Spec:** [spec.md](./spec.md)
**Created:** 2026-11-18
**Status:** [ ] Not Started

## Overview

Five phases, one branch, one MR. Python first, because it can be checked in
seconds without images. Then infrastructure, then the Apptainer removal, then
docs, then the educelab-imgproc 0.7 bump, the one deliberate behaviour change. Phase verifications are automated checks. Manual sign-off happens once, at
track completion (per `workflow.md`).

## Phase 1: Python 3.12

### Tasks

- [ ] Task 1.1: `setup.cfg` → `python_requires = >=3.12`.
- [ ] Task 1.2: Modernize annotations in `pgs_recon/` (`X | None`, `X | Y`,
      builtin generics, `collections.abc` for `Sequence`/`MutableMapping`). Drop
      `typing` imports this leaves unused. Keep `NamedTuple`.
- [ ] Task 1.3: Same for `tests/`.
- [ ] Task 1.4: Update the 3.9/3.10 notes in the `toolchain._argv_token`
      docstring, `tests/test_toolchain.py` and `tests/test_openmvg.py`. Keep the
      narrowing and its tests, reframed around `bool` and hand-built argv.

### Verification

- [ ] `grep -rnE 'from typing import .*(Optional|Union|List|Dict|Tuple)' pgs_recon tests` is empty.
- [ ] `python3.12 -m unittest discover -s tests` passes (bare, and in a venv with deps).
- [ ] `python3.12 -m compileall -q pgs_recon tests` is clean.

## Phase 2: Ubuntu 24.04 images and CI

### Tasks

- [ ] Task 2.1: `ci/apt-ubuntu-jammy` → `ci/apt-ubuntu-noble`. Verify every
      package name on `ubuntu:24.04` (`apt-cache policy`). Keep libpng/libtiff dev
      headers both present.
- [ ] Task 2.2: `Dockerfile`: `BASE_IMAGE=ubuntu:24.04`. Reconcile its apt list
      with noble.
- [ ] Task 2.3: `.github/workflows/build_docker.yml`: 24.04 bases and runners,
      drop the `-cuda12.4` rows from both matrices, CUDA 12.8 →
      `nvidia/cuda:12.8.1-devel-ubuntu24.04`. Bump Node-20 actions in these jobs.
- [ ] Task 2.4: `.github/workflows/ci.yml`: Python matrix `["3.12", "3.13"]`,
      `ubuntu-24.04` runner, fix the "Mirror python_requires" comment. Bump
      deprecated actions.
- [ ] Task 2.5: `.github/workflows/deps-build.yml`: `ubuntu-24.04` runner,
      `ci/apt-ubuntu-noble`. Bump deprecated actions.
- [ ] Task 2.6: `.gitlab-ci.yml`: `test:unit` → `python:3.12-slim`;
      `test:python` → `ubuntu:24.04`; `.build`'s `PACKAGE_LIST` →
      `ci/apt-ubuntu-noble`; `test:dependencies` matrix → `ubuntu:24.04` CPU and
      `nvidia/cuda:12.8.1-devel-ubuntu24.04` CUDA; pip-install checks 24.04 only.

### Verification

- [ ] `grep -rnE '22\.04|ubuntu22|jammy|cuda12\.4|3\.(9|10|11)\b'` over
      `Dockerfile .github .gitlab-ci.yml ci/` is empty.
- [ ] Local `docker build -t pgs-recon:noble .` (CPU) succeeds.
- [ ] In that image: `python3 --version` is 3.12, the test suite passes, and
      `pgs-decimate --self-test` and `pgs-localize --self-test` pass.

## Phase 3: Retire Apptainer definitions

### Tasks

- [ ] Task 3.1: `git mv` the three SLURM scripts to `scripts/slurm/`.
- [ ] Task 3.2: Fix their internal references (e.g. `submit_recon_pipeline.sh`'s
      note about `apptainer/pgs-recon.def` + `buildargs-cuda12.4.env`). Point it
      at the `docker://` build of the `-cuda12.8` image.
- [ ] Task 3.3: `git rm` `apptainer/pgs-recon.def` and
      `apptainer/buildargs-cuda12.{4,8}.env`. Confirm `apptainer/` is gone.

### Verification

- [ ] `bash -n` on each moved script.
- [ ] `grep -rn 'apptainer/' --exclude-dir=.git .` only hits intended text
      (no dead paths).

## Phase 4: Documentation

### Tasks

- [ ] Task 4.1: README: Python 3.12+, tested bases (24.04, CUDA 12.8 only,
      driver ≥ 570), CUDA build example → 12.8/24.04, replace "Building an
      Apptainer image" with a `.sif` from `docker://ghcr.io/educelab/pgs-recon:<tag>`
      (and `-cuda12.8`), and the `scripts/slurm/` path.
- [ ] Task 4.2: `CLAUDE.md`: "Python 3.12+", the CI description (24.04 only),
      the Boost version the image carries, and the Docker/Apptainer images line.
- [ ] Task 4.3: `conductor/tech-stack.md`: move "Planned" to current; drop the
      Apptainer `.def`.
- [ ] Task 4.4: `HANDOFF-pipeline-registration.md`: update the 22.04 build
      example if the doc is still live.

### Verification

- [ ] Re-run the Phase 2 grep over `README.md CLAUDE.md conductor/` (excluding
      this track's own files).

## Phase 5: educelab-imgproc 0.7 and `pgs-convert` JPEG fidelity (#29)

Depends on Phase 2: 0.7 needs Python ≥ 3.11, which only the 24.04 image has.

### Tasks

- [ ] Task 5.1: `requirements.txt` → `educelab-imgproc>=0.7`.
- [ ] Task 5.2: `pgs-convert`: `subsampling=0` for JPEG output.
- [ ] Task 5.3: `pgs-convert`: record the `educelab-imgproc` version in the
      output `metadata.json`; make the failure path add `failed` to
      `meta['conversion']` instead of replacing it.
- [ ] Task 5.4: `docs/migrating-to-2.0.md`: downstream migration section and
      checklist items, per the spec's Technical Notes.
- [ ] Task 5.5: Close #29, linking the MR and educelab/educelab-imgproc#1.

### Verification

- [ ] In the 24.04 image, `pip show educelab-imgproc` is ≥ 0.7.
- [ ] A `pgs-convert` JPEG reports 4:4:4
      (`exiftool -YCbCrSubSampling` → `YCbCr4:4:4 (1 1)`), and the output
      `metadata.json` carries the imgproc version.

## Final Verification

- [ ] All spec success criteria met.
- [ ] CUDA 12.8 / 24.04 image builds (CI or local).
- [ ] GitLab MR pipeline green, including `test:in-image` and `test:dependencies`.
- [ ] User sign-off: the 24.04 image runs a `pgs-recon` job on a representative
      capture set (cluster `.sif` built via `docker://`).
- [ ] User sign-off: the 24.04 CUDA 12.8 image completes `refine` on a capture
      set that reproduced #14's RefineMesh overflow.
- [ ] Ready for review (non-trivial → review required).

---

_Generated by Conductor. Tasks will be marked [~] in progress and [x] complete._
