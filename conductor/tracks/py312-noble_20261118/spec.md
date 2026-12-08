# Specification: Python 3.12 and Ubuntu 24.04; retire Apptainer definitions

**Track ID:** py312-noble_20261118
**Issue:** #30
**Type:** Chore
**Created:** 2026-11-18
**Status:** Draft

## Summary

Raise the Python minimum to 3.12, move every image and CI job to Ubuntu 24.04,
modernize the Python source to 3.12 idioms, and delete the Apptainer build
definitions. `.sif` images are built from the published Docker images instead.

## Context

Python 3.9 is EOL. Ubuntu 24.04's system Python is 3.12. Images and CI run on
22.04 today (Python 3.10). The Apptainer `.def` duplicates the Dockerfile and is
no longer used: cluster `.sif`s are pulled from `ghcr.io/educelab/pgs-recon`.

## Motivation

- Stop supporting an EOL interpreter. Make one interpreter the image, CI, and
  `python_requires` all agree on.
- Remove a second, unmaintained image recipe.

## Scope

1. **Python 3.12 minimum**
   - `setup.cfg`: `python_requires = >=3.12`.
   - Full typing modernization across `pgs_recon/` and `tests/`: `X | None`,
     `X | Y`, builtin generics (`list`, `dict`, `tuple`), `collections.abc` for
     `Sequence`/`MutableMapping`. Drop the `typing` imports this makes unused.
   - Update the 3.9/3.10 compat notes (`toolchain._argv_token` docstring,
     `tests/test_toolchain.py`, `tests/test_openmvg.py`). Keep `_argv_token`
     itself: it still narrows `bool`.
2. **Ubuntu 24.04 everywhere**
   - `Dockerfile` default `BASE_IMAGE=ubuntu:24.04`.
   - CUDA variants: drop 12.4. Keep 12.8 on `nvidia/cuda:12.8.1-devel-ubuntu24.04`.
   - `.github/workflows/build_docker.yml`: 24.04 bases, 24.04 runners
     (`ubuntu-24.04`, `ubuntu-24.04-arm`), no `-cuda12.4` matrix rows. Bump
     Node-20-era actions in the jobs touched.
   - `.github/workflows/ci.yml`: Python matrix `3.12`, `3.13`; 24.04 runner.
   - `.github/workflows/deps-build.yml`: 24.04 runner and package list.
   - `.gitlab-ci.yml`: `test:unit` on `python:3.12-slim`; `test:python` on
     `ubuntu:24.04`; `test:dependencies` matrix = `ubuntu:24.04` and
     `nvidia/cuda:12.8.1-devel-ubuntu24.04`; pip-install check on 24.04 only.
   - `ci/apt-ubuntu-jammy` → `ci/apt-ubuntu-noble`, with package names verified
     for noble.
3. **Retire Apptainer definitions**
   - Delete `apptainer/pgs-recon.def` and `apptainer/buildargs-cuda12.{4,8}.env`.
   - Move the SLURM scripts (`submit_recon.sh`, `submit_recon_pipeline.sh`,
     `submit_unsubmitted.sh`) to `scripts/slurm/`. Fix references in them to the
     `.def`/build args.
   - README: replace "Building an Apptainer image" with building a `.sif` from
     the published image (`apptainer build pgs-recon.sif docker://ghcr.io/educelab/pgs-recon:<tag>`).
4. **Docs**: README, `CLAUDE.md`, `conductor/tech-stack.md` updated for 3.12,
   24.04, the CUDA 12.8-only matrix (needs NVIDIA driver ≥ 570), and the new
   script location.
5. **educelab-imgproc 0.7 and `pgs-convert` JPEG fidelity (closes #29)**
   - `requirements.txt`: `educelab-imgproc>=0.7`. 0.7 requires Python ≥ 3.11,
     so it cannot land before this track: on today's 22.04 images (3.10) pip
     silently resolves 0.6.0.
   - `pgs-convert`: pass `subsampling=0` (4:4:4) on JPEG output. Rounding when
     narrowing comes from 0.7's `as_dtype` (educelab/educelab-imgproc#1); no
     local `to_uint8` needed.
   - `pgs-convert`: record the `educelab-imgproc` version in the output
     `metadata.json` beside `enhancements`, so a converted dataset says which
     semantics produced it. The failure path currently *replaces*
     `meta['conversion']`; it must add to it instead.
   - `docs/migrating-to-2.0.md`: a section for downstream apps (Technical
     Notes below). Downstream repos are not edited by this track.

## Success Criteria

- [ ] `setup.cfg` requires Python ≥ 3.12; no 3.9/3.10/3.11 remains in CI matrices.
- [ ] No `ubuntu:22.04`, `ubuntu22.04`, `ubuntu-22.04` or `jammy` remains in
      Dockerfile, workflows, GitLab CI, or `ci/`.
- [ ] No `cuda12.4` image variant is built or documented.
- [ ] `apptainer/` is gone. The SLURM scripts live in `scripts/slurm/` and
      README documents building a `.sif` from the Docker image.
- [ ] No `typing.Optional/Union/List/Dict/Tuple` left in `pgs_recon/` or
      `tests/`.
- [ ] `python3 -m unittest discover -s tests` passes on 3.12, bare and in the
      newly built 24.04 image.
- [ ] Docker image builds on 24.04 (CPU, and CUDA 12.8) and its utilities'
      `--self-test`s pass.
- [ ] GitLab pipeline green, including `test:in-image` and `test:dependencies`.
- [ ] The image carries `educelab-imgproc` ≥ 0.7; `pgs-convert` writes 4:4:4
      JPEGs and records the imgproc version; #29 is closed.
- [ ] `docs/migrating-to-2.0.md` tells downstream apps what moved in
      `pgs-convert`'s output and how to re-tune `-shadows-highlights`.

## Risks

- **Superbuild on 24.04:** GCC 13 and Boost 1.83 (image carries 1.74 today).
  GitLab's CPU-only 24.04 `test:dependencies` job already builds, which lowers
  this risk. The CUDA 12.8 + 24.04 combination is new.
- **Noble packages:** names in the apt list may differ. The libpng/libtiff
  both-or-neither rule still applies (`BuildOpenMVG.cmake`).
- **RefineMesh overflow on 24.04 (#14):** a user's CUDA 12.8 image built on
  24.04 hit a buffer overflow in RefineMesh on two datasets; the same image
  rebuilt on 22.04, and the 12.4/22.04 image, did not. #14 was closed with no
  recorded fix, and this track ships exactly that combination as the only CUDA
  image. Sign-off must include a refine run on the 24.04 CUDA image.
- **CUDA driver:** 12.8 needs driver ≥ 570. The cluster is confirmed fine.
  Document the requirement.
- **Typing rewrite is broad:** mechanical, but touches ~15 modules. Behaviour
  must not change. The test suite is the guard.
- **imgproc 0.7 changes `pgs-convert` pixels**, deliberately. The rounding
  shift is ≤ 1 code; `-shadows-highlights` moves by up to ~100 codes and runs
  ~1.75x slower, and acquisition-workflow's primary-band default uses it. This
  is the one item in the track that is *meant* to change behaviour.

## Dependencies

None.

## Out of Scope

- Adopting ruff/clang-format (separate track; may use ruff's pyupgrade later).
- Other Python 3.12 refactors beyond typing (e.g. `match`, `tomllib`).
- Deleting already-published `-cuda12.4` tags from ghcr.io.
- Changing what the SLURM scripts do, beyond paths and image references.
- Historical mentions in ADRs (e.g. ADR 0003's 20.04 → 22.04 note).

## Technical Notes

- `HANDOFF-pipeline-registration.md` mentions `ubuntu:22.04` in a build example.
  Update it if it's still live, otherwise leave it.
- `stages.py:732` mentions an "Apptainer mount" as a scenario. That's still
  valid (runtime, not build) and stays.

### What imgproc 0.7 changes in `pgs-convert` output (measured 2026-12-08)

0.6.0 vs 0.7.0 through `parse_and_build` + `as_dtype(uint8)`, on the 16-bit Lab
colorchecker composite and a 46 MP capture:

| Chain | mean Δ | max Δ | px > 2 codes |
|---|---|---|---|
| no enhancements | +0.55 | 1 | 0% |
| acquisition-workflow IR940 default | +0.38–0.46 | 1 | 0% |
| primary default minus `-shadows-highlights` | +0.41–0.45 | 1 | 0% |
| primary default (`-shadows-highlights=.5,0`) | −0.38 | 102 | 18.6% |

Every other command (curves, gamma, brightness-contrast, exposure, shadows,
clahe, clip, sharpen, stretch, pstretch, normalize) is unchanged but for
formatting. `shadows_highlights` changed three ways:

1. Default `sigma` 1 → 25: it was effectively a global curve, now it is local.
2. The Gaussian blur no longer smears across the channel axis
   (`channel_axis=-1`).
3. The chroma-correction sign fix, which changes negative shadow gains and
   positive highlight gains.

The old output is not reachable from 0.7. With `sigma=1` forced it still
differs by up to 25 codes (point 2), and the command parser takes at most
`SHADOWS,HIGHLIGHTS,COMPRESS`, so `sigma` is not settable from `pgs-convert`
anyway.

### Migration section to write

For downstream apps (acquisition-workflow's `--convert-args` defaults,
pgs-scan's `spectral_imaging.export` parity):

- Expect every converted image to shift by ≤ 1 code (rounding, not
  truncation), and JPEGs to be 4:4:4. pgs-scan's export already does both,
  so the two are identical again.
- Re-tune any `-shadows-highlights` setting by eye; there is no setting that
  reproduces the old output, which came from two bugs. `-tone-srgb` (new in
  0.7) is a candidate replacement where the chain has already been
  gamma-encoded, as acquisition-workflow's primary chain has by that point.
  Its closeness is untested.
- Expect `-shadows-highlights` to cost ~1.75x what it did (8.7 s → 15.3 s per
  46 MP image).
- Read the recorded imgproc version to tell pre- and post-0.7 conversions
  apart; a dataset without it was converted with ≤ 0.6.
- Add the matching items to the doc's "Checklist for an orchestrator".

---

_Generated by Conductor. Review and edit as needed._
