# Changelog

All notable changes to this repository are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Version 0.1.0 was never tagged. It stands for everything before 0.2.0.

## [Unreleased]

### Fixed

- `repro/rsx_bmc_repro/CITATION.cff` has the ORCID of the author. It named a record that
  does not exist.

## [0.2.0] - 2026-12-23

Most changes are in `repro/gpr_optim_fw`, the suite that compares the GP-accelerated
dimer with the plain dimer of eOn. What has run with this version, and what has not
been tried, is listed under "Status" in its `readme.org`.

### Added

- The plain dimer search with eOn 3.7. It starts from the same structure along the
  same axis as the GP dimer, has the same limits, and writes its results under the
  same names. Both dimer suites run it by default; before, it only recorded that it
  had been skipped. The environment `eon` holds the client.
- `pixi run harvest-all` writes the tables of all suites from the metrics that are
  there, also while a suite is running or after some of its searches failed.
- Tests of the builders, the firetasks and the scripts: `pixi run test`, and
  `pixi run -e eon test`, which also runs a search with eOn itself. A workflow runs
  both.
- A lock file for the environments of the suite.

### Changed

- The GP drivers are those of gpridge, the new name of gpr_optim.
- The GP dimer fits its hyperparameters with INLA, as the workflows always asked for.
  Before, the choice was ignored and every search used SCG.
- The model is exported from its published checkpoint with metatrain 2026.2.1 when
  the file is missing. The readme lists which releases of metatrain write a file that
  both programs can read.
- The d016 suite runs one system instead of a sweep over numbers of ranks, which had
  no effect. The option `--ranks` is gone from both dimer builders.
- The builder of the Baker suite looks for the structures in `~/nebmmf_repro`.
- The main readme is named `README.org`.

### Fixed

- FireWorks refused every workflow of the d016 and Hermes suites, because the
  builders passed a parameter that the firetask does not have.
- The settings in the `env` block of `my_fworker.yaml` reach the firetasks.
- A driver that crashes is no longer reported with the metrics of an earlier launch,
  and seed 0 is no longer replaced by seed 42.
- The starts of the Hermes suite had one vector for all atoms as the axis of the
  dimer, along which the forces do not change, and no cell. The axis is now a random
  direction of all coordinates, and the structures are centred in a cell of 25 Å.
- The input of the NEB names the potential in the section where eOn reads it.
- The jobs keep the libraries of eOn away from the GP driver, whose torch did not
  load with them.
- `mongo-up` and `mongo-status` ask for MongoDB at the address and port where it
  listens.
- Five lock files agree with their `pixi.toml` again: the one at the top level, that
  of `atomistic-cookbook`, and those of metatensor, metatomic and metatrain in
  `orgs/metatensor`. `pixi install --locked` refused them, and the one of metatensor
  was an empty file, with which pixi stopped. Packages that were locked before keep
  their versions, except rgpycrumbs in `atomistic-cookbook` (0.0.3 to 1.19.0). The
  top level needs no packages, but its lock file still listed Nim and a compiler.
- The commands for the encrypted files in the main readme.
