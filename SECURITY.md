# Security Policy

## Reporting a vulnerability

Email the maintainer at [rgoswami@ieee.org](mailto:rgoswami@ieee.org) with a
description, a way to reproduce the problem, the affected version or commit, and
the expected impact. Do not open a public issue for security matters.

## Supported versions

Security fixes land on `main` and ship in the next `vX.Y.Z` tag. Upgrade to the
latest tag before reporting.

## Scope

In scope: the tasks in the `pixi.toml` files, the scripts of this repository, the
workflows in `repro/`, and the versions in the `pixi.lock` files.

Out of scope: defects of the packages that the environments install and of the
projects that are checked out below them, which belong to those projects. A model
is code that runs on your machine, so load only models that you trust.
