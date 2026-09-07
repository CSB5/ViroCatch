# Contributing to ViroCatch

ViroCatch is research software for Oxford Nanopore adaptive sampling. Changes
to classifier decisions, Readfish actions, or playback analysis formulas must
include a behavioral test and a clear scientific rationale.

## Development setup

Create and activate the environment described in the root
[`README.md`](README.md), then install the repository with its development
tools:

```bash
python -m pip install -e ".[dev]"
```

Before opening a pull request, run:

```bash
ruff check .
bash scripts/validate_all.sh
python -m build
python -m twine check dist/*
```

Do not commit raw sequencing data, model checkpoints, minimap2 indexes,
credentials, local paths, or generated run outputs. Use synthetic or
de-identified fixtures in tests. Preserve the provenance headers and licence
notices in `readfish_plugin/`.

Keep pull requests focused. Document user-visible changes in `CHANGELOG.md`
and update the relevant usage guide when a command, configuration key, output,
or required asset changes.

By submitting a contribution, you represent that you have the right to submit
it and agree that it may be distributed under the repository's
GPL-3.0-only licence. Do not submit third-party code, data, models, or other
material unless its provenance and redistribution terms are documented and
compatible with the repository.
