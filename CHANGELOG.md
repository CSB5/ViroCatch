# Changelog

This project follows [Semantic Versioning](https://semver.org/). User-visible
changes are recorded here before a release is tagged.

## Unreleased

- Added a four-condition 15-minute acceptance route and private-download install
  instructions, with isolated short/full run paths.
- Added duration-aware plotting filenames, labels and short-run CSV metadata;
  retained the default two-hour filenames and table schema.
- Documented experiment-tested hardware, ONT host guidance and GPU/CUDA caveats.
- Aligned installation and fresh wastewater reproduction instructions with the
  separate deployment bundle and two-part playback downloads, including
  manifest-derived analysis groups and historical MinKNOW output settings.
- Made final wastewater plotting independent of the original sample spreadsheet
  and added two-decimal AEF labels above compact-panel bars.
- Added modern package metadata while preserving the existing `viral_poc`
  import package and experiment-tested Readfish patch.
- Consolidated the public documentation around installation, deployment, and
  the wastewater MinKNOW playback reproduction.
- Added behavior-focused tests and test/build workflows.
- Replaced stale checkpoint-specific ViroCatch configuration values with
  non-runnable templates and required an explicit matched deployment release.
- Made playback analysis use the complete generated Readfish channel map while
  checking it against observed per-read conditions.

## 0.1.0

- Initial public research-software release.
