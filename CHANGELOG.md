# Changelog

This project follows [Semantic Versioning](https://semver.org/). User-visible
changes are recorded here before a release is tagged.

## Unreleased

- Clarified MinKNOW output permissions, the adaptive/control split and live
  position selection; added minimap-only preflight validation and safe recovery
  from expected Dorado preflight errors.
- Environment capture accepts a bundle-specific checksum manifest and warns
  when checksum or NVIDIA status capture fails.
- Spaced plot hierarchy dividers below rendered spike-in/context labels to
  prevent overlap in both compact and standard layouts.
- Added opt-in `--allow-missing-aef` plotting: unavailable estimates are marked
  N/A without bars and exported as blank values with explicit status; genuine
  zeros remain zero. Default plotting still requires complete AEF values.
- Added duration-aware plotting filenames, labels and CSV metadata;
  retained the default two-hour filenames and table schema.
- Focused the user documentation on final deployment and optional two-hour
  wastewater figure reproduction, retaining the main installation, deployment
  and troubleshooting instructions with a concise hardware section.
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
