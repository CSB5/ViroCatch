# Changelog

This project follows [Semantic Versioning](https://semver.org/). User-visible
changes are recorded here before a release is tagged.

## Unreleased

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
