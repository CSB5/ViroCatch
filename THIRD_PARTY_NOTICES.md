# Third-Party Notices and Provenance

This document records the provenance findings for the ViroCatch source tree.
It is a technical compliance record, not legal advice. A dependency named here
is not necessarily redistributed by this repository. Exact terms must be
rechecked for any future wheel, executable, container, dataset, model, or other
release artifact.

## ViroCatch project code

Except for the material identified below, the Python, shell, configuration, and
documentation files in this repository are distributed as ViroCatch project
material under GPL-3.0-only; see [LICENSE](LICENSE).

## Modified ReadFish code

ViroCatch contains modified source from [ReadFish](https://github.com/LooseLab/readfish):

- upstream tag: `v2024.3.0`
- upstream commit: `2c63712af7cd7741ed280410e77e1741300f742a`
- local modification history begins: 2026-06-29
- exact upstream GPL version 3 text retained at
  [readfish_plugin/LICENSE](readfish_plugin/LICENSE)

The following mappings were verified by direct comparison with that commit:

| Local file | Upstream source file | Substantial ViroCatch changes |
| --- | --- | --- |
| `readfish_plugin/_config.py` | `src/readfish/_config.py` | Additional ViroCatch decisions and condition/configuration handling |
| `readfish_plugin/_statistics.py` | `src/readfish/_statistics.py` | Additional diagnostic log fields |
| `readfish_plugin/_mappy.py` | `src/readfish/plugins/_mappy.py` | ViroCatch aligner mode, model loading, CNN inference, hybrid decisions, batching, timing, and validation |
| `readfish_plugin/utils.py` | `src/readfish/plugins/utils.py` | Additional decisions and result/diagnostic fields |
| `readfish_plugin/targets.py` | `src/readfish/entry_points/targets.py` | ViroCatch decision/action handling and diagnostic logging |

`readfish_plugin/virocatch.py` is a ViroCatch wrapper selecting the modified
aligner. The `scripts/install_readfish_virocatch_patch.sh` installer copies the
five modified modules over an installed Readfish package and installs that wrapper.

### ReadFish licensing record and release treatment

This conflict is not resolved:

- ReadFish `v2024.3.0` has the complete GNU GPL version 3 text in its root
  `LICENSE`.
- The tag's `pyproject.toml` declares `MIT` and uses the MIT classifier.
- The `readfish==2024.3.0` wheel metadata declares `MIT`, but the wheel's
  `dist-info/licenses/LICENSE` is byte-for-byte identical to the tag's GPLv3
  license text.

The upstream files examined do not carry per-file licence or copyright
headers. Package author metadata is not treated as proof of copyright
ownership. ViroCatch therefore does not label these ambiguous files as MIT.
For this source release, the complete licence in the upstream tag is treated as
the conservative basis for distributing the copied and modified ReadFish
files, and the combined ViroCatch source is released under GPL-3.0-only. The
contradictory MIT metadata is recorded here rather than silently discarded.
This release treatment documents the project's conservative decision; it does
not resolve the inconsistency in the upstream materials.

## ReadFish `read_until` material

ReadFish `v2024.3.0` includes `src/readfish/read_until/`, carrying the Mozilla
Public License 2.0 and this upstream notice:

> Copyright (c) 2016-2024 Oxford Nanopore Technologies plc.

ViroCatch does not copy those files into this repository, but installing and
patching ReadFish places them in the resulting environment. The complete
upstream text and notice are retained at
[LICENSES/MPL-2.0-read_until.md](LICENSES/MPL-2.0-read_until.md). If a ReadFish
package, environment, or container is redistributed, retain the covered
files' notices, provide the MPL-2.0 text, and make the corresponding source for
MPL-covered executable-form material available as the MPL requires.

## Other software and methods

- **minimap2/mappy 2.30.** `environment.yml` installs `mappy=2.30`; local code
  also invokes minimap2 as a separate executable. Upstream tag `v2.30`, commit
  `79c9cc186b95f50bd899f69b48eba995ced810c6`, is MIT licensed. Preserve its
  copyright and permission notice if its code or binaries are redistributed.
- **mappy-rs 0.0.7.** Installed as a dependency and imported by the modified
  plugin. Its `LICENSE.MD` contains an MIT licence and copyright notice for
  Rory Munro and Alex Payne, its Rust `Cargo.toml` declares
  `MIT OR Apache-2.0`, and its Python `pyproject.toml` declares
  `BSD 3-Clause License`. Treat these as conflicting upstream declarations.
  The package is not bundled in this repository; preserve the licence files
  supplied with the exact artifact if it is redistributed separately.
- **`minknow-api` 6.10.1.** Installed as an external dependency, not vendored.
  Its package metadata declares MPL-2.0, while its published description also
  states that the API specifications are distributed under the Nanopore
  Community terms. Preserve its supplied notices and review those terms before
  redistributing the package in a container or environment archive.
- **Dorado, MinKNOW, and `ont-pybasecall-client-lib` 7.13.6.** These are
  separately installed Oxford Nanopore components and are not vendored here.
  The client library is published with a proprietary licence classification.
  Do not bundle these components in a container, appliance, or downloadable
  environment without reviewing and complying with the applicable Oxford
  Nanopore terms.
- **SimReadUntil (audited commit `785beee0b`).** Optional simulation tooling
  imports this external package. Its root [licence](https://github.com/ratschlab/sim_read_until/blob/785beee0b/LICENSE)
  is MIT, while [simulator](https://github.com/ratschlab/sim_read_until/blob/785beee0b/src/simreaduntil/simulator/LICENSE)
  and [shared utilities](https://github.com/ratschlab/sim_read_until/blob/785beee0b/src/simreaduntil/shared_utils/LICENSE)
  carry GPLv3 licence texts. Retain the component-specific notices if redistributing it.
- **pysam (audited version 0.23.3).** Used for optional FASTA indexing. The
  Python wrapper is [MIT licensed](https://github.com/pysam-developers/pysam/blob/v0.23.3/COPYING);
  bundled HTSlib, samtools, bcftools and their subcomponents have their own
  notices, which must also be retained if redistributing that package.
- **tqdm (audited version 4.67.1).** Used for optional progress reporting. Its
  [LICENCE](https://github.com/tqdm/tqdm/blob/v4.67.1/LICENCE) contains MPL-2.0
  and MIT notices; preserve both as supplied if redistributing it.
- **wandb (audited version 0.22.2).** Optional training experiment tracking
  uses the [MIT-licensed SDK](https://github.com/wandb/wandb/blob/v0.22.2/LICENSE).
  Retain its copyright and permission notice if redistributing it.

- **Python runtime dependencies.** NumPy, pandas, PyYAML, Biopython,
  matplotlib, seaborn, PyTorch, PyTorch Lightning, attrs, cattrs,
  rtoml, and packaging are external dependencies, not
  copied into this source repository. A binary or container release needs a
  generated dependency bill of materials containing the actually resolved
  versions, licenses, notices, and source-offer obligations.

The four optional research packages listed above are external imports, not
vendored code. Audited versions document provenance and do not add dependency pins.

## Data, references, models, and generated artifacts

The repository tracks checksums and placeholders, not the referenced payloads.
Redistribution rights remain unknown for:

- the ViroCatch CNN checkpoint and its training data;
- the minimap2 indexes and every reference sequence used to build them;
- the truth-reference FASTA;
- MinKNOW playback signal, sequencing reads, and sample/barcode metadata;
- Virus-Host DB, NCBI-derived sequences, CheckV-associated databases, and any
  other downloaded biological database;
- generated analysis outputs that reproduce restricted or identifiable source
  data.

Checksums do not confer redistribution permission. These payloads must remain
outside the public repository until the data owner records source, version,
license or permission, consent/governance status where applicable, and required
attribution. Human-derived raw signal or metadata requires the relevant
data-owner and institutional approvals and a de-identification review.

## Provenance and redistribution table

| Component | Upstream project and URL | Version/tag/commit | Upstream license | Local paths | Relationship | Redistribution obligations | Unresolved questions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ViroCatch project material | This repository | Public release 0.1.0 | GPL-3.0-only | `src/`, `scripts/`, `configs/`, `analysis/`, and `reproducibility/` except noted material | Project code | Include root GPLv3 text and source/build/install material | — |
| Modified ReadFish | [LooseLab/readfish](https://github.com/LooseLab/readfish) | `v2024.3.0`; `2c63712af7cd7741ed280410e77e1741300f742a` | Conflict: root/wheel licence GPLv3; metadata MIT | Five mapped files under `readfish_plugin/` | Copied and modified; installed over ReadFish | Conservative GPL-3.0-only treatment; preserve notices, modification dates, source, install scripts, and the complete upstream licence | Upstream inconsistency remains recorded; this release does not rely on the MIT metadata |
| ReadFish `read_until` | [nanoporetech/read_until_api](https://github.com/nanoporetech/read_until_api), distributed inside ReadFish | Bundled in ReadFish 2024.3.0 | MPL-2.0 | Not copied; present in installed ReadFish; license copy under `LICENSES/` | Dependency material in patched installation | Preserve notices/license; MPL source availability for redistributed executable form | Confirm exact upstream provenance used by ReadFish |
| minimap2/mappy | [lh3/minimap2](https://github.com/lh3/minimap2) | `v2.30`; `79c9cc186b95f50bd899f69b48eba995ced810c6` | MIT | Dependency declarations and calls throughout `src/`, `scripts/`, `readfish_plugin/` | Dependency/separate executable | Preserve MIT copyright and permission notice if redistributed | Record exact binary/build source in release artifacts |
| mappy-rs | [Adoni5/mappy-rs](https://github.com/Adoni5/mappy-rs) | 0.0.7 | Conflict: `LICENSE.MD` MIT; Cargo metadata `MIT OR Apache-2.0`; Python metadata BSD-3-Clause | `pyproject.toml`, `readfish_plugin/_mappy.py` | Binary dependency, not bundled | Preserve the notices supplied with any redistributed artifact; audit bundled native/minimap2 material | Conflicting upstream declarations remain recorded |
| External ONT runtime | Oxford Nanopore MinKNOW/Dorado and Python clients | Versions recorded in `reproducibility/wastewater_playback/inputs.example.yaml`; install pins for clients | `minknow-api` metadata MPL-2.0 plus Nanopore Community terms; basecall client proprietary; other product terms apply | Runtime requirements and documentation | External services/dependencies, not bundled | Do not bundle until exact terms and notices are reviewed | Public redistribution permission and source availability vary by component |
| Models, indexes, references, reads, databases | Multiple/unknown | Checksums only | Unknown/separate terms | Expected under `assets/` and `.virocatch-assets/` | External payloads, currently absent | Keep out until permission, provenance, attribution, and governance are documented | All ownership, training-data, reference, and human-data rights |

## Source and object-code releases

This repository defines a Python source distribution and wheel and contains
the modified Readfish patch source and scripts needed to install it into
`readfish==2024.3.0`. Before distributing an environment archive, container,
or other combined object-code release:

1. archive the exact corresponding source for ViroCatch, modified ReadFish,
   and every covered bundled component;
2. include the build and installation scripts needed to recreate the object
   code;
3. retain every component's own license and notice files;
4. publish a dependency SBOM for the resolved environment; and
5. place source access instructions next to the object-code download.
