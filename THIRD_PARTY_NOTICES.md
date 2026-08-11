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
aligner. `scripts/install_readfish_virocatch_patch.sh` copies the five modified
modules over an installed ReadFish package and installs that wrapper.

### Unresolved ReadFish license conflict

This conflict is not resolved:

- ReadFish `v2024.3.0` has the complete GNU GPL version 3 text in its root
  `LICENSE`.
- The tag's `pyproject.toml` declares `MIT` and uses the MIT classifier.
- The `readfish==2024.3.0` wheel metadata declares `MIT`, but the wheel's
  `dist-info/licenses/LICENSE` is byte-for-byte identical to the tag's GPLv3
  license text.

The upstream files examined do not carry per-file license or copyright
headers. Package author metadata is not treated as proof of copyright
ownership. ViroCatch therefore does not label these ambiguous files as MIT.
GPL-3.0-only is used for the combined ViroCatch work as the conservative
release position while modified ReadFish source is distributed. An
authoritative statement from the relevant ReadFish rightsholders is still
needed to resolve the upstream conflict and identify the required copyright
notice.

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

## SimReadUntil and nested licenses

The files `src/viral_poc/simreaduntil_virocatch.py` and
`src/viral_poc/simreaduntil_realtime_readiness.py` import the separately
installed [SimReadUntil](https://github.com/ratschlab/sim_read_until) package.
No SimReadUntil source is vendored and no version is pinned in the release
environment. The exact version used by the historical work is unresolved.

For reference, upstream commit
`785beee0b2e3c99d74a89e69241777747b28f79a` was inspected during this audit.
Its root `LICENSE` is MIT with copyright notice:

> Copyright (c) 2023 Maximilian Mordig, Andre Kahles, Gunnar Raetsch

However, both `src/simreaduntil/shared_utils/LICENSE` and
`src/simreaduntil/simulator/LICENSE` contain GNU GPL version 3 license text.
Thus SimReadUntil cannot be summarized safely as uniformly MIT. Preserve all
of its root and nested license files if SimReadUntil is ever vendored or
redistributed, and record the exact version or commit first.

## ReadBouncer

ReadBouncer 1.2.2 was used as an external comparator in the study associated
with ViroCatch. It is not required to install, deploy, or use ViroCatch, and
this deployment repository does not bundle ReadBouncer source, executables,
benchmarking workflows, or result payloads. The paper's measured benchmarking
materials and result provenance are maintained separately from this
repository.

The [ReadBouncer project](https://gitlab.com/dacs-hpi/readbouncer) and its
paper describe it as GPL-3.0 software. If ReadBouncer source or an executable
is distributed in a future release, preserve its notices and GPL text and
satisfy the applicable source-code requirements.

## Other software and methods

- **minimap2/mappy 2.30.** `environment.yml` installs `mappy=2.30`; local code
  also invokes minimap2 as a separate executable. Upstream tag `v2.30`, commit
  `79c9cc186b95f50bd899f69b48eba995ced810c6`, is MIT licensed. Preserve its
  copyright and permission notice if its code or binaries are redistributed.
- **mappy-rs 0.0.7.** Installed as a dependency and imported by the modified
  plugin. Its wheel contains an MIT license and copyright notice for Rory Munro
  and Alex Payne, while the same wheel's metadata says `BSD 3-Clause License`.
  Treat that as an unresolved packaging inconsistency; preserve the wheel's
  included license when redistributing it and seek upstream clarification
  before stating a single definitive license in release metadata.
- **CheckV-inspired ANI.** `src/viral_poc/ani_checkv_fast_benchmark.py`
  implements a `makeblastdb`/`blastn` all-vs-all workflow described as
  “CheckV-inspired.” No CheckV source or database was found in the repository.
  The audit found no embedded CheckV script, but the repository's short Git
  history cannot establish independent origin. Confirm the implementation's
  provenance and cite [CheckV](https://bitbucket.org/berkeleylab/checkv/) before
  release. CheckV 1.1.1 package metadata identifies `BSD-3-Clause-LBNL` for
  the software; that software license does not establish rights to third-party
  databases used with it.
- **BLAST, Badread, NCBI Datasets, and Virus-Host DB.** Code can invoke these
  external tools or download their data, but they are not pinned or distributed
  here. Record versions and data terms in any reproducible release. Database
  contents and downloaded sequences require their own provenance and rights
  review.
- **MinKNOW, Dorado, `minknow_api`, and
  `ont-pybasecall-client-lib`.** These are separately installed Oxford Nanopore
  components, not vendored source. Their product/package terms must be reviewed
  before packaging them in a container, appliance, or downloadable bundle.
- **Python runtime dependencies.** NumPy, pandas, PyYAML, Biopython,
  scikit-learn, matplotlib, seaborn, PyTorch, PyTorch Lightning, attrs, cattrs,
  rtoml, packaging, and `readfish_summarise` are external dependencies, not
  copied into this source repository. A binary or container release needs a
  generated dependency bill of materials containing the actually resolved
  versions, licenses, notices, and source-offer obligations.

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
| ViroCatch project material | This repository | Git history from `567bacc05cc1a497e383182a8e761a0541e66d5d` | GPL-3.0-only | `src/`, `analysis/`, `scripts/`, `configs/`, `docs/` except noted material | Project code | Include root GPLv3 text and source/build/install material | — |
| Modified ReadFish | [LooseLab/readfish](https://github.com/LooseLab/readfish) | `v2024.3.0`; `2c63712af7cd7741ed280410e77e1741300f742a` | Conflict: root/wheel license GPLv3; metadata MIT | Five mapped files under `readfish_plugin/` | Copied and modified; installed over ReadFish | Conservative GPL-3.0-only treatment; notices, modification dates, source, install scripts, and full license | Authoritative license and copyright-holder statement needed |
| ReadFish `read_until` | [nanoporetech/read_until_api](https://github.com/nanoporetech/read_until_api), distributed inside ReadFish | Bundled in ReadFish 2024.3.0 | MPL-2.0 | Not copied; present in installed ReadFish; license copy under `LICENSES/` | Dependency material in patched installation | Preserve notices/license; MPL source availability for redistributed executable form | Confirm exact upstream provenance used by ReadFish |
| SimReadUntil | [ratschlab/sim_read_until](https://github.com/ratschlab/sim_read_until) | Historical version unknown; audit reference `785beee0b2e3c99d74a89e69241777747b28f79a` | Root MIT; nested directories carry GPLv3 text | `src/viral_poc/simreaduntil_*.py` imports it | Unpinned dependency, not vendored | If redistributed, preserve root and nested licenses/notices and supply applicable GPL source | Pin historical/release commit and clarify scope of nested GPL files |
| ReadBouncer | [dacs-hpi/readbouncer](https://gitlab.com/dacs-hpi/readbouncer) | 1.2.2 used in the associated study; not present here | GPL-3.0 reported by project paper | None | External paper comparator; not a ViroCatch runtime dependency | None for this repository while no ReadBouncer material is distributed; GPL obligations apply if it is bundled later | Preserve the separate paper-benchmark provenance record |
| minimap2/mappy | [lh3/minimap2](https://github.com/lh3/minimap2) | `v2.30`; `79c9cc186b95f50bd899f69b48eba995ced810c6` | MIT | Dependency declarations and calls throughout `src/`, `scripts/`, `readfish_plugin/` | Dependency/separate executable | Preserve MIT copyright and permission notice if redistributed | Record exact binary/build source in release artifacts |
| mappy-rs | [Adoni5/mappy-rs](https://github.com/Adoni5/mappy-rs) | 0.0.7 | Wheel license MIT; wheel metadata BSD-3-Clause | `requirements-runtime.txt`, `readfish_plugin/_mappy.py` | Binary dependency | Preserve included notice; audit bundled native/minimap2 material | Resolve metadata/license mismatch with upstream |
| CheckV-inspired ANI | [CheckV](https://bitbucket.org/berkeleylab/checkv/) | No CheckV package pinned; 1.1.1 metadata inspected | BSD-3-Clause-LBNL for CheckV 1.1.1; no CheckV code found locally | `src/viral_poc/ani_checkv_fast_benchmark.py` | Method inspiration; local implementation | Cite method; preserve third-party tool/database terms when used | Confirm code provenance and exact paper/version |
| External ONT runtime | Oxford Nanopore MinKNOW/Dorado and Python clients | Versions documented in `docs/tested_environment.md`; install pins for clients | Separate vendor/package terms | Runtime requirements and documentation | External services/dependencies | Do not bundle until terms and notices are reviewed | Public redistribution permission and source availability vary by component |
| Models, indexes, references, reads, databases | Multiple/unknown | Checksums only | Unknown/separate terms | Expected under `assets/`, `data/`, `.virocatch-assets/` | External payloads, currently absent | Keep out until permission, provenance, attribution, and governance are documented | All ownership, training-data, reference, and human-data rights |

## Source and object-code releases

This repository contains the modified ReadFish patch source and scripts needed
to install it into `readfish==2024.3.0`. It does not currently define or ship a
wheel, executable, or container. Before distributing object code, a package,
an environment archive, or a container image:

1. archive the exact corresponding source for ViroCatch, modified ReadFish,
   and every covered bundled component;
2. include the build and installation scripts needed to recreate the object
   code;
3. retain every component's own license and notice files;
4. publish a dependency SBOM for the resolved environment; and
5. place source access instructions next to the object-code download.
