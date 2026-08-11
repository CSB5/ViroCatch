# Fresh machine deployment

This is the acceptance workflow for a clean Linux machine. Treat the machine
image, MinKNOW/Dorado versions, repository commit, assets, and playback dataset
as one versioned experiment.

## 1. Provision the machine

Use a supported Ubuntu x86-64 release with:

- a CUDA-capable NVIDIA GPU and working driver;
- at least 16 CPU threads;
- enough local SSD space for the source signal, two MinKNOW outputs, two
  readfish outputs, and analysis caches;
- access to the MinKNOW device or simulated position used for playback.

The historical run used Ubuntu 22.04. A clean reproduction candidate has also
been provisioned on Ubuntu 24.04 with 16 CPU threads, 64 GiB RAM, a Tesla T4,
a 100 GB root drive, and a separate 500 GB data SSD. Keep the downloaded
bundle, MinKNOW outputs, readfish outputs, and analysis caches on the large
SSD; the root drive is for the operating system and applications.

## 2. Install MinKNOW

Follow Oxford Nanopore's current Linux installation instructions:

<https://nanoporetech.com/resources/product-documentation/minknow-documentation/document/experiment-companion-minknow>

The official package for a standalone Linux host is currently documented as
`ont-standalone-minknow-release`. Do not assume the newest release reproduces
an older FAST5 playback. The known benchmark used:

```text
Ubuntu 22.04
MinKNOW core 6.10.12
Dorado server 7.13.6
Dorado model dna_r10.4.1_e8.2_400bps_fast@v5.2.0
readfish 2024.3.0
```

The Ubuntu 24.04 candidate installed this exact Noble package set:

```text
minknow-core-common 6.10.12
minknow-core-standalone 6.10.12
ont-bream4-minion 8.10.13
ont-configuration-customer-minion 6.10.12-1
ont-dorado-models-for-minion 7.13.6-1
ont-dorado-server-for-minion 7.13.6-1~noble
ont-doradod-for-minion 7.13.6-1~noble
ont-kingfisher-ui-minion 6.10.18-1~noble
ont-standalone-minknow-release 26.01.15-noble
```

Modern ONT workflows use POD5, and current Dorado documentation says FAST5
processing has ended. For an exact legacy FAST5 reproduction, preserve a
compatible MinKNOW/Dorado package set or validate a lossless POD5 conversion
as a separate experimental change.

After installation, reboot and verify:

```bash
systemctl status minknow.service
systemctl status doradod.service
nvidia-smi
```

MinKNOW must be able to authenticate the interactive account:

```bash
sudo usermod -a -G minknow "$USER"
sudo reboot
```

After reconnecting, confirm that `id` lists `minknow`. Repository installation
below provides a preflight for the Dorado socket.

## 3. Install ViroCatch

Install a Conda-compatible environment manager first. Miniforge is the tested
option; follow its
[official Unix installation instructions](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl)
and place it on a filesystem with sufficient space.

```bash
git clone <repository-url> ViroCatch
cd ViroCatch
conda env create -f environment.yml
conda activate virocatch
export PYTHONNOUSERSITE=1
python -m pip install --no-cache-dir -r requirements-runtime.txt
python -m pip install -e .
bash scripts/install_readfish_virocatch_patch.sh
bash scripts/check_minknow_dorado.sh
```

Place the external inputs as described in
[`reproducibility_data.md`](reproducibility_data.md), then:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh
bash scripts/validate_readfish_virocatch.sh
bash scripts/validate_all.sh
```

For the private historical pair, prepare its downloaded bundle and use the
benchmark-specific validation commands in
[`internal_benchmark_minimap_virocatch.md`](internal_benchmark_minimap_virocatch.md).
Do not substitute the default public deployment assets.

Validation must report CUDA for the hybrid condition. A CPU fallback changes
latency and is not equivalent to the benchmark.

## 4. Run ViroCatch

Validate with playback before using ViroCatch on a live biological sample.
Start the playback or live protocol in MinKNOW and wait until the UI reports
`Sequencing` and its timer is advancing. Then run:

```bash
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch" \
bash scripts/run_readfish_playback.sh virocatch
```

Record the MinKNOW protocol settings, playback speed, barcode kit, basecalling
model, randomisation settings, start/end timestamps, repository commit, and
asset checksums. For a live run, also record the flow cell and sample metadata
required by the study protocol.

Capture the software environment after the accepted run:

```bash
bash scripts/capture_environment.sh runs/environment_capture
```

## 5. Analyse and accept

Run the standalone ViroCatch analysis shown in `analysis/README.md`.
Acceptance requires:

- the run has a sequencing summary, FASTQ trees, readfish TSV, and log;
- the manifest records the expected truth-reference checksum;
- the configured layout is 256 adaptive and 256 control; manifest counts are
  unique channels observed in the readfish TSV and may be lower only when the
  missing configured channel also has no sequencing-summary read;
- AEF, coverage, classifier/action diagnostics, timing outputs, plots, and the
  analysis manifest are produced;
- no unhandled tracebacks or missing-file warnings occur;
- the environment and input checksums are archived with the output.

## 6. Optional minimap-only baseline

Minimap-only is not required for deployment. Use it only when the experimental
goal includes measuring ViroCatch against a mapper-only baseline.

Build and validate the minimap-only target configuration:

```bash
python scripts/build_targets_from_index.py
readfish validate configs/readfish_minimap_control_no_dorado.toml
readfish validate configs/readfish_minimap_control.toml
```

For a controlled comparison, use the same immutable playback signal and
MinKNOW settings for both conditions, run the conditions sequentially, and
retain all outputs:

```bash
RUN_NAME=minimap_playback bash scripts/run_readfish_playback.sh minimap
RUN_NAME=virocatch_playback bash scripts/run_readfish_playback.sh virocatch
```

Generate the individual and comparison outputs with `analysis/run_pair.py` as
shown in `analysis/README.md`.

The repository environment files pin the readfish/MinKNOW-facing packages but
do not constitute a cross-platform binary lock. After the first successful
clean-machine run, publish the generated `conda_explicit.txt` for the matching
Linux platform alongside a machine image identifier.

## RONIN/Ubuntu 24.04 notes from the clean-machine test

These are host-provisioning notes, not ViroCatch runtime requirements:

- A 100 GB root drive plus a separately mounted 500 GB SSD worked. Keep the
  repository, conda installation, private bundle, runs, and analyses on the
  large SSD. Verify it with `lsblk` and `df -hT`; do not assume an attached
  volume is mounted. Check the RONIN deletion policy before treating a drive
  as durable, and do not store the only copy on ephemeral instance NVMe.
- On the tested AWS GPU host, the distribution-packaged server driver was more
  reliable than the standalone NVIDIA GRID `.run` installer. Use
  `ubuntu-drivers list --gpgpu` to choose an available server branch, install
  it with `sudo ubuntu-drivers install --gpgpu nvidia:<branch>-server`, reboot,
  and require a successful `nvidia-smi`. The tested branch was `580-server`;
  package availability can change.
- RONIN Link's installer was stored under `/tmp`, while `/tmp` was mounted
  `noexec`. Running its shell entry point with `bash` bypassed the entry-point
  error, but the nested GRID `.run` installer still failed. Install the Ubuntu
  driver through APT as above rather than weakening `/tmp` permissions.
- A slow DCV client does not imply that the session failed. Check
  `sudo dcv list-sessions`, `sudo dcv list-connections <session>`,
  `systemctl is-active dcvserver`, and
  `systemctl is-active display-manager` before reinstalling DCV.

If the standalone MinKNOW installation does not expose simulated position
`MS00000`, create a systemd override:

```bash
sudo systemctl edit minknow.service
```

Enter:

```ini
[Service]
ExecStart=
ExecStart=/opt/ont/minknow/bin/mk_manager_svc --simulated-integrated-devices 1
```

Then apply it:

```bash
sudo systemctl daemon-reload
sudo systemctl restart minknow.service
systemctl show minknow.service -p ExecStart
```

Do this only for a playback host. It changes MinKNOW service configuration and
briefly stops any active protocol.
