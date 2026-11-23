"""Exercise environment capture without querying real services or GPUs."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class EnvironmentCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / "checkout"
        (self.repo / "scripts").mkdir(parents=True)
        self.script = self.repo / "scripts/capture_environment.sh"
        shutil.copy2(ROOT / "scripts/capture_environment.sh", self.script)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name in ("uname", "git", "python", "readfish", "dpkg-query", "conda"):
            self.stub(name, 'printf "fixture\\n"\n')
        self.stub("nvidia-smi", 'printf "GPU fixture\\n"\n')
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"])

    def stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)

    def manifest(self, directory: Path, *, valid: bool = True) -> Path:
        directory.mkdir(parents=True)
        (directory / "payload.txt").write_text("payload\n")
        digest = hashlib.sha256(b"payload\n").hexdigest() if valid else "0" * 64
        path = directory / "checksums.sha256"
        path.write_text(f"{digest}  payload.txt\n")
        return path

    def capture(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["/bin/bash", str(self.script), *arguments], cwd=self.repo,
            env=self.env, capture_output=True, text=True, check=False,
        )

    def test_default_manifest_remains_backward_compatible(self) -> None:
        self.manifest(self.repo / "assets")
        output = self.root / "captured"
        result = self.capture(str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("payload.txt: OK", (output / "asset_checksum_validation.txt").read_text())
        self.assertNotIn("WARNING", result.stderr)

    def test_explicit_wastewater_manifest_with_spaces_is_checked(self) -> None:
        self.manifest(self.repo / "assets", valid=False)
        manifest = self.manifest(self.repo / "wastewater bundle")
        output = self.root / "captured"
        result = self.capture(str(output), str(manifest))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("payload.txt: OK", (output / "asset_checksum_validation.txt").read_text())
        self.assertNotIn("WARNING", result.stderr)

    def test_checksum_failure_is_recorded_and_warned_not_silenced(self) -> None:
        manifest = self.manifest(self.repo / "assets", valid=False)
        output = self.root / "captured"
        result = self.capture(str(output), str(manifest))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING: Asset checksum verification failed", result.stderr)
        self.assertIn("FAILED", (output / "asset_checksum_validation.txt").read_text())
        self.assertTrue((output / "pip_freeze.txt").is_file())

    def test_missing_requested_manifest_does_not_fall_back_to_deployment(self) -> None:
        self.manifest(self.repo / "assets")
        output = self.root / "captured"
        missing = self.repo / "missing/checksums.sha256"
        result = self.capture(str(output), str(missing))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING: Asset checksums were not verified", result.stderr)
        self.assertIn(str(missing), (output / "asset_checksum_validation.txt").read_text())

    def test_nvml_failure_is_recorded_and_warned(self) -> None:
        self.manifest(self.repo / "assets")
        self.stub("nvidia-smi", 'echo "driver/library mismatch" >&2\nexit 1\n')
        output = self.root / "captured"
        result = self.capture(str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING: NVIDIA status capture failed", result.stderr)
        self.assertIn("driver/library mismatch", (output / "nvidia_smi.txt").read_text())

    def test_excess_arguments_are_rejected_before_creating_outputs(self) -> None:
        output = self.root / "captured"
        result = self.capture(str(output), "one", "two")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
